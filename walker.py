"""Train and evaluate PPO on Gymnasium's standard MuJoCo Walker2d model."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from ppo import ActorCritic, Config, train


class Walker(gym.Wrapper):
    def __init__(self, reward="balanced", include_pitch=True, render=False):
        super().__init__(gym.make("Walker2d-v5", render_mode="human" if render else None))
        self.reward_kind = reward
        self.include_pitch = include_pitch
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (17 if include_pitch else 16,), dtype=np.float32,
        )

    def encode(self, raw):
        obs = raw.astype(np.float32, copy=True)
        # The Gymnasium observation excludes absolute x by default. Its last
        # nine entries are joint/base velocities.
        obs[-9:] = np.clip(obs[-9:], -12, 12) / 4
        return obs if self.include_pitch else np.delete(obs, 1)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.encode(obs), info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        speed = float(info["x_velocity"])
        if self.reward_kind == "balanced":
            reward = np.clip(speed, -2.0, 2.0) + (0.8 if not terminated else -0.8)
            reward -= 0.008 * np.square(action).sum()
        else:
            reward = speed
        return self.encode(obs), float(reward), terminated, truncated, info


def evaluate(agent, reward, include_pitch, episodes, seed, render=False):
    env = Walker(reward, include_pitch, render)
    rows = []
    try:
        for i in range(episodes):
            obs, _ = env.reset(seed=seed + i)
            start = float(env.unwrapped.data.qpos[0])
            terminated = truncated = False
            episode_return = 0.0
            steps = 0
            while not (terminated or truncated):
                obs, r, terminated, truncated, info = env.step(agent.action(obs))
                episode_return += r
                steps += 1
            elapsed = steps * env.unwrapped.dt
            distance = float(info["x_position"]) - start
            rows.append({"seed": seed + i, "steps": steps, "duration_s": elapsed,
                         "distance_m": distance, "speed_m_s": distance / elapsed,
                         "episode_return": episode_return, "completed_horizon": bool(truncated and not terminated)})
    finally:
        env.close()
    return rows


def csv_output(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(agent, path, metadata):
    temp = path.with_suffix(".tmp")
    torch.save({"weights": agent.state_dict(), "metadata": metadata}, temp)
    temp.replace(path)


def train_command(args):
    torch.manual_seed(args.seed)
    pitch = not args.no_pitch
    agent = ActorCritic(17 if pitch else 16, 6, args.hidden)
    args.output.mkdir(parents=True, exist_ok=True)
    config = Config(workers=args.workers, horizon=args.horizon)
    metadata = {"reward": args.reward, "include_pitch": pitch, "hidden_size": args.hidden,
                "training_seed": args.seed, "ppo": asdict(config)}
    best = None

    def report(policy, update, row, finished):
        nonlocal best
        row["validation_return"] = None
        if update % args.eval_every == 0 or finished:
            validation = evaluate(policy, args.reward, pitch, args.validation_episodes, 19000)
            score = float(np.mean([r["episode_return"] for r in validation]))
            row["validation_return"] = round(score, 3)
            print(f'{row["steps"]:>8,} interactions  validation return {score:8.1f}', flush=True)
            if best is None or score > best:
                best = score
                save(policy, args.output / "best.pt", {**metadata, "steps": row["steps"]})
                csv_output(args.output / "checkpoint-validation.csv", validation)

    history = train(agent, lambda: Walker(args.reward, pitch), args.steps, args.seed, config, report)
    save(agent, args.output / "final.pt", {**metadata, "steps": history[-1]["steps"]})
    csv_output(args.output / "training.csv", history)


def eval_command(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = checkpoint["metadata"]
    agent = ActorCritic(17 if cfg["include_pitch"] else 16, 6, cfg["hidden_size"])
    agent.load_state_dict(checkpoint["weights"])
    rows = evaluate(agent, cfg["reward"], cfg["include_pitch"], args.episodes, args.seed, args.render)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_output(args.output, rows)
    print(json.dumps({"episodes": len(rows),
                      "completed_horizon": sum(r["completed_horizon"] for r in rows),
                      **{f'mean_{k}': float(np.mean([r[k] for r in rows]))
                         for k in ("duration_s", "distance_m", "speed_m_s", "episode_return")}}, indent=2))


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--steps", type=positive, default=1_200_000)
    trainer.add_argument("--workers", type=positive, default=8)
    trainer.add_argument("--horizon", type=positive, default=256)
    trainer.add_argument("--hidden", type=positive, default=64)
    trainer.add_argument("--reward", choices=["balanced", "forward"], default="balanced")
    trainer.add_argument("--no-pitch", action="store_true")
    trainer.add_argument("--eval-every", type=positive, default=20)
    trainer.add_argument("--validation-episodes", type=positive, default=3)
    trainer.add_argument("--seed", type=int, default=7)
    trainer.add_argument("--output", type=Path, default=Path("runs/walker"))
    trainer.set_defaults(function=train_command)
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--checkpoint", type=Path, required=True)
    evaluator.add_argument("--episodes", type=positive, default=10)
    evaluator.add_argument("--seed", type=int, default=29000)
    evaluator.add_argument("--output", type=Path, default=Path("runs/walker/evaluation.csv"))
    evaluator.add_argument("--render", action="store_true")
    evaluator.set_defaults(function=eval_command)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.function(args)


if __name__ == "__main__":
    main()
