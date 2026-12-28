"""Plot evaluation returns and completed training episodes from Walker PPO logs."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_log", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/walker/training.png"))
    args = parser.parse_args()
    with args.training_log.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        parser.error("The training log is empty")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, (score, count) = plt.subplots(1, 2, figsize=(9.4, 3.7), layout="constrained")
    for key, name, color in [
        ("recent_training_return", "Recent training episodes", "#3467ad"),
        ("validation_return", "Deterministic evaluation", "#087f79"),
    ]:
        points = [(int(row["steps"]), float(row[key])) for row in rows if row[key]]
        if points:
            score.plot(*zip(*points), label=name, color=color, linewidth=1.6)
    if score.lines:
        score.legend(fontsize=8)
    score.set(xlabel="Environment interactions", ylabel="Episode return", title="PPO training")
    count.plot([int(row["steps"]) for row in rows], [int(row["episodes"]) for row in rows], color="#087f79")
    count.set(xlabel="Environment interactions", ylabel="Completed episodes", title="Rollout coverage")
    for ax in (score, count):
        ax.grid(alpha=0.22)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
