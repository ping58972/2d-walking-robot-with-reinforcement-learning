# 2D Walking Robot with Reinforcement Learning

I designed and evaluated the observations, reward, and neural networks for a torque-controlled planar biped. In a final simulation test, the selected policy completed **10 of 10 eight-second episodes**, averaging **2.10 m/s** and **16.79 m** per episode.

[![A MuJoCo replay of the learned planar walking gait](media/preview.gif)](media/learned-walk.mp4)

## What I built

- Designed a 17-value observation that tracks torso posture, joint configuration, and generalized velocities. Omitting absolute forward position makes the policy input independent of where the walker starts along the track.
- Designed a reward for forward progress, staying upright, and limiting motor effort. The reward caps the credit for speed so a brief dive has less incentive. Torso height and pitch determine when an episode ends.
- Built separate PyTorch actor and critic networks with tanh layers, orthogonal initialization, and learned Gaussian exploration. The actor commands six motors at 125 Hz. Evaluation uses the policy mean.
- Compared a pitch-observation ablation, network capacity, and a forward-speed-only reward. Used extra initial conditions after selecting the wider network to check that the result carried over to new episodes.

I used the supplied PPO trainer and Walker2d-style model. My implementation covered the observation, reward and health logic, actor–critic networks, and experiment design.

![Feedback diagram from simulator state to joint torques and reward](media/method.png)

## Results

The three shaped-reward variants used about 1.2 million environment steps from one training seed per variant. Each row uses 10 deterministic evaluation episodes. The first three rows use a common comparison set. The final independent evaluation uses a separate set of initial conditions.

| Policy | Mean speed | Mean distance | Mean episode length | Return, mean ± episode SD |
| --- | ---: | ---: | ---: | ---: |
| Baseline, two 64-unit layers | 1.51 m/s | 12.08 m | 8.00 s | 1,948.0 ± 5.3 |
| No torso pitch, two 64-unit layers | 1.17 m/s | 9.36 m | 8.00 s | 1,922.7 ± 3.3 |
| Wider, two 128-unit layers | 2.12 m/s | 16.94 m | 8.00 s | 1,962.5 ± 5.0 |
| Wider, independent evaluation | 2.10 m/s | 16.79 m | 8.00 s | 1,959.5 ± 4.2 |

The forward-speed-only policy lasted **1.25 s** on average after about 400,000 training steps. The different reward scale and shorter training budget limit direct comparisons. The experiment covers flat-ground simulation and one training seed per variant.

![Mean forward speed by observation and network design, plus episode duration by reward](media/benchmark.png)

![Periodic checkpoint return for the shaped reward variants and the forward-only reward](media/learning-curves.png)

[Evaluation data (CSV)](evaluation.csv) · [Learning curves (CSV)](learning-curves.csv)

## Simulation gallery

![Simulated body poses from the selected policy, baseline, and forward-only policy](media/simulation-frames.png)

| Replay | What to look for |
| --- | --- |
| [Selected walking policy](media/learned-walk.mp4) | Sustained walking with the wider actor–critic. |
| [Baseline gait](media/baseline-walk.mp4) | The original smaller network under the shaped reward. |
| [Forward-speed-only policy](media/forward-only-reward.mp4) | The walker loses upright posture. |
| [Random actions](media/random-actions.mp4) | An uncontrolled baseline for comparison. |

## Skills and tools

| Area | Demonstrated |
| --- | --- |
| Programming and analysis | Python, NumPy, PyTorch, Matplotlib, Jupyter/IPython, JSONL log analysis |
| Robotics simulation | MuJoCo, Gymnasium, MJCF/XML model integration, continuous torque control, termination conditions |
| Reinforcement learning | PPO and generalized advantage estimation workflow, reward shaping, observation engineering, normalization, actor–critic MLPs, continuous Gaussian exploration |
| Experimental design | Observation ablation, architecture comparison, checkpoint selection, deterministic evaluation, independent evaluation seeds, gait analysis |
| Communication | Simulation recording with ImageIO/FFmpeg, numerical comparison, visual reporting |

## Résumé summary

Designed observations, rewards, and a PyTorch actor–critic for a MuJoCo planar biped. Evaluated a PPO policy that sustained **2.10 m/s over 10 independent simulator episodes** and used ablations to measure the effects of torso-pitch feedback and network width.

## Related robotics projects

[Learning Inverse Kinematics with Reinforcement Learning](https://github.com/ping58972/learning-inverse-kinematics-with-reinforcement-learning) · [Locomotion Control: Walking with Model Predictive Control](https://github.com/ping58972/locomotion-control-walking-with-model-predictive-control)
