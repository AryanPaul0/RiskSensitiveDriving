# Risk-Sensitive Driving with Deep Q-Learning

This archive contains the full research implementation and the completed driving study. The easiest starting point is `results/final_study/report/results.csv`. Each row summarizes a policy at one traffic density across three training seeds and 100 shared scenarios per seed.

## Check the saved results

Use Python 3.12 from the extracted project folder. These commands create a local environment on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_study.py
python -m pytest tests -q
```

The verifier loads the 30 final models, checks the checkpoint hashes and scenario IDs, and recomputes collision rate, speed, reward and distance from the 15,300 recorded drives. This takes no training or cloud account. Only load checkpoints from trusted sources.

## Study files

| Path | Contents |
| --- | --- |
| `driving_rl/extended/value.py` | DQN, Double DQN, QR-DQN and IQN. Includes the lower-quarter scoring rule. |
| `driving_rl/extended/actor.py` | A2C and PPO, shared actor and critic, advantage estimation and clipped objective. |
| `driving_rl/extended/settings.py` | The model names, architectures and training settings. |
| `driving_rl/extended/training.py` | Simulator loop, replay, rollouts, optimization, logging and checkpoint saving. |
| `driving_rl/envs.py` | Highway environment, observations, density and speed governor. |
| `results/final_study/source/` | Archived training source with the device support used in the study. The final evaluation scripts load this copy. |
| `results/final_study/models/` | 30 runs with the configuration, training history, development metrics, 100k, 200k and 300k snapshots and final weights for each run. |
| `results/final_study/evaluation/` | Raw episode records for 51 policy and seed combinations plus two separate baseline files. |
| `results/final_study/report/` | Aggregate results, paired comparisons, plots and recorded development drives. |
| `tests/` | Learning, environment, analysis and workflow tests. |

## Experiment design

Each of ten configurations used seeds 0, 1 and 2 with 300,000 decisions each, for nine million training decisions. The configurations were DQN, Double DQN, mean and cautious QR-DQN, mean and cautious IQN, A2C, PPO, fixed-density Double DQN and fixed-density cautious QR-DQN. Different scoring rules and speed governors produced 17 evaluation policies. Each policy used the same 100 traffic scenarios (20501 through 20600) per training seed at densities 1.0, 2.0 and 2.5. The 600 random and following-rule baseline drives are separate.

To print a training plan without starting the runs, use

```sh
python run_extended_study.py plan --include-controls --root runs/plan
```

To train one model for a short development check, use a fresh output directory. Substitute `a2c` for `ppo` to try A2C.

```sh
python run_extended_study.py train --name ppo --seed 0 --steps 512 --out runs/ppo_check
```

Omit `--steps 512` for the original training budget. The other study commands beginning with `run_` include earlier experiments and controls. The final study uses `run_extended_study.py` for training and `run_final_study.py` for evaluation. The evaluation script checks and reuses saved results where available. Run `python build_final_report.py` in a working copy to regenerate the figures and tables, which overwrites those outputs.

## Reproducibility

The supplied requirements describe the environment used to check this archive. Training ran on GPU across several environments. See each model's configuration and provenance for versions and continuation details. Repeating training can yield different weights. The saved snapshots support inference. Full optimizer and simulator restart files, account configuration and cloud downloads are excluded.

The export uses relative paths for local file references. The protocol and its dependent hash references were updated together. Checkpoint bytes, model hashes and observed episode values are preserved. The original protocol hash was `9dcf66bd6fd76118d8be2bbfc690e8c1b1337a430f15b630efda3f80a0377e6e`. The research report builder exports tables and plots without the presentation dashboard. Provenance records refer to the original download archives for traceability.
