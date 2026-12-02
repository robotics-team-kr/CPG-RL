# CPG-RL & AllGaits · MuJoCo

**English** | [한국어](README.ko.md)

![Mini Cheetah and CPG states in the Viser training monitor](viser-figure.png)

MuJoCo/PPO implementations of **CPG-RL** and **AllGaits**, adapted for the Mini Cheetah quadruped. Physics runs on CPU; the PPO learner supports CPU, CUDA and MPS. Requires Python 3.10–3.13.

| Paper | Task | Implementation |
|---|---|---|
| [CPG-RL (2022)](https://arxiv.org/abs/2211.00458) | `mini_cheetah_cpg` (default) | 12 actions: per-leg amplitude, frequency and direction rate; uncoupled oscillators by default. |
| [AllGaits (2024)](https://arxiv.org/abs/2411.04787) | `mini_cheetah_allgaits` | 8 actions: per-leg amplitude and frequency; gait coupling matrices for nine gaits, resampled every 3 seconds during training. |
| AllGaits variant | `mini_cheetah_allgaits_geometry_action` | Adds body height (0.22–0.32 m) and swing foot clearance (0.02–0.10 m) to the 8 actions. `mini_cheetah_allgaits_geometry` is the control that samples the same ranges per episode. |

All use **PPO → CPG → foot trajectories → IK → joint PD control**. These are unofficial adaptations: robot geometry, control gains, training ranges and phase encoding differ from the papers. The papers' reported performance and hardware experiments have not been reproduced here.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .

# CPG-RL training + Viser (http://127.0.0.1:8080)
cpg-train --num_envs 64

# AllGaits training + Viser
cpg-train --task mini_cheetah_allgaits --num_envs 64

# Resume the latest run; select the same task used for training
cpg-train --task mini_cheetah_allgaits --resume

# Playback: replace model.pt with a checkpoint path
cpg-play --checkpoint_path model.pt --headless
cpg-play --task mini_cheetah_allgaits --checkpoint_path model.pt --gait trot --headless

# Training metrics
tensorboard --logdir logs
```

Viser shows the robot, rewards, CPG states and AllGaits coupling matrices. Orange arrows indicate commanded velocity; green arrows indicate actual velocity. Commands use the robot's body frame, with `Front (+X)` marking forward. Use `--headless` to disable Viser or `--viewer_port 8081` to change its port.

For native playback, omit `--headless`. On macOS, replace `cpg-play` with `mjpython -m legged_gym.scripts.play`. AllGaits playback accepts a fixed `--gait` or `--gait random` for transitions every 3 seconds.

Checkpoints are saved under `logs/`. Resume and playback require the matching `--task` and the checkpoint's adjacent `run_config.json`. Configuration: [config.py](legged_gym/envs/mini_cheetah/config.py). More options: `cpg-train --help` and `cpg-play --help`.

Licenses: [LICENSE](LICENSE), [licenses/](licenses/). Robot asset sources, inertia corrections and redistribution notes: [provenance.json](resources/robots/provenance.json).

## Robot geometry

New runs use `mini_cheetah_knee_inward.xml`, with the knees pointing toward the body center (front knees behind the hips, hind knees ahead). It differs from the original `mini_cheetah.xml` (all knees forward) only in the sagittally mirrored hip/knee ranges of the front legs; `mini_cheetah_knee_backward.xml` has all knees backward. The IK branch follows the sign of each leg's knee range, so existing checkpoints restored from their `run_config.json` keep the asset and IK they were trained with. Pass e.g. `--asset mini_cheetah/mini_cheetah.xml` to train another direction. `python -m scripts.check_leg_geometry` compares reach and knee placement for all three.

## AllGaits training and evaluation

The default AllGaits setup is forward walking with turning on flat ground (0.2–0.8 m/s, yaw 0 or ±0.1–0.4 rad/s). It uses 68-D observations and a Gaussian policy with zero entropy.

```bash
python -m legged_gym.scripts.train \
  --task mini_cheetah_allgaits --observation full --gait random \
  --num_envs 4096 --num_threads 10 --rl_device mps --seed 40 \
  --max_iterations 201 --experiment_name allgaits --run_name turning_s40 --headless

# Flat turning evaluation (3 speeds x 3 yaw rates + 2 transitions)
python -m legged_gym.scripts.evaluate_allgaits \
  --checkpoints logs/allgaits/*_turning_s40/model_200.pt \
  --suite turning --gaits trot --seeds 100 101 102 \
  --num-envs 8 --steps 1000 --out results/allgaits_turning_201

# Frozen flat and irregular-terrain evaluation (any task, observation or action width)
python -m scripts.eval_allgaits_terrain --models <model names from the config>
```

Terrain models and seeds are listed in [configs/allgaits_terrain_eval.json](configs/allgaits_terrain_eval.json). Resuming (`--resume --checkpoint_path ...`) restores the saved configuration; it is not an exact simulator/RNG resume.

## CPG–Reflex cooperative runner (experimental)

`mini_cheetah_coop_allgaits` combines a frozen 100 Hz AllGaits policy, a 20 Hz CPG residual and a 100 Hz foot-position/phase residual, with a separate runner. It requires an AllGaits checkpoint and its `run_config.json`.

```bash
BASE=/path/to/allgaits/model.pt
python -m legged_gym.scripts.inspect_baseline --checkpoint "$BASE"
python -m legged_gym.scripts.train_coop --base-checkpoint "$BASE" \
  --config configs/coop_allgaits.json --stage reflex_only \
  --num-envs 64 --iterations 100 --device cpu --out logs/coop_r_seed40
python -m legged_gym.scripts.eval_coop --models models.json \
  --scenario-set configs/coop_scenarios.json --out results/paired --traces
```

Stages: `reflex_only`, `slow_only`, `sequential` (frozen Reflex, then CPG), `sequential_slow_first` (frozen CPG, then Reflex), `cooperative_spatial`, `cooperative_phase`, `no_message`, `same_rate_100`, `same_rate_20`, `monolithic`. `--resume` performs an exact resume on the same configuration, source and device. `--slow-checkpoint` and `--reflex-checkpoint` are weight-only warm starts. For analysis, install `pip install -e '.[analysis]'` and use `legged_gym.scripts.analyze_coop`.

`configs/coop_energy.json` lets the CPG residual also set stance height and swing clearance (`slow_geometry`). It minimises positive mechanical work subject to a task-reward rate of at least 95% of the frozen base's (`objective: energy_constrained`, EIPO-style Lagrange multiplier), and its first 10 updates fit only the critics. `configs/coop_energy_scenarios.json` adds held-out steps, slippery patches and a lateral push.

## Tests

```bash
ls tests/test_*.py | sed 's#tests/##; s#\.py$##' | PYTHONPATH=tests:. xargs python -m unittest
```
