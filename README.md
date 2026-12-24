# CPG-RL · Go2 · MuJoCo

**English** | [한국어](README.ko.md)

Hierarchical CPG locomotion for the Unitree Go2 on CPU MuJoCo with PPO (CPU, CUDA or MPS learner). Requires Python 3.10–3.13.

| Stage | Task | Rate | Inputs | Outputs |
|---|---|---|---|---|
| Base | `go2_base` | 10 Hz | proprioception, CPG state, elevation map ahead of each hip | AllGaits amplitude and frequency per leg, stance height, swing clearance |
| Reflexes | `go2_reflex` | 100 Hz | phase reflex: contact, foot load, phase, hip angle · spatial reflex: proprioception, contact, phase | per-leg phase-rate offset · per-leg foot-target offset |

The CPG integrates at the 500 Hz physics rate; feet follow Cartesian targets through IK and joint PD. The base trains on a heightfield terrain curriculum (slopes, stairs, noise, obstacles). The reflexes train with the base frozen and continue its curriculum from the checkpoint; only the base sees the elevation map, which is noisy during reflex training.

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -e .

cpg-train --task go2_base --num_envs 4096 --headless
cpg-train --task go2_reflex --base_checkpoint logs/go2_base/<run>/model_<n>.pt --num_envs 4096 --headless
cpg-train --task go2_reflex --resume --load_run <run>          # resume restores the saved configuration and curriculum

cpg-play --task go2_reflex --checkpoint_path logs/go2_reflex/<run>/model_<n>.pt   # macOS: mjpython -m legged_gym.scripts.play
cpg-eval logs/go2_base/<run>/model_<n>.pt logs/go2_reflex/<run>/model_<n>.pt --knockouts none phase spatial both
```

`cpg-eval` runs one episode per environment and scenario, never seen in training: stairs and obstacles, perception failures (`collapse`: pits the map reports as level ground; `phantom`: obstacles only in the map), a torque-ceiling fault on one joint after 4 s, and velocity pushes. It reports success, falls, distance, tracking RMSE, cost of transport and torque saturation; `--scenarios` takes a JSON list of custom scenarios.

Without `--headless`, training serves a Viser monitor at http://127.0.0.1:8080. Configuration: [config.py](legged_gym/envs/go2/config.py).

Licenses: [LICENSE](LICENSE), [licenses/](licenses/). Robot asset sources: [provenance.json](resources/robots/provenance.json).
