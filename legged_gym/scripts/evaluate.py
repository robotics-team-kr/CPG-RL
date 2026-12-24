"""Zero-shot evaluation: one episode per environment and scenario, reported per checkpoint and knock-out.

Scenarios cover training terrains, perception failures the policies never saw (collapse: hidden pits,
phantom: false obstacles), single-joint torque-ceiling faults after onset (as in SG-CPG) and velocity pushes.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from legged_gym.envs import task_registry
from legged_gym.utils import get_args

SCENARIOS = [
    *(
        {"name": f"{kind}_{level}", "terrain": kind, "level": level}
        for kind in ("stairs", "stairs_down", "obstacles")
        for level in (5, 9)
    ),
    *(
        {"name": f"{kind}_{level}", "terrain": kind, "level": level}
        for kind in ("collapse", "phantom")
        for level in (5, 9)
    ),
    *(
        {
            "name": f"fault_{joint}_{strength}",
            "terrain": "noise",
            "level": 3,
            "fault": {"joints": [index], "strength": strength},
        }
        for joint, index in (("FR_thigh", 1), ("FR_calf", 2))
        for strength in (0.5, 0.2)
    ),
    {"name": "push", "terrain": "noise", "level": 3, "push": True},
]
KNOCKOUTS = {"none": (True, True), "phase": (False, True), "spatial": (True, False), "both": (False, False)}


def make_env(checkpoint, scenario, knockout, num_envs, seed, speed):
    task = json.loads((Path(checkpoint).parent / "run_config.json").read_text())["task"]
    args = get_args(
        [
            "--task",
            task,
            "--checkpoint_path",
            str(checkpoint),
            "--headless",
            "--rl_device",
            "cpu",
            "--num_envs",
            str(num_envs),
            "--seed",
            str(seed),
        ],
        playback=True,
    )
    args.resume, args.play = True, True
    cfg, train_cfg = task_registry.get_cfgs(task, args)
    cfg.terrain.types, cfg.terrain.curriculum = [scenario["terrain"]], False
    cfg.terrain.map_noise = cfg.terrain.map_offset = 0.0
    cfg.noise.add_noise = False
    cfg.domain_rand.push_robots = scenario.get("push", False)
    cfg.commands.ranges, cfg.commands.resampling_time_range = [[speed, speed], [0, 0], [0, 0]], [1e9, 1e9]
    cfg.fault.joints = scenario.get("fault", {}).get("joints", [])
    cfg.fault.strength = scenario.get("fault", {}).get("strength", 1.0)
    if task == "go2_reflex":
        phase, spatial = KNOCKOUTS[knockout]
        cfg.reflex.phase_enabled &= phase  # a reflex disabled in training stays disabled
        cfg.reflex.spatial_enabled &= spatial
    env, _ = task_registry.make_env(task, args, cfg)
    runner, _ = task_registry.make_alg_runner(env, task, args, train_cfg, log_root=None)
    env.terrain_levels[:], env.terrain_types[:] = scenario["level"], 0
    env.reset_idx(np.arange(env.num_envs), update_curriculum=False)
    env.sim.forward()
    env._refresh_state()
    env.compute_observations()
    return env, runner.get_inference_policy(device="cpu")


@torch.inference_mode()
def run(env, policy, duration_s):
    n = env.num_envs
    alive = np.ones(n, dtype=bool)
    fell = np.zeros(n, dtype=bool)
    start = env.base_pos[:, :2].copy()
    distance, energy, saturated, steps, squared = (np.zeros(n) for _ in range(5))
    limit = env.sim.model.actuator_forcerange[:, 1]
    mass = env.sim.model.body_mass.sum()
    obs = env.get_observations()
    for _ in range(int(duration_s / env.dt)):
        obs, _, _, _ = env.step(policy(obs))
        terminal = env.reset_buf & alive
        # step() has already auto-reset finished environments, so their last state is the pre-reset sample.
        fell |= env.terminated_buf & alive
        active = alive & ~env.reset_buf
        distance[active] = np.linalg.norm(env.base_pos[active, :2] - start[active], axis=1)
        energy[alive] += np.abs(env.sim.actuator_force * env.dof_vel).sum(axis=1)[alive] * env.dt
        saturated[alive] += (np.abs(env.sim.actuator_force) >= 0.98 * limit).mean(axis=1)[alive]
        squared[alive] += np.square(env.get_tracking_velocity()[:, [0, 2]] - env.commands[:, [0, 2]]).sum(axis=1)[alive]
        steps[alive] += 1
        alive &= ~terminal
        if not alive.any():
            break
    return {
        "episodes": n,
        "success": float(np.mean(~fell)),
        "fall": float(np.mean(fell)),
        "distance_m": float(distance.mean()),
        "tracking_rmse": float(np.sqrt(squared.sum() / steps.sum())),
        "cost_of_transport": float(energy.sum() / (mass * 9.81 * max(distance.sum(), 1e-6))),
        "torque_saturation": float(saturated.sum() / steps.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--scenarios", help="JSON list of scenarios (default: the built-in suite)")
    parser.add_argument("--knockouts", nargs="+", default=["none"], choices=list(KNOCKOUTS))
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--duration_s", type=float, default=10.0)
    parser.add_argument("--out", default="evaluation.csv")
    args = parser.parse_args()
    scenarios = json.loads(Path(args.scenarios).read_text()) if args.scenarios else SCENARIOS
    rows = []
    for checkpoint in args.checkpoints:
        reflex = json.loads((Path(checkpoint).parent / "run_config.json").read_text())["task"] == "go2_reflex"
        for knockout in args.knockouts if reflex else ["none"]:
            for scenario in scenarios:
                env, policy = make_env(checkpoint, scenario, knockout, args.num_envs, args.seed, args.speed)
                try:
                    row = {"checkpoint": checkpoint, "knockout": knockout, "scenario": scenario["name"]}
                    row.update(run(env, policy, args.duration_s))
                finally:
                    env.close()
                print(json.dumps(row), flush=True)
                rows.append(row)
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
