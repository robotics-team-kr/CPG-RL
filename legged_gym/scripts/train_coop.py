"""Train residual controllers on a strictly validated, frozen AllGaits base."""

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from legged_gym.algorithms.cooperative_ppo import CooperativePPO, PPOSettings
from legged_gym.envs.mini_cheetah.coop_allgaits import MiniCheetahCoopAllGaits
from legged_gym.envs.mini_cheetah.coop_config import CoopSettings
from legged_gym.utils.coop_io import code_commit, load_base
from legged_gym.utils.helpers import class_to_dict, resolve_rl_device, set_seed

STAGES = (
    "joint_residual",
    "spatial_reflex",
    "reflex_only",
    "slow_only",
    "sequential",
    "sequential_slow_first",
    "cooperative_spatial",
    "cooperative_phase",
    "cooperative_phase_optional",
    "no_message",
    "same_rate_100",
    "same_rate_20",
    "monolithic",
    "independent_merge",
    "base",
)


def stage_settings(settings, stage):
    settings.slow_enabled = stage not in ("base", "reflex_only", "joint_residual", "spatial_reflex")
    settings.reflex_enabled = stage not in ("base", "slow_only")
    if stage in ("joint_residual", "spatial_reflex"):
        settings.residual_mode = "joint" if stage == "joint_residual" else "spatial"
        settings.compact_spatial_actions = stage == "spatial_reflex"
        settings.phase_enabled = False
        settings.slow_interval = settings.reflex_interval = 1
        if settings.intervention_weight != 0:
            raise ValueError("Matched residual pilots require intervention_weight=0 for both methods")
    if stage == "no_message":
        settings.messages = False
    if stage in ("cooperative_phase", "cooperative_phase_optional"):
        settings.phase_enabled = True
    if stage == "same_rate_100":
        settings.slow_interval = settings.reflex_interval = 1
    if stage == "same_rate_20":
        settings.slow_interval = settings.reflex_interval = 5
    settings.validate()
    return settings


def make_runner(
    base_path,
    settings,
    params,
    stage,
    num_envs=64,
    seed=40,
    device="cpu",
    episode_seconds=20,
    speed=None,
    physics_dt=None,
    num_threads=None,
    yaw=0.0,
):
    set_seed(seed)
    base, cfg, audit = load_base(base_path, num_envs, device)
    cfg.seed = seed
    if num_threads is not None:
        if num_threads < 1:
            raise ValueError("num_threads must be positive")
        cfg.sim.nthread = num_threads
    cfg.env.episode_length_s = episode_seconds
    cfg.gait.name = "random"
    cfg.gait.resampling_time = episode_seconds + 1  # primary experiments use a fixed gait per episode
    cfg.domain_rand.push_robots = False  # new path uses explicitly scheduled force pushes
    if speed is not None:
        # Explicit course commands override the frozen base's training sampler; a (lo, hi) speed resamples forward speed only.
        lo, hi = (speed, speed) if np.isscalar(speed) else speed
        cfg.commands.turning_mixture = False
        cfg.commands.heading_command = False
        cfg.commands.standing_fraction = 0.0
        cfg.commands.ranges = [[lo, hi], [0, 0], [yaw, yaw]]
        cfg.commands.limit_ranges = cfg.commands.ranges
    elif yaw:
        raise ValueError("A yaw command needs an explicit speed")
    if physics_dt is not None:
        decimation = round(0.01 / physics_dt)
        if abs(physics_dt * decimation - 0.01) > 1e-10:
            raise ValueError("physics_dt must divide the 10ms control interval")
        cfg.sim.dt, cfg.control.decimation = physics_dt, decimation
    env = MiniCheetahCoopAllGaits(cfg, stage_settings(settings, stage))
    runner = CooperativePPO(env, base, audit, params, device, stage)
    return runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--config", help="JSON with settings and ppo objects; omitted fields use dataclass defaults")
    parser.add_argument("--stage", choices=STAGES, default="cooperative_spatial")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--num-threads", type=int, help="MuJoCo physics workers; independent of torch-threads")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--episode-seconds", type=float, default=20)
    speed_group = parser.add_mutually_exclusive_group()
    speed_group.add_argument("--speed", type=float)
    speed_group.add_argument("--speed-range", type=float, nargs=2, metavar=("LO", "HI"), help="forward-only commands, yaw 0")
    parser.add_argument("--physics-dt", type=float)
    parser.add_argument("--terrain", choices=["flat", "raised", "lowered", "irregular", "friction"])
    parser.add_argument("--terrain-seed", type=int)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out")
    destination.add_argument("--run-name", help="Write to logs/residual_pilot/<run-name>; no execution profiles")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--resume")
    parser.add_argument("--reflex-checkpoint")
    parser.add_argument("--slow-checkpoint")
    args = parser.parse_args()
    if min(args.num_envs, args.iterations, args.save_every, args.torch_threads) < 1:
        parser.error("Counts must be positive")
    if args.num_threads is not None and args.num_threads < 1:
        parser.error("num-threads must be positive")
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in (".", "..")):
        parser.error("run-name must be a single directory name")
    if args.stage in ("base", "independent_merge"):
        parser.error("Use eval_coop for methods without additional optimization")
    if args.resume and (args.reflex_checkpoint or args.slow_checkpoint):
        parser.error("Choose exact resume or branch warm-starts, not both")
    if args.stage == "sequential" and not (args.reflex_checkpoint or args.resume):
        parser.error("Sequential training requires --reflex-checkpoint")
    if args.stage == "sequential_slow_first" and not (args.slow_checkpoint or args.resume):
        parser.error("sequential_slow_first trains Reflex on a frozen slow CPG and requires --slow-checkpoint")
    torch.set_num_threads(args.torch_threads)
    config = json.loads(Path(args.config).read_text()) if args.config else {}
    if set(config) - {"settings", "ppo"}:
        parser.error("Config accepts only settings and ppo objects")
    settings = CoopSettings(**{"fixed_start": True, "gait_names": ["walk", "trot"], **config.get("settings", {})})
    params = PPOSettings(**config.get("ppo", {}))
    for field in ("terrain", "terrain_seed"):
        if getattr(args, field) is not None:
            setattr(settings, field, getattr(args, field))
    if args.rollout_steps is not None:
        params.rollout_steps = args.rollout_steps
    out = Path(args.out) if args.out else Path("logs/residual_pilot") / args.run_name
    if out.exists() and any(out.iterdir()) and not args.resume:
        parser.error("Output directory is not empty; use a new directory or --resume")
    out.mkdir(parents=True, exist_ok=True)
    runner = make_runner(
        args.base_checkpoint,
        settings,
        params,
        args.stage,
        args.num_envs,
        args.seed,
        resolve_rl_device(args.device),
        args.episode_seconds,
        args.speed if args.speed_range is None else tuple(args.speed_range),
        args.physics_dt,
        args.num_threads,
    )
    try:
        if args.resume:
            runner.load(args.resume)
        else:
            for role in ("slow", "reflex"):
                path = getattr(args, role + "_checkpoint")
                if path:
                    runner.load(path, resume=False, roles=[role])
            if settings.objective == "energy_constrained":
                print(f"task reference (base only): {runner.measure_task_reference(params.rollout_steps):.5f}")
        resolved = dict(
            settings=asdict(settings),
            ppo=asdict(params),
            stage=args.stage,
            run_name=args.run_name or out.name,
            seed=args.seed,
            environment=class_to_dict(runner.env.cfg),
            audit=runner.audit,
            device=str(runner.device),
            warm_starts={role: getattr(args, role + "_checkpoint") for role in ("slow", "reflex")},
            code_commit=code_commit(),
            actor_observations="ideal simulated velocity/contact; optional corruption",
            hardware_validated=False,
            residual_mean_scale=runner.agents["reflex"].mean_scale,
            trained_roles=sorted(runner.train_roles),
            task_reference=runner.task_reference,
            actor_parameter_counts=(
                {"joint": sum(p.numel() for p in runner.shared.parameters())}
                if runner.shared
                else {
                    role: sum(p.numel() for p in agent.actor.parameters()) + agent.log_std.numel()
                    for role, agent in runner.agents.items()
                }
            ),
        )
        (out / "config_resolved.json").write_text(json.dumps(resolved, indent=2) + "\n")
        (out / "base_checkpoint_sha256.txt").write_text(runner.audit["checkpoint_sha256"] + "\n")
        (out / "code_commit.txt").write_text(code_commit() + "\n")
        (out / "observation_schema.json").write_text(
            json.dumps(
                {
                    "version": 2,
                    "base": 68,
                    "critic": runner.observe()["critic"].shape[1],
                    "residual_mode": settings.residual_mode,
                    "residual_action_dim": runner.env.reflex_action_dim,
                    "critic_filtered_residual": "joint radians" if settings.residual_mode == "joint" else "foot meters",
                    "leg_order": ["FR", "FL", "HR", "HL"],
                    "actor_slip": "zero; no oracle foot velocity",
                    "slow_action_dim": runner.env.slow_action_dim,
                    "slow_action": "amplitude4, frequency4" + (", height1, clearance1" if settings.slow_geometry else ""),
                    "slow": {
                        "dim": runner.observe()["slow"].shape[1],
                        "fields": [
                            "base68",
                            "gait9",
                            "events_ema8",
                            "slip_zero4",
                            "gate_ema4",
                            "foot_magnitude_ema1",
                            f"previous_slow{runner.env.slow_action_dim}",
                        ],
                    },
                    "reflex": {
                        "dim": runner.observe()["reflex"].shape[1],
                        "fields": [
                            "base68",
                            f"current_slow{runner.env.slow_action_dim}",
                            "contact_mismatch4",
                            "events8",
                            "contact_age4",
                            "slip_zero4",
                            "previous_gate4_control12 (joint: zero gates + joint order; spatial: gates + xyz order)",
                            "gait9",
                        ],
                    },
                },
                indent=2,
            )
            + "\n"
        )
        stats_path, episodes_path = out / "policy_stats.csv", out / "episode_metrics.csv"
        for _ in range(args.iterations):
            started = time.perf_counter()
            buffers, episodes, steps = runner.collect()
            stats = runner.update(buffers)
            stats.update(runner.last_rates, **runner.update_lagrange())
            stats.update(
                iteration=runner.iteration,
                total_env_steps=runner.total_steps,
                env_steps=steps,
                env_steps_per_second=steps / (time.perf_counter() - started),
                mean_slow_duration=sum(runner.last_durations["slow"]) / len(runner.last_durations["slow"]),
            )
            append_rows(stats_path, [stats])
            append_rows(episodes_path, [{"iteration": runner.iteration, **row} for row in episodes])
            print(json.dumps(stats), flush=True)
            if runner.iteration % args.save_every == 0:
                runner.save(out / "checkpoints" / f"model_{runner.iteration}.pt")
        runner.save(out / "checkpoints" / "last.pt")
    finally:
        runner.env.close()


def append_rows(path, rows):
    if not rows:
        return
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
