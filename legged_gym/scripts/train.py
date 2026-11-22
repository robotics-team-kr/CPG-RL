# SPDX-License-Identifier: BSD-3-Clause
"""Train Mini Cheetah CPG or joint-space PPO."""

import json
import traceback
from datetime import datetime
from pathlib import Path

from filelock import FileLock

from legged_gym.envs import task_registry
from legged_gym.run_files import completed_chunks, publish, write_json
from legged_gym.utils import get_args, get_load_path


def _learn(args, directory):
    env_cfg, train_cfg = task_registry.get_cfgs(args.task, args)
    env, _ = task_registry.make_env(args.task, args, env_cfg, train_cfg)
    monitor = None
    try:
        runner, cfg = task_registry.make_alg_runner(env, args.task, args, train_cfg)
        print(f"MuJoCo CPU: {env.num_envs} envs / {env.sim.batch.nthread} workers; PPO: {runner.device}")
        print(f"Logs: {runner.logger.log_dir}")
        if cfg.viewer.enabled:
            from legged_gym.utils.training_monitor import TrainingMonitor

            monitor = TrainingMonitor(env, runner, cfg.viewer, task=args.task)
            print(f"Training monitor: {monitor.url}", flush=True)
        else:
            print("Viser monitor disabled (--headless). Remove --headless to enable the web viewer.", flush=True)
        remaining = cfg.runner.max_iterations  # existing CLI counts additional PPO updates
        chunk_size = args.chunk_size or cfg.runner.save_interval
        randomize = not (args.resume or args.checkpoint_path)
        while remaining:
            count = min(chunk_size, remaining)
            runner.learn(count, init_at_random_ep_len=randomize)
            # rsl-rl numbers files from zero; PPORunner.load restores the next iteration.
            last = runner.current_learning_iteration
            step = last + 1
            checkpoint = (Path(runner.logger.log_dir) / f"model_{last}.pt").resolve(strict=True)
            runner.logger.writer.close()  # flush TensorBoard before exposing this checkpoint
            write_json(directory / "chunks" / f"{step}.json",
                       {"start": step - count, "step": step, "checkpoint": str(checkpoint)})
            print(f"CHUNK_DONE {step}", flush=True)
            remaining -= count
            randomize = False
            runner.current_learning_iteration = step
    finally:
        if monitor is not None:
            monitor.close()
        env.close()


def train(args):
    run_id = args.run_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    directory = Path("runs") / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".train.lock", timeout=0):
        manifest = directory / "run.json"
        if manifest.exists():
            if args.resume != "auto":
                raise FileExistsError(f"Run {run_id} already exists; use --resume auto or a new ID")
            if json.loads(manifest.read_text())["task"] != args.task:
                raise ValueError(f"Run {run_id} belongs to a different task")
        else:
            if any((directory / name).exists() for name in ("crash.txt", "chunks", "logs", "health.json", "run_config.json")):
                raise FileExistsError(f"Existing run artifacts in {directory}; choose a new ID")
            write_json(manifest, {"run_id": run_id, "task": args.task})
        print(f"Run: {directory}", flush=True)
        crash = directory / "crash.txt"
        try:
            (directory / "chunks").mkdir(exist_ok=True)
            if crash.exists():
                crash.rename(directory / f"crash-{datetime.now():%Y%m%d-%H%M%S-%f}.txt")
            if args.run_id and not args.log_root:
                args.log_root = str(directory / "logs")
            if args.resume == "auto":
                if args.run_id:
                    chunks = completed_chunks(directory)
                    args.checkpoint_path = chunks[-1]["checkpoint"] if chunks else None
                elif not args.checkpoint_path:
                    _, cfg = task_registry.get_cfgs(args.task)
                    root = args.log_root or Path("logs") / (args.experiment_name or cfg.runner.experiment_name)
                    try:
                        args.checkpoint_path = get_load_path(root, args.load_run, args.checkpoint)
                    except FileNotFoundError:
                        if args.load_run != "-1" or args.checkpoint != -1:
                            raise
                args.resume = bool(args.checkpoint_path)
            _learn(args, directory)
        except BaseException:
            publish(crash, traceback.format_exc())
            print("RUN_CRASHED", flush=True)
            raise
        print("RUN_FINISHED", flush=True)


def main():
    train(get_args())


if __name__ == "__main__":
    main()
