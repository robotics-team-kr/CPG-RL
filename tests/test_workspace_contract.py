"""Workspace I/O regression tests with synthetic checkpoints and TensorBoard events."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from torch.utils.tensorboard import SummaryWriter

from legged_gym.run_files import completed_chunks, write_json
from legged_gym.scripts import train
from legged_gym.utils.helpers import get_args
from tools.health_check import inspect_run


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.directory = Path("runs/test")

    def test_checkpoint_publication_resume_and_failure(self):
        cfg = SimpleNamespace(viewer=SimpleNamespace(enabled=False),
                              runner=SimpleNamespace(max_iterations=3, save_interval=10))
        env, runner = Mock(), Mock()
        runner.device = "cpu"
        directory = Path("logs/test").resolve()
        directory.mkdir(parents=True)
        runner.logger.log_dir = str(directory)
        starts = []
        loaded = []

        def learn(count, init_at_random_ep_len):
            starts.append((runner.current_learning_iteration, count, init_at_random_ep_len))
            runner.current_learning_iteration += count - 1
            (directory / f"model_{runner.current_learning_iteration}.pt").touch()

        def make_runner(env, name, args, train_cfg):
            loaded.append(args.checkpoint_path)
            runner.current_learning_iteration = int(Path(args.checkpoint_path).stem[6:]) + 1 if args.checkpoint_path else 0
            return runner, cfg

        runner.learn.side_effect = learn
        cli = ["--run-id", "test", "--chunk-size", "2", "--resume", "auto", "--headless", "--rl_device", "cpu"]
        with patch.object(train, "task_registry") as registry, contextlib.redirect_stdout(io.StringIO()) as output:
            registry.get_cfgs.return_value = None, cfg
            registry.make_env.return_value = env, None
            registry.make_alg_runner.side_effect = make_runner
            train.train(get_args(cli))
            cfg.runner.max_iterations = 1
            registry.make_env.side_effect = RuntimeError("injected fault")
            with self.assertRaisesRegex(RuntimeError, "injected fault"):
                train.train(get_args(cli))
            self.assertIn("Traceback", (self.directory / "crash.txt").read_text())
            self.assertEqual(inspect_run(self.directory)["status"], "crash")
            registry.make_env.side_effect = None
            train.train(get_args(cli))
        self.assertEqual(loaded, [None, str(directory / "model_2.pt")])
        self.assertEqual(starts, [(0, 2, True), (2, 1, False), (3, 1, False)])
        markers = [s for s in output.getvalue().splitlines() if s.startswith(("CHUNK_", "RUN_"))]
        self.assertEqual(markers, ["CHUNK_DONE 2", "CHUNK_DONE 3", "RUN_FINISHED", "RUN_CRASHED",
                                   "CHUNK_DONE 4", "RUN_FINISHED"])
        self.assertEqual([c["step"] for c in completed_chunks(self.directory)], [2, 3, 4])
        self.assertFalse((self.directory / "crash.txt").exists())
        self.assertTrue(list(self.directory.glob("crash-*.txt")))
        with self.assertRaises(FileExistsError):
            train.train(get_args(["--run-id", "test"]))
        self.assertIs(get_args(["--resume"]).resume, True)

    def test_health_from_committed_scalars_and_card(self):
        chunks = self.directory / "chunks"
        chunks.mkdir(parents=True)
        write_json(self.directory / "run.json", {"run_id": "test"})
        checkpoint = self.directory.resolve() / "model_19.pt"
        checkpoint.touch()
        chunk = {"start": 0, "step": 20, "checkpoint": str(checkpoint)}
        write_json(chunks / "20.json", chunk)
        writer = SummaryWriter(str(self.directory))
        for step in range(20):
            writer.add_scalar("Train/mean_reward", 1, step)
        writer.add_scalar("Policy/mean_std", 1, 19)
        writer.add_scalar("Loss/value", float("nan"), 20)  # past the committed boundary
        writer.close()
        self.assertEqual(inspect_run(self.directory)["status"], "plateau")
        card, report = self.directory / "card.json", self.directory / "report.json"
        rules = {"goal": [{"metric": "report.passed", "op": "==", "value": True}],
                 "kill": [{"metric": "report.flat_ok", "op": "==", "value": False}]}
        write_json(card, {"health": rules})
        self.assertEqual(inspect_run(self.directory)["missing_metrics"], ["report.flat_ok", "report.passed"])
        write_json(report, {"passed": True, "flat_ok": True, "checkpoint": str(checkpoint)})
        self.assertEqual(inspect_run(self.directory, report=report)["status"], "goal")
        write_json(report, {"passed": False, "flat_ok": False})
        self.assertEqual(inspect_run(self.directory, report=report)["status"], "kill")
        write_json(report, {"passed": True, "checkpoint": "another.pt"})
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            inspect_run(self.directory, report=report)
        write_json(card, {"health": {}})
        write_json(chunks / "21.json", dict(chunk, step=21))
        self.assertEqual(inspect_run(self.directory)["status"], "nan")
        (self.directory / "crash.txt").write_text("Traceback ...\nValueError: observations contain Inf values\n")
        self.assertEqual(inspect_run(self.directory)["status"], "nan")

    def test_healthy_and_unstable_policy(self):
        (self.directory / "chunks").mkdir(parents=True)
        write_json(self.directory / "run.json", {"run_id": "test"})
        for step, std in enumerate((0.5, 0.0), start=1):
            path = self.directory.resolve() / f"model_{step - 1}.pt"
            path.touch()
            writer = SummaryWriter(str(self.directory))
            writer.add_scalar("Policy/mean_std", std, step - 1)
            writer.close()
            write_json(self.directory / "chunks" / f"{step}.json",
                       {"start": step - 1, "step": step, "checkpoint": str(path)})
            self.assertEqual(inspect_run(self.directory)["status"], "ok" if std else "unstable")
