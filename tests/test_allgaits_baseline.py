"""Saved configuration compatibility, turning control and terminal diagnostics."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from rsl_rl.models import MLPModel

from legged_gym.envs.mini_cheetah.allgaits import MiniCheetahAllGaits
from legged_gym.envs.mini_cheetah.config import (
    MiniCheetahAllGaitsCfg,
    MiniCheetahAllGaitsPPO,
    MiniCheetahAllGaitsPsiCfg,
    MiniCheetahAllGaitsPsiPhiCfg,
)
from legged_gym.scripts.play import pose_yaw, summarize_evaluation, turning_evaluation_commands
from legged_gym.utils.agent_factory import policy_contract, runner_config
from legged_gym.utils.coop_io import load_base
from legged_gym.utils.helpers import (
    class_to_dict,
    get_args,
    restore_run_config,
    update_cfg_from_args,
    update_class_from_dict,
)


class BaselineTests(unittest.TestCase):
    def test_run_name_is_only_a_label(self):
        first, second = MiniCheetahAllGaitsCfg(), MiniCheetahAllGaitsCfg()
        train_a, train_b = MiniCheetahAllGaitsPPO(), MiniCheetahAllGaitsPPO()
        for cfg, train, name in ((first, train_a, "turning_s40"), (second, train_b, "anything")):
            args = get_args(["--task", "mini_cheetah_allgaits", "--run_name", name, "--headless"])
            update_cfg_from_args(cfg, train, args)
        self.assertEqual(class_to_dict(first), class_to_dict(second))
        a, b = class_to_dict(train_a), class_to_dict(train_b)
        self.assertEqual(a["runner"].pop("run_name"), "turning_s40")
        self.assertEqual(b["runner"].pop("run_name"), "anything")
        self.assertEqual(a, b)
        self.assertNotIn("baseline_profile", a)

    def test_psi_phi_observation(self):
        cfg = MiniCheetahAllGaitsPsiPhiCfg()
        cfg.env.num_envs = 2
        cfg.seed = 123
        cfg.gait.name = "trot"
        env = MiniCheetahAllGaits(cfg)
        try:
            self.assertEqual((env.num_obs, env.num_actions), (84, 12))
            action = np.zeros((2, 12))
            action[:, 8:12] = 0.5
            env.step(action)
            self.assertTrue(np.all(np.abs(env.cpg.phi) > 0))
        finally:
            env.close()

    def test_psi_base_action_and_observation(self):
        cfg = MiniCheetahAllGaitsPsiCfg()
        cfg.env.num_envs = 2
        cfg.seed = 123
        cfg.gait.name = "trot"
        env = MiniCheetahAllGaits(cfg)
        try:
            self.assertEqual((env.num_obs, env.num_actions), (72, 12))
            action = np.zeros((2, 12))
            action[:, 8:12] = 0.5
            env.step(action)
            self.assertTrue(np.all(np.abs(env.cpg.psi) > 0))
        finally:
            env.close()

    def test_restore_old_snapshot_does_not_enable_turning(self):
        env, train = MiniCheetahAllGaitsCfg(), MiniCheetahAllGaitsPPO()
        snapshot = dict(task="mini_cheetah_allgaits", env=class_to_dict(env), train=class_to_dict(train))
        commands = snapshot["env"]["commands"]
        commands["ranges"] = commands["limit_ranges"] = [[.2, .8], [0., 0.], [0., 0.]]
        for key in ("turning_mixture", "straight_yaw_fraction", "minimum_turn_rate"):
            commands.pop(key)
        snapshot["train"]["baseline_profile"] = "entropy0"
        snapshot["train"]["algorithm"]["entropy_coef"] = .01
        snapshot["env"]["rewards"]["scales"] = {
            "tracking_x": 3., "lateral_vertical_velocity": -2., "all_body_ang_vel": -.1, "power": -.001,
        }
        before = json.dumps(snapshot)
        restore_run_config(env, train, snapshot)
        self.assertEqual(json.dumps(snapshot), before)
        self.assertFalse(env.commands.turning_mixture)
        self.assertEqual(train.algorithm.entropy_coef, .01)
        self.assertEqual(env.rewards.scales, snapshot["env"]["rewards"]["scales"])
        self.assertFalse(hasattr(train, "baseline_profile"))
        env.env.num_envs = 2
        instance = MiniCheetahAllGaits(env)
        try:
            self.assertTrue((instance.commands[:, 2] == 0).all())
        finally:
            instance.close()

    def test_turning_commands_rewards_and_snapshot(self):
        cfg = MiniCheetahAllGaitsCfg()
        cfg.env.num_envs = 8
        restored = MiniCheetahAllGaitsCfg()
        update_class_from_dict(restored, json.loads(json.dumps(class_to_dict(cfg))))
        env = MiniCheetahAllGaits(restored)
        try:
            sampled = []
            for _ in range(256):
                env._resample_commands(np.arange(8))
                sampled.append(env.commands.copy())
            values = np.concatenate(sampled)
            self.assertTrue(((values[:, 0] >= .2) & (values[:, 0] <= .8)).all())
            self.assertTrue((values[:, 1] == 0).all())
            for mask in (values[:, 2] == 0, values[:, 2] > 0, values[:, 2] < 0):
                self.assertLess(abs(mask.mean() - 1 / 3), .05)
            rates = np.abs(values[values[:, 2] != 0, 2])
            self.assertTrue(((rates >= .1) & (rates <= .4)).all())
            env.commands[:, 2] = .3
            env.base_ang_vel[:] = [0.2, -0.1, .3]
            np.testing.assert_allclose(env._reward_tracking_yaw(), 1)
            np.testing.assert_allclose(env._reward_roll_pitch_ang_vel(), .05)
            env.base_ang_vel[:, 2] = -.3
            self.assertTrue((env._reward_tracking_yaw() < .3).all())
            np.testing.assert_allclose(env._reward_roll_pitch_ang_vel(), .05)
            self.assertEqual(env.get_observations()["policy"].shape, (8, 68))
        finally:
            env.close()

    def test_turn_evaluation_does_not_treat_turning_as_corridor_failure(self):
        scenarios = turning_evaluation_commands()
        self.assertEqual(len(scenarios), 11)
        self.assertEqual(scenarios["left_to_right"], ([.5, 0, .3], [.5, 0, -.3]))
        trial = dict(tracked_steps=10, settling_time_s=None, failed=False, failure_stage=None,
                     tilt_failure=False, contact_failure=False, survival_s=.1,
                     max_lateral_deviation_m=3.0, straight_command=False)
        trial.update({f"{metric}_{axis}": .1 for metric in ("mae", "rmse") for axis in ("x", "y", "yaw")})
        self.assertIsNone(summarize_evaluation([trial])["corridor_exit_fraction"])
        trial["straight_command"] = True
        self.assertEqual(summarize_evaluation([trial])["corridor_exit_fraction"], 1)

    def test_yaw_reward_does_not_change_dynamics(self):
        environments = []
        try:
            for use_yaw_reward in (False, True):
                cfg = MiniCheetahAllGaitsCfg()
                cfg.env.num_envs, cfg.seed = 2, 123
                if not use_yaw_reward:
                    cfg.rewards.scales.pop("tracking_yaw")
                environments.append(MiniCheetahAllGaits(cfg))
            original, yaw = environments
            for _ in range(20):
                obs_a, reward_a, done_a, _ = original.step(np.zeros((2, 8)))
                obs_b, reward_b, done_b, _ = yaw.step(np.zeros((2, 8)))
                np.testing.assert_array_equal(original.sim.qpos, yaw.sim.qpos)
                torch.testing.assert_close(obs_a["policy"], obs_b["policy"], rtol=0, atol=0)
                torch.testing.assert_close(done_a, done_b)
                self.assertFalse(done_a.any())
                np.testing.assert_allclose(
                    (reward_b - reward_a).numpy(), yaw.dt * yaw._reward_tracking_yaw(), rtol=1e-5, atol=1e-7
                )
        finally:
            for env in environments:
                env.close()

    def test_bounded_policy_gradient_export_and_base_loading(self):
        torch.set_num_threads(1)
        cfg, train = MiniCheetahAllGaitsCfg(), MiniCheetahAllGaitsPPO()
        cfg.env.num_envs = 2
        train.policy.actor_hidden_dims = [32, 32]
        train.policy.action_distribution = "beta"
        env = MiniCheetahAllGaits(cfg)
        try:
            options = runner_config(train)["actor"].copy()
            options.pop("class_name")
            with contextlib.redirect_stdout(io.StringIO()):
                actor = MLPModel(env.get_observations(), {"actor": ["policy"]}, "actor", 8, **options)
            obs = env.get_observations()
            action = actor(obs, stochastic_output=True)
            self.assertTrue((action.abs() <= 1).all())
            loss = -actor.get_output_log_prob(action).mean()
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None))
            actor.eval()
            expected = actor(obs).detach()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.pt"
                contract = policy_contract(env)
                torch.save(
                    {"actor_state_dict": actor.state_dict(), "infos": {"legged_gym": {"contract": contract}}}, path
                )
                (path.parent / "run_config.json").write_text(
                    json.dumps(
                        dict(
                            task="mini_cheetah_allgaits",
                            env=class_to_dict(cfg),
                            train=class_to_dict(train),
                            contract=contract,
                        )
                    )
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    frozen, _, _ = load_base(path, 2)
                torch.testing.assert_close(frozen(obs["policy"]), expected)
        finally:
            env.close()

    def test_action_metrics_and_terminal_pose_survive_reset(self):
        cfg = MiniCheetahAllGaitsCfg()
        cfg.env.num_envs = 2
        cfg.env.episode_length_s = 0.01
        env = MiniCheetahAllGaits(cfg)
        try:
            _, _, done, info = env.step(np.full((2, 8), 3.0))
            self.assertTrue(done.all())
            self.assertEqual(info["log"]["Diagnostics/action_clipped_fraction"], 1.0)
            self.assertEqual(info["log"]["Diagnostics/raw_action_abs_mean"], 3.0)
            self.assertFalse(np.array_equal(env.last_diagnostic_pose, env.sim.qpos[:, :7]))
            self.assertTrue((env.raw_actions == 0).all())
        finally:
            env.close()

    def test_yaw_wrap_uses_short_angular_difference(self):
        angle = np.deg2rad([179, -179])
        pose = np.zeros((2, 7))
        pose[:, 3], pose[:, 6] = np.cos(angle / 2), np.sin(angle / 2)
        yaw = pose_yaw(pose)
        delta = (yaw[1] - yaw[0] + np.pi) % (2 * np.pi) - np.pi
        self.assertAlmostEqual(np.degrees(delta), 2.0)


if __name__ == "__main__":
    unittest.main()
