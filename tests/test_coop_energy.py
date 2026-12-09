"""Slow-CPG geometry actions, EIPO-style energy constraint, critic warm-up and slow-first sequencing."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from test_cooperative import fixture_base
from legged_gym.algorithms.cooperative_ppo import CooperativePPO, PPOSettings
from legged_gym.envs.mini_cheetah.coop_allgaits import MiniCheetahCoopAllGaits
from legged_gym.envs.mini_cheetah.coop_config import CoopSettings
from legged_gym.scripts.train_coop import stage_settings
from legged_gym.utils.coop_io import load_base, module_hash

GEOMETRY = dict(fixed_geometry=True, slow_geometry=True)


class CoopEnergyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.base_path = fixture_base(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def runner(self, stage="cooperative_spatial", warmup=0, **settings):
        with contextlib.redirect_stdout(io.StringIO()):
            base, cfg, audit = load_base(self.base_path, 2)
        cfg.env.episode_length_s = 0.11
        cfg.cpg.randomize_geometry = True  # fixed_geometry must override the base's sampling
        env = MiniCheetahCoopAllGaits(cfg, stage_settings(CoopSettings(**settings), stage))
        params = PPOSettings(rollout_steps=13, hidden=(32, 32), epochs=2, minibatches=2,
                             critic_warmup_iterations=warmup)
        return CooperativePPO(env, base, audit, params, stage=stage)

    def test_slow_geometry_shapes_nominal_identity_filter_and_limits(self):
        runner = self.runner(**GEOMETRY)
        env = runner.env
        try:
            obs = env.observations_coop()
            self.assertEqual({k: v.shape[1] for k, v in obs.items()},
                             {"base": 68, "slow": 104, "reflex": 123, "critic": 149})
            self.assertEqual(runner.agents["slow"].actor[-1].out_features, 10)
            np.testing.assert_allclose(env.cpg.height, env.cfg.cpg.height)
            np.testing.assert_allclose(env.cpg.clearance, env.cfg.cpg.clearance)
            env.set_slow(np.zeros((2, 10)), [0, 1])
            env.step_coop(np.zeros((2, 8)))
            np.testing.assert_allclose(env.cpg.clearance, env.cfg.cpg.clearance)  # zero action = nominal
            raw = np.zeros((2, 10))
            raw[:, 9] = [10.0, -10.0]  # saturated: +scale (0.09 m) and clipped -scale (0.01 -> 0.02 m)
            env.set_slow(raw, [0, 1])
            env.step_coop(np.zeros((2, 8)))
            first = env.cpg.clearance[:, 0].copy()
            self.assertTrue(0.05 < first[0] < 0.09 and 0.02 < first[1] < 0.05)  # filtered, not jumped
            for _ in range(30):
                env.episode_length_buf[:] = 0  # stay inside the short test episode
                env.set_slow(raw, [0, 1])
                env.step_coop(np.zeros((2, 8)))
            np.testing.assert_allclose(env.cpg.clearance[:, 0], [0.09, 0.02], atol=1e-3)
        finally:
            env.close()

    def test_fixed_geometry_without_slow_geometry_keeps_eight_actions(self):
        runner = self.runner(fixed_geometry=True)
        try:
            self.assertEqual(runner.env.slow_action_dim, 8)
            np.testing.assert_allclose(runner.env.cpg.clearance, runner.env.cfg.cpg.clearance)
        finally:
            runner.env.close()

    def test_reward_decomposition_weighted_and_constrained(self):
        for objective, weight in (("weighted", 0.003), ("weighted", 0.5), ("energy_constrained", 0.003)):
            runner = self.runner(objective=objective, intervention_weight=0.0, energy_weight=weight)
            env = runner.env
            try:
                env.lagrange = 3.0
                _, reward, done, info = env.step_coop(np.zeros((2, 8)))
                self.assertFalse(done.any())
                task, energy = info["task_reward"], info["energy_cost"]
                self.assertTrue((energy > 0).all())
                expected = (task - weight * energy if objective == "weighted"
                            else (3.0 * task - energy) / 4.0)
                np.testing.assert_allclose(reward.numpy(), expected, rtol=1e-5, atol=1e-7)
            finally:
                env.close()

    def test_dual_ascent_direction_and_bounds(self):
        runner = self.runner(objective="energy_constrained", lagrange_init=1.0, lagrange_lr=0.5, lagrange_max=2.0)
        try:
            runner.task_reference = 0.010
            runner.last_rates = dict(task_rate=0.005, energy_rate=0.0)  # below 0.95 * reference
            self.assertGreater(runner.update_lagrange()["lagrange"], 1.0)
            for _ in range(10):
                runner.update_lagrange()
            self.assertEqual(runner.env.lagrange, 2.0)
            runner.last_rates = dict(task_rate=0.03, energy_rate=0.0)  # constraint slack
            for _ in range(20):
                runner.update_lagrange()
            self.assertEqual(runner.env.lagrange, 0.0)
        finally:
            runner.env.close()

    def test_reference_measurement_resets_and_training_requires_it(self):
        runner = self.runner(objective="energy_constrained", **GEOMETRY)
        try:
            runner.collect()
            with self.assertRaises(RuntimeError):
                runner.update_lagrange()
            reference = runner.measure_task_reference(5)
            self.assertTrue(np.isfinite(reference))
            self.assertFalse(runner.env.episode_length_buf.numpy().any())
            self.assertFalse(runner.env.slow.any())
            buffers, _, _ = runner.collect()
            runner.update(buffers)
            self.assertIn("lagrange", runner.update_lagrange())
        finally:
            runner.env.close()

    def test_critic_warmup_freezes_actors_only(self):
        runner = self.runner(warmup=1)
        try:
            actors = {r: module_hash(a.actor) for r, a in runner.agents.items()}
            critics = {r: module_hash(a.critic) for r, a in runner.agents.items()}
            runner.update(runner.collect()[0])
            for role, agent in runner.agents.items():
                self.assertEqual(actors[role], module_hash(agent.actor))
                self.assertNotEqual(critics[role], module_hash(agent.critic))
            runner.update(runner.collect()[0])
            self.assertTrue(any(actors[r] != module_hash(a.actor) for r, a in runner.agents.items()))
        finally:
            runner.env.close()

    def test_slow_first_sequence_trains_reflex_on_frozen_slow(self):
        runner = self.runner(stage="sequential_slow_first", **GEOMETRY)
        try:
            self.assertEqual(runner.train_roles, {"reflex"})
            self.assertTrue(runner.env.settings.slow_enabled and runner.env.settings.reflex_enabled)
            slow = module_hash(runner.agents["slow"])
            runner.update(runner.collect()[0])
            self.assertEqual(slow, module_hash(runner.agents["slow"]))
        finally:
            runner.env.close()

    def test_resume_restores_dual_state(self):
        a = self.runner(objective="energy_constrained", **GEOMETRY)
        b = self.runner(objective="energy_constrained", **GEOMETRY)
        try:
            a.measure_task_reference(3)
            a.update(a.collect()[0])
            a.update_lagrange()
            path = Path(self.directory.name) / "dual.pt"
            a.save(path)
            b.load(path)
            self.assertEqual((b.env.lagrange, b.task_reference), (a.env.lagrange, a.task_reference))
        finally:
            a.env.close()
            b.env.close()

    def test_push_defaults_keep_the_fixed_schedule(self):
        runner = self.runner()
        env = runner.env
        try:
            for _ in range(2):
                env.reset_idx(np.array([0, 1]))
                np.testing.assert_allclose(env.push_force, np.zeros((2, 3)))
                np.testing.assert_allclose(env.push_start, [3.0, 3.0])
        finally:
            env.close()

    def test_push_randomization_samples_per_env_within_bounds(self):
        runner = self.runner(push_force=(0.0, 90.0, 0.0), push_force_range=(80.0, 100.0),
                             push_start_range=(2.8, 3.2), push_random_sign=True)
        env = runner.env
        try:
            signs = set()
            for _ in range(20):
                env.reset_idx(np.array([0, 1]))
                magnitude = np.linalg.norm(env.push_force, axis=1)
                self.assertTrue(np.all(magnitude >= 80.0) and np.all(magnitude <= 100.0))
                self.assertTrue(np.all(np.abs(env.push_force[:, 0]) < 1e-12))
                self.assertTrue(np.all(np.abs(env.push_force[:, 2]) < 1e-12))
                self.assertTrue(np.all((env.push_start >= 2.8) & (env.push_start <= 3.2)))
                signs.update(np.sign(env.push_force[:, 1]).tolist())
            self.assertEqual(signs, {-1.0, 1.0})
        finally:
            env.close()

    def test_push_direction_random_samples_horizontal_angles(self):
        runner = self.runner(push_force=(0.0, 90.0, 0.0), push_force_range=(80.0, 100.0),
                             push_direction_random=True)
        env = runner.env
        try:
            xs, ys = [], []
            for _ in range(40):
                env.reset_idx(np.array([0, 1]))
                magnitude = np.linalg.norm(env.push_force, axis=1)
                self.assertTrue(np.all(magnitude >= 80.0) and np.all(magnitude <= 100.0))
                self.assertTrue(np.all(np.abs(env.push_force[:, 2]) < 1e-12))
                xs.extend(env.push_force[:, 0].tolist())
                ys.extend(env.push_force[:, 1].tolist())
            self.assertLess(min(xs), 0.0)
            self.assertGreater(max(xs), 0.0)
            self.assertLess(min(ys), 0.0)
            self.assertGreater(max(ys), 0.0)
        finally:
            env.close()

    def test_direction_enabled_shapes_and_psi(self):
        runner = self.runner(direction_enabled=True, **GEOMETRY)
        env = runner.env
        try:
            self.assertEqual(env.slow_action_dim, 14)
            self.assertEqual(runner.agents["slow"].actor[-1].out_features, 14)
            obs = env.observations_coop()
            self.assertEqual({k: v.shape[1] for k, v in obs.items()},
                             {"base": 68, "slow": 108, "reflex": 127, "critic": 153})
            np.testing.assert_allclose(env.cpg.psi, 0)
            raw = np.zeros((2, 14))
            raw[:, 10:14] = 1.0
            env.set_slow(raw, [0, 1])
            env.step_coop(np.zeros((2, 8)))
            self.assertTrue(np.all(np.abs(env.cpg.psi) > 0))
        finally:
            env.close()

    def test_direction_enabled_without_slow_geometry(self):
        runner = self.runner(direction_enabled=True, fixed_geometry=True)
        try:
            self.assertEqual(runner.env.slow_action_dim, 12)
            obs = runner.env.observations_coop()
            self.assertEqual({k: v.shape[1] for k, v in obs.items()},
                             {"base": 68, "slow": 106, "reflex": 125, "critic": 151})
        finally:
            runner.env.close()

    def test_monolithic_with_geometry_actions(self):
        for direction, obs_dim, actions in ((False, 227, 30), (True, 235, 34)):
            runner = self.runner(stage="monolithic", direction_enabled=direction, **GEOMETRY)
            try:
                self.assertEqual(runner.env.slow_action_dim, 10 + 4 * direction)
                self.assertEqual(runner.shared.norm.mean.shape[0], obs_dim)
                self.assertEqual(runner.shared.log_std.numel(), actions)
                self.assertEqual(runner.train_roles, {"reflex"})
                buffers, _, _ = runner.collect()
                self.assertIn("reflex", buffers)
            finally:
                runner.env.close()

    def test_invalid_settings(self):
        for bad in (dict(slow_geometry=True), dict(objective="energy"), dict(task_margin=0.0),
                    dict(**GEOMETRY, cpg_clearance_floor=0.06), dict(lagrange_init=30.0),
                    dict(push_force_range=(100.0, 80.0)), dict(push_start_range=(-1.0, 1.0)),
                    dict(push_force=(0.0, 0.0, 0.0), push_force_range=(80.0, 100.0)),
                    dict(push_random_sign=True), dict(push_direction_random=True),
                    dict(direction_scale=1.5), dict(direction_scale=-0.1)):
            with self.assertRaises(ValueError):
                CoopSettings(**bad).validate()


if __name__ == "__main__":
    unittest.main()
