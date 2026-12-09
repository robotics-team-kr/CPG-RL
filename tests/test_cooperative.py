"""Research correctness tests, not evidence of learned locomotion performance."""

import contextlib
import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from rsl_rl.models import MLPModel

from legged_gym.algorithms.cooperative_ppo import CooperativePPO, PPOSettings
from legged_gym.algorithms.history_encoder import StateEstimator
from legged_gym.algorithms.multi_rate_rollout import duration_gae
from legged_gym.envs.base.allgaits import GAIT_CONTACT_TIMES
from legged_gym.envs.mini_cheetah.allgaits import MiniCheetahAllGaits
from legged_gym.envs.mini_cheetah.config import (
    MiniCheetahAllGaitsCfg,
    MiniCheetahAllGaitsPPO,
    MiniCheetahAllGaitsPsiCfg,
    MiniCheetahAllGaitsPsiPhiCfg,
)
from legged_gym.envs.mini_cheetah.coop_allgaits import MiniCheetahCoopAllGaits
from legged_gym.envs.mini_cheetah.coop_config import CoopSettings
from legged_gym.scripts.analyze_coop import paired_bootstrap
from legged_gym.scripts.train_coop import make_runner, stage_settings
from legged_gym.utils.agent_factory import policy_contract, runner_config
from legged_gym.utils.coop_events import ContactEvents
from legged_gym.utils.coop_io import load_base, module_hash
from legged_gym.utils.helpers import class_to_dict


def config(n=2):
    cfg = MiniCheetahAllGaitsCfg()
    cfg.env.num_envs = n
    cfg.seed = 123
    cfg.gait.name = "trot"
    return cfg


def fixture_base(directory):
    """Untrained synthetic checkpoint used ONLY to exercise loading and algorithms."""
    cfg, train = config(), MiniCheetahAllGaitsPPO()
    train.policy.actor_hidden_dims = [32, 32]
    env = MiniCheetahAllGaits(cfg)
    try:
        actor_cfg = runner_config(train)["actor"].copy()
        actor_cfg.pop("class_name")
        actor = MLPModel(env.get_observations(), {"actor": ["policy"]}, "actor", 8, **actor_cfg)
        contract = policy_contract(env)
        path = Path(directory) / "model.pt"
        torch.save(
            {
                "actor_state_dict": actor.state_dict(),
                "infos": {"legged_gym": {"contract": contract}},
                "iter": 0,
                "untrained_test_fixture": True,
            },
            path,
        )
        (path.parent / "run_config.json").write_text(
            json.dumps(
                {
                    "task": "mini_cheetah_allgaits",
                    "env": class_to_dict(env.cfg),
                    "train": class_to_dict(train),
                    "contract": contract,
                }
            )
        )
        return path
    finally:
        env.close()


def fixture_psi_base(directory):
    cfg, train = MiniCheetahAllGaitsPsiCfg(), MiniCheetahAllGaitsPPO()
    cfg.env.num_envs, cfg.seed, cfg.gait.name = 2, 123, "trot"
    train.policy.actor_hidden_dims = [32, 32]
    env = MiniCheetahAllGaits(cfg)
    try:
        actor_cfg = runner_config(train)["actor"].copy()
        actor_cfg.pop("class_name")
        actor = MLPModel(env.get_observations(), {"actor": ["policy"]}, "actor", 12, **actor_cfg)
        contract = policy_contract(env)
        path = Path(directory) / "model.pt"
        torch.save(
            {
                "actor_state_dict": actor.state_dict(),
                "infos": {"legged_gym": {"contract": contract}},
                "iter": 0,
                "untrained_test_fixture": True,
            },
            path,
        )
        (path.parent / "run_config.json").write_text(
            json.dumps(
                {
                    "task": "mini_cheetah_allgaits_psi",
                    "env": class_to_dict(env.cfg),
                    "train": class_to_dict(train),
                    "contract": contract,
                }
            )
        )
        return path
    finally:
        env.close()


def fixture_psi_phi_base(directory):
    cfg, train = MiniCheetahAllGaitsPsiPhiCfg(), MiniCheetahAllGaitsPPO()
    cfg.env.num_envs, cfg.seed, cfg.gait.name = 2, 123, "trot"
    train.policy.actor_hidden_dims = [32, 32]
    env = MiniCheetahAllGaits(cfg)
    try:
        actor_cfg = runner_config(train)["actor"].copy()
        actor_cfg.pop("class_name")
        actor = MLPModel(env.get_observations(), {"actor": ["policy"]}, "actor", 12, **actor_cfg)
        contract = policy_contract(env)
        path = Path(directory) / "model.pt"
        torch.save({"actor_state_dict": actor.state_dict(), "infos": {"legged_gym": {"contract": contract}}, "iter": 0}, path)
        (path.parent / "run_config.json").write_text(json.dumps({
            "task": "mini_cheetah_allgaits_psi_phi",
            "env": class_to_dict(env.cfg),
            "train": class_to_dict(train),
            "contract": contract,
        }))
        return path
    finally:
        env.close()


class CooperativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.base_path = fixture_base(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def runner(self, stage="cooperative_spatial", settings=None):
        with contextlib.redirect_stdout(io.StringIO()):
            base, cfg, audit = load_base(self.base_path, 2)
        cfg.env.episode_length_s = 0.11
        env = MiniCheetahCoopAllGaits(cfg, settings or CoopSettings())
        return CooperativePPO(
            env, base, audit, PPOSettings(rollout_steps=13, hidden=(32, 32), epochs=2, minibatches=2), stage=stage
        )

    def test_legacy_identity_ten_thousand_ticks(self):
        cfg = config()
        old = MiniCheetahAllGaits(deepcopy(cfg))
        new = MiniCheetahCoopAllGaits(deepcopy(cfg), CoopSettings(enabled=False))
        rng = np.random.default_rng(9)
        try:
            for _ in range(1000):
                action = rng.uniform(-1, 1, (2, 8))
                a, ar, ad, _ = old.step(action)
                b, br, bd, _ = new.step_coop(action)
                np.testing.assert_array_equal(old.sim.qpos, new.sim.qpos)
                np.testing.assert_array_equal(a["policy"], b["base"])
                np.testing.assert_array_equal(ar, br)
                np.testing.assert_array_equal(ad, bd)
        finally:
            old.close()
            new.close()

    def test_psi_phi_base_coop_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture_psi_phi_base(directory)
            frozen, cfg, audit = load_base(str(path), 2)
            self.assertEqual((cfg.env.num_actions, getattr(cfg.cpg, "observe_direction")), (12, True))
            env = MiniCheetahCoopAllGaits(
                cfg,
                stage_settings(
                    CoopSettings(slow_geometry=True, fixed_geometry=True, fixed_start=True, gait_names=["trot"]),
                    "base",
                ),
            )
            try:
                obs = env.observations_coop()
                self.assertEqual({k: v.shape[1] for k, v in obs.items()},
                                 {"base": 84, "slow": 120, "reflex": 139, "critic": 165})
                env.step_coop(np.zeros((2, 12)))
                self.assertEqual(env.cpg.psi.shape, (2, 4))
            finally:
                env.close()

    def test_psi_base_coop_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture_psi_base(directory)
            frozen, cfg, audit = load_base(str(path), 2)
            self.assertEqual((cfg.env.num_actions, getattr(cfg.cpg, "direction_action")), (12, True))
            env = MiniCheetahCoopAllGaits(
                cfg,
                stage_settings(
                    CoopSettings(slow_geometry=True, fixed_geometry=True, fixed_start=True, gait_names=["trot"]),
                    "base",
                ),
            )
            try:
                obs = env.observations_coop()
                self.assertEqual({k: v.shape[1] for k, v in obs.items()},
                                 {"base": 72, "slow": 108, "reflex": 127, "critic": 153})
                env.step_coop(np.zeros((2, 12)))
                self.assertEqual(env.cpg.psi.shape, (2, 4))
            finally:
                env.close()
            with self.assertRaises(ValueError):
                MiniCheetahCoopAllGaits(cfg, stage_settings(CoopSettings(direction_enabled=True), "base"))

    def test_all_gaits_and_shapes(self):
        for gait in GAIT_CONTACT_TIMES:
            cfg = config(1)
            cfg.gait.name = gait
            env = MiniCheetahCoopAllGaits(cfg)
            try:
                obs = env.observations_coop()
                self.assertEqual(
                    {k: v.shape[-1] for k, v in obs.items()}, {"base": 68, "slow": 102, "reflex": 121, "critic": 147}
                )
                self.assertEqual(env.cpg.gait_names[env.cpg.gait_ids[0]], gait)
            finally:
                env.close()

    def test_phase_bound_mapping_and_causality(self):
        env = MiniCheetahCoopAllGaits(config(), CoopSettings(phase_enabled=True))
        try:
            env.set_slow(np.ones((2, 8)), [0, 1])
            np.testing.assert_allclose(env.observations_coop()["reflex"][:, 68:76], np.tanh(1), rtol=1e-6)
            env.set_reflex(np.full((2, 20), 100.0), [0, 1])
            self.assertLess(np.abs(env.phase_target).max(), np.pi)
            self.assertTrue(np.all(np.abs(env.foot_target) <= env.settings.foot_scale))
            for _ in range(20):
                env.step_coop(np.zeros((2, 8)))
                self.assertTrue(np.isfinite(env.cpg.theta).all())
                self.assertTrue(((env.cpg.theta >= 0) & (env.cpg.theta < 2 * np.pi)).all())
        finally:
            env.close()

    def test_contact_debounce_guard(self):
        events = ContactEvents(1)
        events.guard[:] = 0
        phase = np.full((1, 4), np.pi / 2)
        for _ in range(2):
            events.update(np.ones((1, 4), bool), phase, 0.001, np.array([True]))
        self.assertFalse(events.contact.any())
        for _ in range(5):
            events.update(np.ones((1, 4), bool), phase, 0.001, np.array([True]))
        self.assertTrue(events.early.all())
        events.reset([0])
        for _ in range(20):
            events.update(np.ones((1, 4), bool), phase, 0.001, np.array([True]))
        self.assertFalse(events.early.any())

    def test_duration_gae_timeout_does_not_leak_reset(self):
        gamma = 0.9
        macro = sum(gamma**i for i in range(5))
        advantages, returns = duration_gae(
            [macro, 100], [0, 0], [2, 0], [5, 1], [False, True], [True, True], gamma, 0.95
        )
        self.assertAlmostEqual(returns[0], macro + gamma**5 * 2)
        self.assertEqual(advantages[1], 100)
        _, returns = duration_gae([1 + gamma], [0], [999], [2], [True], [True], gamma, 0.95)
        self.assertAlmostEqual(returns[0], 1 + gamma)

    def test_paused_simulation_does_not_advance(self):
        env = MiniCheetahCoopAllGaits(config())
        try:
            saved = env.sim.qpos[1].copy(), env.cpg.theta[1].copy()
            env.set_slow(np.zeros((1, 8)), [0])
            env.set_reflex(np.zeros((1, 20)), [0])
            env.step_coop(np.zeros((2, 8)), [True, False])
            np.testing.assert_array_equal(saved[0], env.sim.qpos[1])
            np.testing.assert_array_equal(saved[1], env.cpg.theta[1])
            self.assertEqual(int(env.episode_length_buf[1]), 0)
        finally:
            env.close()

    def test_real_terrain_contact_and_lowered_geometry(self):
        for terrain in ("raised", "lowered", "irregular", "friction"):
            env = MiniCheetahCoopAllGaits(config(1), CoopSettings(terrain=terrain, fixed_start=True))
            try:
                # Drop the feet onto a course surface that is not the floor plane.
                env.sim.qpos[0, 0] = 2.0
                for _ in range(30):
                    env.step_coop(np.zeros((1, 8)))
                    if env.sim.foot_contacts[:, :, 0].any():
                        break
                self.assertTrue(env.sim.foot_contacts[:, :, 0].any(), terrain)
                self.assertLess(env.sim.model.geom_pos[env.sim.model.geom("floor").id, 2], 0)
            finally:
                env.close()

    def test_fixed_course_speed_overrides_turning_sampler(self):
        runner = make_runner(
            self.base_path, CoopSettings(fixed_start=True), PPOSettings(), "base",
            num_envs=2, device="cpu", speed=0.5,
        )
        try:
            self.assertFalse(runner.env.cfg.commands.turning_mixture)
            for _ in range(3):
                runner.env._resample_commands(np.arange(2))
                np.testing.assert_array_equal(runner.env.commands, [[.5, 0, 0], [.5, 0, 0]])
        finally:
            runner.env.close()

    def test_joint_zero_identity_order_filter_and_pause(self):
        joint = MiniCheetahCoopAllGaits(config(), stage_settings(CoopSettings(intervention_weight=0), "joint_residual"))
        base = MiniCheetahCoopAllGaits(config(), stage_settings(CoopSettings(intervention_weight=0), "base"))
        try:
            for _ in range(8):
                joint.set_reflex(np.zeros((2, 12)), [0, 1])
                joint.step_coop(np.zeros((2, 8)))
                base.step_coop(np.zeros((2, 8)))
                np.testing.assert_array_equal(joint.sim.qpos, base.sim.qpos)
            raw = np.zeros((1, 12))
            raw[0, 4] = 1  # FL hip, not a transposed leg/joint index
            joint.set_reflex(raw, [0])
            expected = np.zeros((2, 12))
            expected[0, 4] = np.tanh(1) * joint.settings.joint_scale[1]
            np.testing.assert_array_equal(joint.joint_target, expected)
            before = joint.sim.qpos[1].copy()
            joint.step_coop(np.zeros((2, 8)), [True, False])
            np.testing.assert_allclose(joint.joint_filtered, expected * (1 - np.exp(-.01 / .02)), atol=1e-12)
            np.testing.assert_array_equal(joint.sim.qpos[1], before)
            self.assertEqual(np.count_nonzero(joint.joint_filtered), 1)
            self.assertGreater(joint.joint_offset_squared[0], 0)
            joint.reset_idx([0])
            self.assertFalse(joint.joint_filtered.any())
        finally:
            joint.close()
            base.close()

    def test_matched_residual_shapes_training_and_resume(self):
        for stage, actions in (("joint_residual", 12), ("spatial_reflex", 16)):
            settings = stage_settings(CoopSettings(
                intervention_weight=0, terrain="irregular", randomize_terrain=True,
                terrain_height_range=(.01, .025), level_tile_fraction=.2, fixed_start=True,
            ), stage)
            a = self.runner(stage, settings)
            b = None
            try:
                self.assertEqual(a.agents["reflex"].log_std.numel(), actions)
                self.assertEqual(a.env.observations_coop()["reflex"].shape[1], 121)
                before = module_hash(a.base)
                buffers, _, _ = a.collect()
                stats = a.update(buffers)
                self.assertGreater(stats["reflex_grad_norm"], 0)
                self.assertEqual(before, module_hash(a.base))
                path = Path(self.directory.name) / (stage + ".pt")
                a.save(path)
                buffers, _, _ = a.collect()
                expected = a.update(buffers)
                b = self.runner(stage, settings)
                b.load(path)
                buffers, _, _ = b.collect()
                self.assertEqual(expected, b.update(buffers))
                np.testing.assert_array_equal(a.env.sim.qpos, b.env.sim.qpos)
                np.testing.assert_array_equal(a.env.episode_terrain_height, b.env.episode_terrain_height)
            finally:
                a.env.close()
                if b:
                    b.env.close()

    def test_blind_actors_get_no_contact_but_critic_does(self):
        settings = dict(fixed_start=True, gait_names=["trot"])
        env = MiniCheetahCoopAllGaits(config(2), CoopSettings(**settings, actor_contact=False, actor_torque=True, reflex_phase=True))
        ref = MiniCheetahCoopAllGaits(config(2), CoopSettings(**settings))
        try:
            for e in (env, ref):
                for _ in range(40):
                    e.step_coop(np.zeros((2, 8)))
            obs, ref_obs = env.observations_coop(), ref.observations_coop()
            base, slow = obs["base"].shape[1], env.slow_action_dim
            self.assertTrue(ref_obs["reflex"][:, base + slow : base + slow + 16].abs().sum() > 0)  # oracle contact exists
            self.assertEqual(obs["reflex"][:, base + slow : base + slow + 16].abs().sum().item(), 0)
            self.assertEqual(obs["slow"][:, base + 9 : base + 17].abs().sum().item(), 0)
            self.assertEqual(obs["reflex"].shape[1], ref_obs["reflex"].shape[1] + 12 + 8)
            self.assertEqual(obs["slow"].shape[1], ref_obs["slow"].shape[1] + 12)
            torque = obs["slow"][:, -12:].numpy()
            np.testing.assert_allclose(torque, env.sim.actuator_force / env.torque_limit, rtol=1e-5, atol=1e-6)
            self.assertEqual(obs["critic"].shape, ref_obs["critic"].shape)  # privileged contact stays in the critic
        finally:
            env.close()
            ref.close()

    def test_privileged_critic_sees_step_and_rough_fraction_varies(self):
        env = MiniCheetahCoopAllGaits(config(2), CoopSettings(
            fixed_start=True, terrain="raised", terrain_seed=5100, terrain_height=0.03, critic_privileged=True))
        plain = MiniCheetahCoopAllGaits(config(2), CoopSettings(fixed_start=True, terrain="raised", terrain_seed=5100))
        try:
            heights = env.ground_height(np.linspace(0, 5, 101)[None].repeat(2, 0))
            np.testing.assert_allclose(np.unique(np.round(heights, 6)), [0, 0.03])
            self.assertEqual(env.critic_observation().shape[1], plain.critic_observation().shape[1] + 20)
            self.assertEqual(env.observations_coop()["reflex"].shape, plain.observations_coop()["reflex"].shape)
        finally:
            env.close()
            plain.close()
        env = MiniCheetahCoopAllGaits(config(64), CoopSettings(
            fixed_start=True, terrain="irregular", randomize_terrain=True,
            terrain_height_range=(.02, .03), rough_tile_fraction_range=(.1, 1.)))
        try:
            tops = (env.sim.batch.expand("geom_pos") + env.sim.batch.expand("geom_size"))[:, env._course_ids, 2]
            rough = (np.abs(tops) > 1e-12).mean(axis=1)
            self.assertLess(rough.min(), .3)
            self.assertGreater(rough.max(), .8)
        finally:
            env.close()

    def test_evaluation_restores_observation_settings_from_checkpoint(self):
        from legged_gym.scripts.eval_coop import evaluate

        flags = dict(actor_contact=False, actor_torque=True, reflex_phase=True, critic_privileged=True)
        runner = self.runner(settings=CoopSettings(fixed_start=True, gait_names=["trot"], **flags))
        path = Path(self.directory.name) / "blind.pt"
        try:
            runner.save(path)
        finally:
            runner.env.close()
        scenarios = {"split": "smoke", "scenarios": [
            {"id": "a", "seed": 1, "gait": "trot", "speed": 0.4, "terrain": "flat", "episode_seconds": 0.1}]}
        models = {"base_checkpoint": str(self.base_path), "models": [{"name": "m", "checkpoint": str(path)}]}
        with contextlib.redirect_stdout(io.StringIO()):
            rows = evaluate(models, scenarios, Path(self.directory.name) / "eval_blind")
        self.assertEqual(len(rows), 1)

    def fixed_estimator(self, name):
        """Estimator that always reports forward velocity 0.7 and contact on feet 0 and 2."""
        model = StateEstimator(45)
        with torch.no_grad():
            model.net[-1].weight.zero_()
            model.net[-1].bias.copy_(torch.tensor([0.7, 0, 0, 5, -5, 5, -5]))
        path = Path(self.directory.name) / name
        torch.save(dict(frame_dim=45, model=model.state_dict()), path)
        return str(path)

    def test_estimated_sensing_replaces_true_velocity_and_contact_in_every_actor(self):
        runner = self.runner(settings=CoopSettings(
            fixed_start=True, gait_names=["trot"], actor_contact=False, estimator=self.fixed_estimator("est.pt")))
        try:
            for _ in range(20):
                runner.act_step(deterministic=False)
            env, obs = runner.env, runner.observe()
            frame = env.proprio_frame()
            self.assertEqual(frame.shape[1], 45)
            np.testing.assert_allclose(frame[:, 3:6], env.base_ang_vel, atol=1e-6)  # IMU, not linear velocity
            np.testing.assert_array_equal(env.window()[:, -1], frame)  # the newest window frame is the current one
            for key in ("base", "slow", "reflex"):
                np.testing.assert_allclose(obs[key][:, 3:6].numpy(), [[0.7, 0, 0]] * 2, atol=1e-6)
                np.testing.assert_array_equal(obs[key][:, 12:16].numpy(), [[1, 0, 1, 0]] * 2)
            np.testing.assert_allclose(obs["reflex"][:, -4:].numpy(), torch.sigmoid(torch.tensor([[5., -5, 5, -5]] * 2)), atol=1e-6)
            self.assertFalse(np.allclose(env.obs_buf["policy"][:, 3:6].numpy(), 0.7))  # the true value still differs
        finally:
            runner.env.close()

    def test_estimated_events_come_from_the_estimator_and_reach_the_actors(self):
        flags = dict(fixed_start=True, gait_names=["trot"], actor_contact=False, estimator=self.fixed_estimator("est_ev.pt"))
        with self.assertRaises(ValueError):
            CoopSettings(fixed_start=True, estimated_events=True).validate()
        runner = self.runner(settings=CoopSettings(**flags, estimated_events=True))
        blind = self.runner(settings=CoopSettings(**flags))
        try:
            for r in (runner, blind):
                for _ in range(40):
                    r.act_step(deterministic=False)
            np.testing.assert_array_equal(runner.env.estimated_contact, [[1, 0, 1, 0]] * 2)
            np.testing.assert_array_equal(runner.env.events.contact, [[1, 0, 1, 0]] * 2)  # debounced estimate, not the simulator
            obs, base, slow = runner.observe(), runner.env.observations_coop()["base"].shape[1], runner.env.slow_action_dim
            features = obs["reflex"][:, base + slow : base + slow + 16]
            np.testing.assert_allclose(features[:, :4].numpy(), runner.env.events.early - runner.env.events.late)
            self.assertEqual(blind.observe()["reflex"][:, base + slow : base + slow + 16].abs().sum().item(), 0)
        finally:
            runner.env.close()
            blind.env.close()

    def test_contact_phase_feedback_follows_the_local_rule(self):
        env = MiniCheetahCoopAllGaits(config(2), CoopSettings(fixed_start=True, gait_names=["trot"], phase_feedback=2.0))
        try:
            self.assertIsNone(MiniCheetahCoopAllGaits._phase_feedback(type("E", (), {"settings": CoopSettings()})()))
            env.cpg.theta[:] = [[0.75 * np.pi, 1.75 * np.pi, 1.25 * np.pi, 0.25 * np.pi]] * 2
            env.sensor_contact[:] = [[1, 1, 0, 0]] * 2
            rate = env._phase_feedback()[0]
            self.assertGreater(rate[0], 0)  # loaded late swing: hurry into stance
            self.assertLess(rate[1], 0)  # loaded late stance: hold support
            self.assertLess(rate[2], 0)  # unloaded early stance: wait, foot keeps searching down
            self.assertEqual(rate[3], 0)  # unloaded swing: nominal
            np.testing.assert_allclose(np.abs(rate[:3]), 2.0 * np.sqrt(0.5), atol=1e-12)
            theta = env.cpg.theta.copy()
            env.step_coop(np.zeros((2, env.num_actions)))
            self.assertFalse(np.allclose(env.cpg.theta, theta))
        finally:
            env.close()

    def test_accelerometer_reads_gravity_at_rest_and_the_push(self):
        env = MiniCheetahCoopAllGaits(config(2), CoopSettings(fixed_start=True, gait_names=["trot"], imu_accel=True, actor_torque=True))
        ref = MiniCheetahCoopAllGaits(config(2), CoopSettings(fixed_start=True, gait_names=["trot"], actor_torque=True))
        try:
            np.testing.assert_allclose(env.accel, -env.projected_gravity, atol=1e-9)  # reset: specific force = -g only
            obs, ref_obs = env.observations_coop(), ref.observations_coop()
            self.assertEqual(obs["slow"].shape[1], ref_obs["slow"].shape[1] + 3)
            self.assertEqual(obs["reflex"].shape[1], ref_obs["reflex"].shape[1] + 3)
            self.assertEqual(env.proprio_frame().shape[1], 48)
            velocity = env.base_lin_vel_w.copy()
            env.step_coop(np.zeros((2, env.num_actions)))
            world = (env.base_lin_vel_w - velocity) / env.dt + [0, 0, 9.81]
            from legged_gym.envs.base.legged_robot import rotate_inverse
            np.testing.assert_allclose(env.accel, rotate_inverse(env.base_quat, world) / 9.81, atol=1e-9)
            np.testing.assert_allclose(env.observations_coop()["reflex"][:, -3:].numpy(), env.accel, atol=1e-6)
        finally:
            env.close()
            ref.close()

    def encoder_runner(self):
        with contextlib.redirect_stdout(io.StringIO()):
            base, cfg, audit = load_base(self.base_path, 2)
        cfg.env.episode_length_s = 0.6
        settings = CoopSettings(fixed_start=True, gait_names=["trot"], actor_contact=False, encoder=True,
                                estimator=self.fixed_estimator("est_enc.pt"))
        params = PPOSettings(rollout_steps=50, hidden=(32, 32), epochs=2, minibatches=2, encoder_latent=8,
                             representation_steps=3, representation_batch=16)
        return CooperativePPO(MiniCheetahCoopAllGaits(cfg, settings), base, audit, params)

    def test_encoder_prediction_error_is_causal_and_resets_with_the_episode(self):
        runner = self.encoder_runner()
        try:
            env = runner.env
            for _ in range(15):
                runner.act_step(deterministic=False)
            commanded = np.concatenate((env.slow, env.foot_target.reshape(2, -1), env.actions), axis=1)
            np.testing.assert_array_equal(env.efference, commanded)  # the command that produced the current frame
            obs = runner.observe()
            history, efference = env.history.copy(), env.efference.copy()
            # Observing again, or changing the command for the next step, cannot change what the Reflex sees now.
            env.set_reflex(np.ones((2, env.reflex_action_dim)), np.arange(2))
            np.testing.assert_array_equal(runner.observe()["reflex"][:, -45 - 1:], obs["reflex"][:, -45 - 1:])
            np.testing.assert_array_equal(env.history, history)
            np.testing.assert_array_equal(env.efference, efference)
            env.reset_idx([0])
            env.compute_observations()
            obs = runner.observe()
            self.assertEqual(env.history_age[0], 0)
            np.testing.assert_array_equal(env.history[0], np.repeat(env.proprio_frame()[:1], len(env.history[0]), 0))
            self.assertEqual(obs["reflex"][0, -45 - 1:].abs().sum().item(), 0)  # no previous frame: error and flag zero
            self.assertEqual(obs["reflex"][1, -1].item(), 1)
        finally:
            runner.env.close()

    def test_encoder_trains_from_critic_and_spr_and_resumes_exactly(self):
        a, b = self.encoder_runner(), None
        try:
            obs = a.observe()
            self.assertEqual(obs["slow"].shape[1] - a.env.observations_coop()["slow"].shape[1], 8)
            self.assertEqual(obs["critic"].shape[1] - a.env.observations_coop()["critic"].shape[1], 8)
            encoder = deepcopy(a.encoder.enc.state_dict())
            buffers, _, _ = a.collect()
            stats = a.update(buffers)
            self.assertTrue(np.isfinite(stats["spr_loss"]))
            self.assertTrue(any((encoder[k] != v).any() for k, v in a.encoder.enc.state_dict().items()))
            path = Path(self.directory.name) / "encoder.pt"
            a.save(path)
            buffers, _, _ = a.collect()
            expected = a.update(buffers)
            b = self.encoder_runner()
            b.load(path)
            buffers, _, _ = b.collect()
            self.assertEqual(expected, b.update(buffers))
            self.assertEqual(module_hash(a.encoder), module_hash(b.encoder))
            np.testing.assert_array_equal(a.env.history, b.env.history)
        finally:
            a.env.close()
            if b:
                b.env.close()

    def test_critic_loss_reaches_encoder_but_actor_inputs_are_detached(self):
        runner = self.encoder_runner()
        try:
            buffers, _, _ = runner.collect()
            data = buffers["slow"].tensors(runner.device)
            batch = torch.arange(len(data["obs"]))
            runner.encoder.zero_grad()
            runner.agents["slow"].value(runner.critic_input(data, batch)).sum().backward()
            self.assertGreater(sum(p.grad.abs().sum() for p in runner.encoder.enc.parameters()), 0)
            self.assertFalse(data["obs"].requires_grad)
        finally:
            runner.env.close()

    def test_slow_terrain_diagnostic_reaches_only_the_slow_actor(self):
        settings = dict(fixed_start=True, terrain="raised", terrain_seed=5100, terrain_height=0.03)
        env = MiniCheetahCoopAllGaits(config(2), CoopSettings(**settings, slow_terrain=True))
        ref = MiniCheetahCoopAllGaits(config(2), CoopSettings(**settings))
        try:
            obs, ref_obs = env.observations_coop(), ref.observations_coop()
            self.assertEqual(obs["slow"].shape[1], ref_obs["slow"].shape[1] + 13)
            self.assertEqual(obs["reflex"].shape, ref_obs["reflex"].shape)
            foot_x = env.feet_pos[:, :, 0]
            np.testing.assert_allclose(obs["slow"][:, -13:-9].numpy(), env.ground_height(foot_x) / 0.05, atol=1e-6)
            np.testing.assert_allclose(obs["slow"][:, -1].numpy(), 0.6, atol=1e-6)  # 0.03 m / 0.05
        finally:
            env.close()
            ref.close()
        under = MiniCheetahCoopAllGaits(config(2), CoopSettings(**settings, slow_terrain=True, slow_terrain_ahead=False))
        try:
            obs = under.observations_coop()
            self.assertEqual(obs["slow"].shape[1], ref_obs["slow"].shape[1] + 5)
            np.testing.assert_allclose(obs["slow"][:, -5:-1].numpy(), under.ground_height(under.feet_pos[:, :, 0]) / 0.05, atol=1e-6)
        finally:
            under.close()
        legs = MiniCheetahCoopAllGaits(config(2), CoopSettings(
            **settings, slow_terrain=True, slow_terrain_ahead=False, slow_terrain_height=False))
        try:
            obs = legs.observations_coop()
            self.assertEqual(obs["slow"].shape[1], ref_obs["slow"].shape[1] + 4)
            np.testing.assert_allclose(obs["slow"][:, -4:].numpy(), legs.ground_height(legs.feet_pos[:, :, 0]) / 0.05, atol=1e-6)
        finally:
            legs.close()

    def test_forward_speed_range_commands_never_turn(self):
        runner = make_runner(self.base_path, CoopSettings(fixed_start=True, gait_names=["trot"]), PPOSettings(),
                             "cooperative_spatial", 32, 1, "cpu", 20, (0.2, 0.8))
        try:
            runner.env._resample_commands(np.arange(32))
            commands = runner.env.commands
            self.assertTrue(np.all((commands[:, 0] >= 0.2) & (commands[:, 0] <= 0.8)))
            self.assertGreater(np.ptp(commands[:, 0]), 0.2)
            self.assertEqual(np.abs(commands[:, 1:]).max(), 0)
        finally:
            runner.env.close()

    def test_sparse_rough_tiles_leave_flat_gaps(self):
        env = MiniCheetahCoopAllGaits(config(16), CoopSettings(
            fixed_start=True, terrain="irregular", randomize_terrain=True,
            terrain_height_range=(.02, .03), rough_tile_fraction=.3,
        ))
        try:
            tops = (env.sim.batch.expand("geom_pos") + env.sim.batch.expand("geom_size"))[:, env._course_ids, 2]
            flat = np.isclose(tops, 0, atol=1e-12).mean()
            self.assertGreater(flat, .55)
            self.assertLess(flat, .85)
        finally:
            env.close()

    def test_terrain_mixture_and_serialized_rng(self):
        env = MiniCheetahCoopAllGaits(config(64), CoopSettings(
            fixed_start=True, terrain="irregular", randomize_terrain=True,
            terrain_height_range=(.01, .025), level_tile_fraction=.2,
        ))
        try:
            amplitudes = env.episode_terrain_height.copy()
            self.assertTrue(np.any(amplitudes == 0))
            self.assertTrue(np.any(amplitudes >= .01))
            self.assertTrue(np.all(amplitudes <= .025))
            tops = (env.sim.batch.expand("geom_pos") + env.sim.batch.expand("geom_size"))[:, env._course_ids, 2]
            np.testing.assert_allclose(tops[amplitudes == 0], 0, atol=1e-15)
            self.assertTrue(np.all(np.abs(tops) <= amplitudes[:, None] + 1e-15))
            state = env.state_dict()
            env.reset_idx(np.arange(64))
            expected = env.episode_terrain_height.copy()
            env.load_state_dict(state)
            env.reset_idx(np.arange(64))
            np.testing.assert_array_equal(expected, env.episode_terrain_height)
        finally:
            env.close()

    def test_wide_course_geometry_and_exit_are_separate_from_fall(self):
        settings = CoopSettings(
            fixed_start=True, terrain="irregular", terrain_height=0,
            course_half_width=5, course_edge_margin=.5, terminate_on_course_exit=True,
        )
        env = MiniCheetahCoopAllGaits(config(1), settings)
        try:
            ids = [i for i in range(env.sim.model.ngeom) if env.sim.model.geom(i).name.startswith("course_")]
            np.testing.assert_array_equal(env.sim.model.geom_size[ids, 1], 5)
            env.sim.qpos[0, 1] = 4.6
            env.sim.qvel[0] = 0
            _, _, done, info = env.step_coop(np.zeros((1, 8)))
            self.assertTrue(done[0])
            row = info["episodes"][0]
            self.assertEqual(row["termination_reason"], "course_exit")
            self.assertFalse(row["failure"])
            self.assertFalse(row["completed"])
            self.assertFalse(row["timeout"])
            self.assertTrue(row["course_exited"])
            self.assertGreater(row["max_lateral_deviation_m"], 4.5)
            self.assertAlmostEqual(row["first_course_exit_time"], env.dt)
            self.assertEqual(env.max_lateral_deviation[0], 0)
            self.assertFalse(info["time_outs"][0])  # leaving the course stays terminal
        finally:
            env.close()

    def test_course_completion_bootstraps_like_timeout(self):
        env = MiniCheetahCoopAllGaits(config(1), CoopSettings(fixed_start=True, terrain="irregular", terrain_height=0))
        try:
            env.sim.qpos[0, 0] = env.start_xy[0, 0] + env.settings.course_length + .1
            env.sim.qvel[0] = 0
            _, _, done, info = env.step_coop(np.zeros((1, 8)))
            self.assertTrue(done[0])
            self.assertTrue(info["episodes"][0]["completed"])
            self.assertTrue(info["time_outs"][0])
        finally:
            env.close()

    def test_async_macros_gradients_and_frozen_base(self):
        runner = self.runner()
        try:
            runner.env.episode_length_buf[0] = runner.env.max_episode_length - 2
            before = module_hash(runner.base)
            buffers, episodes, steps = runner.collect()
            self.assertIn(2, runner.last_durations["slow"])
            self.assertEqual(sum(runner.last_durations["slow"]), steps)
            self.assertEqual(sum(runner.last_durations["reflex"]), steps)
            self.assertFalse(runner.env.slow_countdown.any())
            stats = runner.update(buffers)
            self.assertGreater(stats["slow_grad_norm"], 0)
            self.assertGreater(stats["reflex_grad_norm"], 0)
            self.assertEqual(before, module_hash(runner.base))
            self.assertTrue(episodes)
        finally:
            runner.env.close()

    def test_exact_resume(self):
        a = self.runner()
        b = None
        try:
            buffers, _, _ = a.collect()
            a.update(buffers)
            path = Path(self.directory.name) / "resume.pt"
            a.save(path)
            buffers_a, _, _ = a.collect()
            stats_a = a.update(buffers_a)
            qpos = a.env.sim.qpos.copy()
            b = self.runner()
            b.load(path)
            buffers_b, _, _ = b.collect()
            stats_b = b.update(buffers_b)
            np.testing.assert_array_equal(qpos, b.env.sim.qpos)
            self.assertEqual(stats_a, stats_b)
            for role in a.agents:
                self.assertEqual(module_hash(a.agents[role]), module_hash(b.agents[role]))
        finally:
            a.env.close()
            if b:
                b.env.close()

    def test_frozen_branch(self):
        runner = self.runner(stage="sequential")
        try:
            original = module_hash(runner.agents["reflex"])
            buffers, _, _ = runner.collect()
            runner.update(buffers)
            self.assertEqual(original, module_hash(runner.agents["reflex"]))
        finally:
            runner.env.close()

    def test_monolithic_and_same_rate(self):
        for stage, settings in [
            ("monolithic", CoopSettings()),
            ("same_rate_20", CoopSettings(slow_interval=5, reflex_interval=5)),
        ]:
            runner = self.runner(stage, settings)
            try:
                buffers, _, steps = runner.collect()
                stats = runner.update(buffers)
                self.assertTrue(np.isfinite(stats["reflex_loss"]))
                self.assertEqual(sum(runner.last_durations["reflex"]), steps)
            finally:
                runner.env.close()

    def test_bootstrap_units(self):
        rows = [
            dict(method=m, training_seed=str(seed), scenario=str(i), completed=str(value))
            for seed in range(3)
            for i in range(4)
            for m, value in [("base", False), ("coop", True)]
        ]
        result = paired_bootstrap(rows, "base", "coop", "completed", samples=100)
        self.assertEqual(result["delta"], 1)
        self.assertEqual(result["training_seeds"], 3)

    def test_joint_ppo_counts_slow_decisions_once(self):
        runner = self.runner("monolithic")
        try:
            buffers, _, _ = runner.collect()
            data = buffers["reflex"].tensors("cpu")
            self.assertEqual(int(data["slow_due"].sum()), len(runner.last_durations["slow"]))
            with torch.no_grad():
                r = runner.shared.distribution(data["obs"], "reflex")
                s = runner.shared.distribution(data["slow_obs"], "slow")
                logp = r.log_prob(data["action"]).sum(-1) + data["slow_due"] * s.log_prob(data["slow_action"]).sum(-1)
            torch.testing.assert_close(logp, data["logp"])
        finally:
            runner.env.close()

    def test_popart_preserves_values(self):
        runner = self.runner()
        try:
            agent = runner.agents["slow"]
            state = runner.env.observations_coop()["critic"]
            before = agent.value(state).detach().clone()
            agent.normalize_returns(torch.tensor([-10.0, 20.0, 40.0]), runner.optimizers["slow"])
            torch.testing.assert_close(before, agent.value(state), atol=2e-6, rtol=2e-5)
        finally:
            runner.env.close()

    def test_random_terrain_and_dynamics_resume(self):
        settings = CoopSettings(
            terrain="irregular",
            randomize_terrain=True,
            randomize_dynamics=True,
            fixed_start=True,
            contact_delay_steps=1,
            contact_dropout=0.1,
            velocity_noise=0.02,
        )
        a = self.runner(settings=settings)
        b = None
        try:
            buffers, _, _ = a.collect()
            a.update(buffers)
            path = Path(self.directory.name) / "terrain_resume.pt"
            a.save(path)
            buffers, _, _ = a.collect()
            expected = a.update(buffers)
            b = self.runner(settings=settings)
            b.load(path)
            buffers, _, _ = b.collect()
            actual = b.update(buffers)
            self.assertEqual(expected, actual)
            np.testing.assert_array_equal(a.env.sim.qpos, b.env.sim.qpos)
        finally:
            a.env.close()
            if b:
                b.env.close()

    def test_force_energy_and_observation_corruption(self):
        clean = MiniCheetahCoopAllGaits(config(1), CoopSettings())
        pushed = MiniCheetahCoopAllGaits(
            config(1), CoopSettings(push_start=0, push_force=(0, 50, 0), contact_dropout=1.0)
        )
        try:
            for _ in range(5):
                clean.step_coop(np.zeros((1, 8)))
                obs, _, _, _ = pushed.step_coop(np.zeros((1, 8)))
            self.assertGreater(np.linalg.norm(clean.sim.qvel - pushed.sim.qvel), 1e-4)
            self.assertTrue(np.all(pushed.absolute_energy >= pushed.positive_energy))
            self.assertTrue(torch.equal(obs["base"], obs["reflex"][:, :68]))
            self.assertEqual(float(obs["base"][:, 12:16].sum()), 0.0)
            self.assertFalse(pushed.events.contact.any())
        finally:
            clean.close()
            pushed.close()


if __name__ == "__main__":
    unittest.main()
