"""Knee IK branches (forward/backward/inward) and policy-controlled stance/clearance geometry."""

import unittest

import numpy as np

from legged_gym.envs.base.cpg import inverse_kinematics
from legged_gym.envs.mini_cheetah.allgaits import MiniCheetahAllGaits
from legged_gym.envs.mini_cheetah.config import MiniCheetahAllGaitsCfg, MiniCheetahAllGaitsGeometryActionCfg
from legged_gym.envs.mini_cheetah.mini_cheetah import asset_knee_sign

L = (0.062, 0.209, 0.18)


def planar_fk(hip, knee):
    return (L[1] * np.sin(hip) + L[2] * np.sin(hip + knee),
            L[1] * np.cos(hip) + L[2] * np.cos(hip + knee), L[1] * np.sin(hip))


class KneeGeometryTests(unittest.TestCase):
    def test_both_branches_reach_target_with_knee_on_requested_side(self):
        feet = np.zeros((1, 4, 3))
        feet[0, :, 0], feet[0, :, 1], feet[0, :, 2] = 0.05, np.array([-1, 1, -1, 1]) * L[0], -0.27
        for sign in (-1, 1):
            q = inverse_kinematics(feet, L, knee_sign=sign).reshape(4, 3)
            x, depth, knee_x = planar_fk(q[1, 1], q[1, 2])
            self.assertAlmostEqual(x, 0.05, places=6)
            self.assertAlmostEqual(depth, 0.27, places=6)
            self.assertEqual(np.sign(q[1, 2]), sign)
            self.assertEqual(np.sign(knee_x), -sign)  # knee_sign -1 -> knee ahead of hip

    def test_asset_selects_branch_and_default_is_knee_inward(self):
        self.assertEqual(asset_knee_sign("mini_cheetah/mini_cheetah.xml").tolist(), [-1] * 4)
        self.assertEqual(asset_knee_sign("mini_cheetah/mini_cheetah_knee_backward.xml").tolist(), [1] * 4)
        self.assertEqual(asset_knee_sign(MiniCheetahAllGaitsCfg().asset.file).tolist(), [1, 1, -1, -1])

    def test_per_leg_sign_matches_scalar_branches(self):
        feet = np.zeros((3, 4, 3))
        feet[..., 0], feet[..., 1], feet[..., 2] = 0.03, np.array([-1, 1, -1, 1]) * L[0], -0.27
        mixed = inverse_kinematics(feet, L, knee_sign=[1, 1, -1, -1]).reshape(3, 4, 3)
        np.testing.assert_allclose(mixed[:, :2], inverse_kinematics(feet, L, 1).reshape(3, 4, 3)[:, :2])
        np.testing.assert_allclose(mixed[:, 2:], inverse_kinematics(feet, L, -1).reshape(3, 4, 3)[:, 2:])
        with self.assertRaises(ValueError):
            inverse_kinematics(feet, L, knee_sign=[1, 0, 1, 1])

    def test_geometry_actions_set_filtered_height_and_clearance(self):
        cfg = MiniCheetahAllGaitsGeometryActionCfg()
        cfg.env.num_envs = 2
        env = MiniCheetahAllGaits(cfg)
        try:
            self.assertEqual((env.num_obs, env.num_actions), (72, 10))
            actions = np.zeros((2, 10))
            actions[:, 8], actions[:, 9] = 1, -1
            env.cpg.set_actions(actions)
            before = env.cpg.height.copy()
            env.cpg.step()
            self.assertLessEqual(np.abs(env.cpg.height - before).max(), (0.32 - 0.22) * env.cpg.dt / 0.05 + 1e-9)  # filtered
            for _ in range(1000):
                env.cpg.step()
            np.testing.assert_allclose(env.cpg.height, 0.32, atol=1e-6)
            np.testing.assert_allclose(env.cpg.clearance, 0.02, atol=1e-6)
            with self.assertRaises(ValueError):
                env.cpg.set_actions(np.zeros((2, 8)))
        finally:
            env.close()


class ClearanceRangeArgumentTests(unittest.TestCase):
    def test_clearance_range_sets_sampled_range_and_midpoint(self):
        from copy import deepcopy

        import legged_gym.envs  # noqa: F401
        from legged_gym.utils.helpers import get_args, update_cfg_from_args
        from legged_gym.utils.task_registry import task_registry
        cfg, train_cfg = (deepcopy(c) for c in task_registry.get_cfgs("mini_cheetah_allgaits"))
        args = get_args(["--task", "mini_cheetah_allgaits", "--clearance_range", "0.05", "0.09"])
        update_cfg_from_args(cfg, train_cfg, args)
        self.assertTrue(cfg.cpg.randomize_geometry)  # AllGaits samples clearance, so a fixed value would be ignored
        self.assertEqual(cfg.cpg.clearance_range, [0.05, 0.09])
        self.assertAlmostEqual(cfg.cpg.clearance, 0.07)
        with self.assertRaises(ValueError):
            update_cfg_from_args(cfg, train_cfg, get_args(["--clearance_range", "0.09", "0.05"]))


if __name__ == "__main__":
    unittest.main()
