"""CPU MuJoCo locomotion environment following the legged_gym structure.

MDP definitions adapted from Unitree RL Mjlab (Apache-2.0); terrain curriculum from legged-gym-mujoco.
"""

import math

import numpy as np
import torch
from rsl_rl.env import VecEnv

from legged_gym.sim.mujoco_batch import MujocoBatch, joint_parameters


def rotate_inverse(q, v):
    xyz = q[:, 1:]
    return v - 2 * q[:, :1] * np.cross(xyz, v) + 2 * np.cross(xyz, np.cross(xyz, v))


def yaw_of(q):
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class LeggedRobot(VecEnv):
    def __init__(self, cfg, headless=True):
        if cfg.env.num_envs < 1 or cfg.sim.dt <= 0 or cfg.control.decimation < 1 or cfg.env.episode_length_s <= 0:
            raise ValueError("Environment count, timestep, decimation and episode length must be positive")
        self.cfg, self.headless = cfg, headless
        self.device = torch.device("cpu")
        self.num_envs, self.num_actions = cfg.env.num_envs, cfg.env.num_actions
        self.dt = cfg.sim.dt * cfg.control.decimation
        self.max_episode_length = math.ceil(cfg.env.episode_length_s / self.dt)
        self.rng = np.random.default_rng(cfg.seed)
        self.sim = MujocoBatch(cfg, self.rng)
        self.terrain = self.sim.terrain
        self.dof_names = list(cfg.asset.joint_names)
        self.num_dof = len(self.dof_names)
        if not self.num_dof or len(set(self.dof_names)) != self.num_dof:
            raise ValueError("Provide unique joint names")
        self.default_dof_pos = joint_parameters(self.dof_names, cfg.init_state.default_joint_angles, 0.0)
        self.p_gains = joint_parameters(self.dof_names, cfg.control.stiffness)
        self.d_gains = joint_parameters(self.dof_names, cfg.control.damping)
        self.torque_limits = joint_parameters(self.dof_names, cfg.control.effort_limits)
        limits = self.sim.model.jnt_range[self.sim.joint_ids]
        centers = limits.mean(axis=1)
        half_ranges = (limits[:, 1] - limits[:, 0]) * cfg.rewards.soft_dof_pos_limit / 2
        self.dof_pos_limits = np.stack((centers - half_ranges, centers + half_ranges), axis=1)
        n = self.num_envs
        self.env_origins = np.zeros((n, 3))
        self.terrain_levels = np.zeros(n, dtype=int)
        self.terrain_types = np.zeros(n, dtype=int)
        if self.terrain.rough:
            self.terrain_levels[:] = self.rng.integers(0, cfg.terrain.max_init_terrain_level + 1, n)
            self.terrain_types[:] = np.arange(n) % len(cfg.terrain.types)
        self._episode_start_xy = np.zeros((n, 2))
        self._commanded_distance = np.zeros(n)
        self._terrain_boundary = np.zeros(n, dtype=bool)
        self.map_offset = np.zeros(n)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.common_step_counter = 0
        self.actions = np.zeros((n, self.num_actions))
        self.last_actions = np.zeros_like(self.actions)
        self.commands = np.zeros((n, 3))
        self.command_ranges = np.array(cfg.commands.ranges, dtype=float, copy=True)
        self._next_push = self.rng.uniform(*cfg.domain_rand.push_interval_s, n)
        self._next_command = np.zeros(n)
        feet = (n, len(cfg.asset.foot_sites))
        self.feet_air_time = np.zeros(feet)
        self.feet_contact_time = np.zeros(feet)
        self._feet_contact = np.zeros(feet, dtype=bool)
        self._collision_history = np.zeros(
            (max(cfg.rewards.contact_history_length, cfg.control.decimation), n, self.sim.history_contact_count, 3)
        )
        self._contact_cursor = 0
        self.reward_scales = {name: value for name, value in cfg.rewards.scales.items() if value != 0}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {name: np.zeros(n) for name in self.reward_scales}
        self._diagnostic_steps = np.zeros(n, dtype=int)
        self._tracking_squared = np.zeros((n, 3))
        self.rew_buf = np.zeros(n)
        self.obs_buf = None
        self._viewer = self._viewer_model = self._viewer_data = None
        self._closed = False
        self._setup()
        self.reset()

    def compute_reward(self):
        self.rew_buf.fill(0)
        for name, function in self.reward_functions.items():
            value = function() * self.reward_scales[name] * self.dt
            self.rew_buf += value
            self.episode_sums[name] += value
        if not np.isfinite(self.rew_buf).all():
            raise FloatingPointError("Nonfinite reward")

    def get_observations(self):
        return self.obs_buf

    def get_tracking_velocity(self):
        """Body-frame X/Y velocity and yaw rate, as used by tracking rewards."""
        return np.column_stack((self.base_lin_vel[:, :2], self.base_ang_vel[:, 2]))

    def get_monitor_model(self):
        return self.sim.model

    def get_monitor_frame(self, index):
        return {
            "env": index,
            "qpos": self.sim.qpos[index].copy(),
            "qvel": self.sim.qvel[index].copy(),
            "velocity": np.array([*self.base_lin_vel[index, :2], self.base_ang_vel[index, 2]]),
            "command": self.commands[index].copy(),
            "contacts": self._feet_contact[index].copy(),
            "max_command_x": float(self.command_ranges[0, 1]),
        }

    def _episode_metrics(self, ids):
        steps = np.maximum(self._diagnostic_steps[ids], 1)
        rmse = np.sqrt(self._tracking_squared[ids] / steps[:, None]).mean(axis=0)
        return {
            **{f"Reward/{k}": float((v[ids] / (steps * self.dt)).mean()) for k, v in self.episode_sums.items()},
            "Episode/length_s": float(steps.mean() * self.dt),
            "Episode/failure_fraction": float(self.terminated_buf[ids].mean()),
            "Diagnostics/tracking_rmse_x": float(rmse[0]),
            "Diagnostics/tracking_rmse_yaw": float(rmse[2]),
            **(
                {
                    "Curriculum/terrain_level": float(self.terrain_levels.mean()),
                    "Episode/terrain_boundary_fraction": float(self._terrain_boundary[ids].mean()),
                }
                if self.terrain.rough
                else {}
            ),
        }

    def training_state_dict(self):
        state = {"command_ranges": self.command_ranges.tolist(), "common_step_counter": self.common_step_counter}
        if self.terrain.rough:
            state["terrain_levels"] = self.terrain_levels.tolist()
            state["terrain_types"] = self.terrain_types.tolist()
        return state

    def load_training_state_dict(self, state):
        """Restore curricula; a different environment count cycles through the saved per-environment levels."""
        ranges = np.asarray(state["command_ranges"], dtype=float)
        if ranges.shape != (3, 2) or not np.isfinite(ranges).all() or np.any(ranges[:, 0] > ranges[:, 1]):
            raise ValueError("Invalid command curriculum state")
        self.command_ranges[:] = ranges
        self.common_step_counter = int(state["common_step_counter"])
        if self.terrain.rough:
            levels, types = np.asarray(state.get("terrain_levels")), np.asarray(state.get("terrain_types"))
            if (
                levels.ndim != 1
                or not levels.size
                or types.shape != levels.shape
                or not np.issubdtype(levels.dtype, np.integer)
                or not np.issubdtype(types.dtype, np.integer)
                or np.any((levels < 0) | (levels >= self.cfg.terrain.num_rows))
                or np.any((types < 0) | (types >= len(self.cfg.terrain.types)))
            ):
                raise ValueError("Invalid terrain curriculum state")
            indices = np.arange(self.num_envs) % len(levels)
            self.terrain_levels[:] = levels[indices]
            self.terrain_types[:] = types[indices]
        self.reset_idx(np.arange(self.num_envs), update_curriculum=False)
        self.sim.forward()
        self._refresh_state()
        self._update_commands()
        self.compute_observations()

    def render(self):
        import mujoco.viewer

        if self._viewer is None:
            self._viewer_model = self.sim.batch.get_model(0)
            self._viewer_data = self.sim.batch.get_data(0)
            mujoco.mj_forward(self._viewer_model, self._viewer_data)
            self._viewer = mujoco.viewer.launch_passive(self._viewer_model, self._viewer_data)
            self._viewer.cam.distance = 3.0
            self._viewer.cam.elevation = -20
        if self._viewer.is_running():
            with self._viewer.lock():
                self.sim.batch.get_data(0, self._viewer_data)
                mujoco.mj_forward(self._viewer_model, self._viewer_data)
                self._viewer.cam.lookat[:] = self.base_pos[0]
            self._viewer.sync()

    def close(self):
        if not self._closed:
            if self._viewer is not None:
                self._viewer.close()
            self.sim.close()
            self._closed = True

    def step(self, actions):
        if self._closed:
            raise RuntimeError("Environment is closed")
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().to(device="cpu", dtype=torch.float32).numpy()
        actions = np.asarray(actions)
        if actions.shape != self.actions.shape or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite actions of shape {self.actions.shape}")
        self.last_actions[:] = self.actions
        self.actions[:] = np.clip(actions, -1, 1)
        self._before_physics()
        for _ in range(self.cfg.control.decimation):
            self.sim.step(self._compute_targets())
            self._update_contacts()
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self._commanded_distance += np.linalg.norm(self.commands[:, :2], axis=1) * self.dt
        self.sim.forward()
        self._refresh_state()
        self.check_termination()
        self.compute_reward()
        self._diagnostic_steps += 1
        self._tracking_squared += np.square(self.get_tracking_velocity() - self.commands)
        rewards = torch.from_numpy(self.rew_buf.astype(np.float32))
        dones = torch.from_numpy(self.reset_buf)
        time_outs = self.time_out_buf & ~self.terminated_buf
        extras = {"time_outs": torch.from_numpy(time_outs)}
        if getattr(self, "capture_terminal_observations", False) and time_outs.any():
            # Truncated episodes bootstrap from the final state, never the auto-reset state.
            self.compute_observations()
            extras["time_outs_obs"] = self.obs_buf.clone()
        ids = np.flatnonzero(self.reset_buf)
        if ids.size:
            extras["log"] = self._episode_metrics(ids)
            self.reset_idx(ids)
        self.sim.forward()
        self._refresh_state()
        self._next_command -= self.dt
        self._resample_commands(np.flatnonzero(self._next_command <= 0))
        self._update_commands()
        if self._push_robots():
            self.sim.forward()
            self._refresh_state()
        self.compute_observations()
        if not self.headless:
            self.render()
        return self.obs_buf, rewards, dones, extras

    def _setup(self):
        pass

    def _before_physics(self):
        pass

    def _compute_targets(self):
        raise NotImplementedError

    def _refresh_state(self):
        self.base_pos = self.sim.xpos[:, self.sim.root_id].copy()
        self.base_quat = self.sim.xquat[:, self.sim.root_id].copy()
        self.base_lin_vel_w = self.sim.sensor("root_link_velocity").copy()
        self.base_lin_vel = rotate_inverse(self.base_quat, self.base_lin_vel_w)
        self.base_ang_vel_w = self.sim.sensor("root_link_angular_velocity").copy()
        self.base_ang_vel = rotate_inverse(self.base_quat, self.base_ang_vel_w)
        self.projected_gravity = rotate_inverse(self.base_quat, np.broadcast_to([0, 0, -1], (self.num_envs, 3)))
        self.dof_pos = self.sim.qpos[:, self.sim.qpos_ids]
        self.dof_vel = self.sim.qvel[:, self.sim.qvel_ids]
        self.feet_pos = self.sim.site_xpos[:, self.sim.site_ids].copy()
        self.base_height = self.base_pos[:, 2] - self.terrain.height(self.base_pos[:, :2])

    def _update_contacts(self):
        contacts = self.sim.foot_contacts[:, :, 0] > 0
        self.feet_air_time[:] = np.where(contacts, 0, self.feet_air_time + self.cfg.sim.dt)
        self.feet_contact_time[:] = np.where(contacts, self.feet_contact_time + self.cfg.sim.dt, 0)
        self._feet_contact[:] = contacts
        self._collision_history[self._contact_cursor] = self.sim.history_contacts[:, :, 1:]
        self._contact_cursor = (self._contact_cursor + 1) % len(self._collision_history)

    def reset_idx(self, ids, *, update_curriculum=True):
        ids = np.asarray(ids, dtype=int)
        if not ids.size:
            return
        if self.terrain.rough:
            if update_curriculum:
                self._update_terrain_curriculum(ids)
            self.env_origins[ids] = self.terrain.origins[self.terrain_levels[ids], self.terrain_types[ids]]
        self.sim.reset(ids)
        self.sim.qpos[ids, :3] = self.cfg.init_state.pos + self.env_origins[ids]
        self.sim.qpos[ids, :2] += self.rng.uniform(-0.5, 0.5, (len(ids), 2))
        self._episode_start_xy[ids] = self.sim.qpos[ids, :2]
        self._commanded_distance[ids] = 0
        yaw = self.rng.uniform(-np.pi, np.pi, len(ids))
        zeros = np.zeros(len(ids))
        self.sim.qpos[ids, 3:7] = np.stack((np.cos(yaw / 2), zeros, zeros, np.sin(yaw / 2)), axis=1)
        self.sim.qpos[np.ix_(ids, self.sim.qpos_ids)] = self.default_dof_pos
        self.sim.qvel[ids] = 0
        self.map_offset[ids] = self.rng.uniform(-1, 1, len(ids)) * self.cfg.terrain.map_offset
        for values in (self.actions, self.last_actions, self.feet_air_time, self.feet_contact_time, self._feet_contact):
            values[ids] = 0
        self._collision_history[:, ids] = 0
        self._resample_commands(ids)
        self._diagnostic_steps[ids] = 0
        self._tracking_squared[ids] = 0
        for values in self.episode_sums.values():
            values[ids] = 0
        self.episode_length_buf[ids] = 0

    def _update_terrain_curriculum(self, ids):
        # Distance curriculum inspired by mjlab terrain_levels_vel: failed or standing episodes cannot promote,
        # and early falls still owe the remaining commanded distance of the full episode.
        if not self.cfg.terrain.curriculum or self.common_step_counter == 0:
            return
        elapsed = self.episode_length_buf.numpy()[ids] * self.dt
        distance = np.linalg.norm(self.base_pos[ids, :2] - self._episode_start_xy[ids], axis=1)
        required = self._commanded_distance[ids] + np.linalg.norm(self.commands[ids, :2], axis=1) * np.maximum(
            self.cfg.env.episode_length_s - elapsed, 0
        )
        promote = distance > np.minimum(0.8 * required, self.cfg.terrain.terrain_length / 2 - 0.6)
        promote &= (required >= 1.0) & ~self.terminated_buf[ids] & (elapsed > 0)
        demote = ((distance < 0.5 * required) | self.terminated_buf[ids]) & ~promote & (elapsed > 0)
        self.terrain_levels[ids] = np.clip(
            self.terrain_levels[ids] + promote.astype(int) - demote.astype(int), 0, self.cfg.terrain.num_rows - 1
        )

    def _resample_commands(self, ids):
        if not len(ids):
            return
        self._next_command[ids] = self.rng.uniform(*self.cfg.commands.resampling_time_range, len(ids))
        self.commands[ids] = self.rng.uniform(self.command_ranges[:, 0], self.command_ranges[:, 1], (len(ids), 3))

    def _update_commands(self):
        pass

    def _push_robots(self):
        if not self.cfg.domain_rand.push_robots:
            return False
        self._next_push -= self.dt
        ids = np.flatnonzero(self._next_push < 1e-6)
        if not ids.size:
            return False
        limits = np.asarray(self.cfg.domain_rand.push_velocity_ranges)
        delta = self.rng.uniform(limits[:, 0], limits[:, 1], (len(ids), 6))
        self.sim.qvel[ids, :3] = self.base_lin_vel_w[ids] + delta[:, :3]
        self.sim.qvel[ids, 3:6] = rotate_inverse(self.base_quat[ids], self.base_ang_vel_w[ids] + delta[:, 3:])
        self._next_push[ids] = self.rng.uniform(*self.cfg.domain_rand.push_interval_s, len(ids))
        return True

    def reset(self):
        self.reset_idx(np.arange(self.num_envs))
        self.sim.forward()
        self._refresh_state()
        self._update_commands()
        self.compute_observations()
        return self.obs_buf

    def check_termination(self):
        self._tilt_failure = np.arccos(np.clip(-self.projected_gravity[:, 2], -1, 1)) > self.cfg.termination.max_tilt
        force = np.linalg.norm(self._collision_history, axis=-1).max(axis=(0, 2))
        self._contact_failure = force > self.cfg.termination.illegal_contact_threshold
        self.terminated_buf = self._tilt_failure | self._contact_failure
        self.time_out_buf = self.episode_length_buf.numpy() >= self.max_episode_length
        if self.terrain.rough:
            # Patch exits truncate the episode; they are not physical failures.
            self._terrain_boundary = np.any(
                np.abs(self.base_pos[:, :2] - self.env_origins[:, :2]) > self.cfg.terrain.terrain_length / 2 - 0.4,
                axis=1,
            )
            self.time_out_buf |= self._terrain_boundary
        self.reset_buf = self.terminated_buf | self.time_out_buf

    def compute_observations(self):
        raise NotImplementedError

    def _reward_is_terminated(self):
        return self.terminated_buf.astype(float)

    def _reward_dof_pos_limits(self):
        return (
            np.maximum(self.dof_pos_limits[:, 0] - self.dof_pos, 0)
            + np.maximum(self.dof_pos - self.dof_pos_limits[:, 1], 0)
        ).sum(axis=1)
