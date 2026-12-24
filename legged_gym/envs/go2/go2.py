"""Base task: policy -> AllGaits CPG -> foot targets -> IK -> PD, with an elevation map ahead of each hip."""

import numpy as np
import torch
from tensordict import TensorDict

from legged_gym.envs.base.cpg import AllGaitsCPG, inverse_kinematics
from legged_gym.envs.base.legged_robot import LeggedRobot, yaw_of


class Go2(LeggedRobot):
    def __init__(self, cfg, headless=True):
        self.cpg = AllGaitsCPG(cfg.env.num_envs, cfg.cpg, cfg.sim.dt)
        feet = self.cpg.feet()[:1].copy()
        feet[:, :, 2] = -cfg.cpg.height
        nominal = inverse_kinematics(feet, cfg.cpg.link_lengths)[0]
        cfg.init_state.default_joint_angles = dict(zip(cfg.asset.joint_names, nominal.tolist()))
        self.phase_rate = None
        self.foot_offset = np.zeros((cfg.env.num_envs, 4, 3))
        super().__init__(cfg, headless)

    def _setup(self):
        model = self.sim.model
        thighs = model.body_parentid[model.site_bodyid[self.sim.site_ids]]
        hip_xy = (model.body_pos[thighs] + model.body_pos[model.body_parentid[thighs]])[:, :2]
        offsets = np.asarray(self.cfg.terrain.scan_offsets, dtype=float)
        self.scan_points = (hip_xy[:, None, :] + np.stack((offsets, 0 * offsets), axis=-1)).reshape(-1, 2)
        self.terminal_columns = [
            i
            for i, name in enumerate(self.sim.nonfoot_geoms)
            if any(part in name for part in self.cfg.asset.contact_bodies)
        ]
        self.nominal_force_range = model.actuator_forcerange.copy()
        self.force_range = self.sim.batch.expand("actuator_forcerange") if self.cfg.fault.joints else None
        self.fault_active = np.zeros(self.num_envs, dtype=bool)

    def _before_physics(self):
        self.cpg.set_actions(self.actions)
        self._apply_fault()

    def _apply_fault(self):
        if self.force_range is None:
            return
        due = ~self.fault_active & (self.episode_length_buf.numpy() * self.dt >= self.cfg.fault.onset_s)
        if due.any():
            joints = self.cfg.fault.joints
            self.force_range[np.ix_(due, joints)] = self.nominal_force_range[joints] * self.cfg.fault.strength
            self.fault_active |= due

    def _compute_targets(self):
        feet = self.cpg.step(self.phase_rate) + self.foot_offset
        targets = inverse_kinematics(feet, self.cfg.cpg.link_lengths) - self.sim.encoder_bias
        limits = self.sim.model.jnt_range[self.sim.joint_ids]
        return np.clip(targets, limits[:, 0], limits[:, 1])

    def reset_idx(self, ids, *, update_curriculum=True):
        super().reset_idx(ids, update_curriculum=update_curriculum)
        ids = np.asarray(ids, dtype=int)
        if not ids.size:
            return
        self.cpg.reset(ids)
        feet = self.cpg.feet()[ids].copy()
        feet[:, :, 2] = -self.cpg.height[ids]
        self.sim.qpos[np.ix_(ids, self.sim.qpos_ids)] = inverse_kinematics(feet, self.cfg.cpg.link_lengths)
        ground = self.terrain.height(self.sim.qpos[ids, :2])
        self.sim.qpos[ids, 2] = ground + self.cpg.height[ids, 0] + 0.03
        if self.force_range is not None:
            self.force_range[ids] = self.nominal_force_range
            self.fault_active[ids] = False

    def check_termination(self):
        super().check_termination()
        force = np.linalg.norm(self._collision_history[:, :, self.terminal_columns], axis=-1)
        self._contact_failure = force.max(axis=(0, 2)) > self.cfg.termination.illegal_contact_threshold
        self.terminated_buf = self._tilt_failure | self._contact_failure
        self.reset_buf = self.terminated_buf | self.time_out_buf

    def elevation(self, believed=True):
        """Ground below base minus nominal height, sampled ahead of each hip (positive = lower ground)."""
        if not self.scan_points.size:
            return np.zeros((self.num_envs, 0))
        yaw = yaw_of(self.base_quat)
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        px, py = self.scan_points.T
        points = np.stack((c * px - s * py, s * px + c * py), axis=-1) + self.base_pos[:, None, :2]
        ground = self.terrain.map_height(points) if believed else self.terrain.height(points)
        values = self.base_pos[:, 2, None] - self.cfg.cpg.height - ground
        if believed:
            values = values + self.map_offset[:, None]
            values = values + self.rng.uniform(-1, 1, values.shape) * self.cfg.terrain.map_noise
        return np.clip(values, -self.cfg.terrain.height_clip, self.cfg.terrain.height_clip)

    def base_observation(self, actions, noisy=True):
        body = np.concatenate((self.base_lin_vel, self.base_ang_vel, self.projected_gravity), axis=1)
        joints = np.concatenate((self.dof_pos - self.default_dof_pos, self.dof_vel * 0.05), axis=1)
        if noisy and self.cfg.noise.add_noise:
            noise = self.cfg.noise
            body[:, 3:6] += self.rng.uniform(-1, 1, (self.num_envs, 3)) * noise.ang_vel
            body[:, 6:9] += self.rng.uniform(-1, 1, (self.num_envs, 3)) * noise.gravity
            joints[:, :12] += self.rng.uniform(-1, 1, (self.num_envs, 12)) * noise.joint_pos
            joints[:, 12:] += self.rng.uniform(-1, 1, (self.num_envs, 12)) * noise.joint_vel * 0.05
        return np.concatenate(
            (self.commands, body, self._feet_contact, joints, actions, self.cpg.observations(), self.elevation(noisy)),
            axis=1,
        )

    def compute_observations(self):
        clean = self.base_observation(self.actions, noisy=False)
        critic = np.concatenate((clean, self.elevation(believed=False)), axis=1)
        self._publish({"policy": self.base_observation(self.actions), "critic": critic})

    def _publish(self, groups):
        values = {key: torch.from_numpy(np.asarray(value, dtype=np.float32)) for key, value in groups.items()}
        if not all(torch.isfinite(value).all() for value in values.values()):
            raise FloatingPointError("Nonfinite observation")
        self.obs_buf = TensorDict(values, batch_size=[self.num_envs])

    def _reward_tracking_x(self):
        return np.exp(-np.square(self.commands[:, 0] - self.base_lin_vel[:, 0]) / 0.25)

    def _reward_tracking_yaw(self):
        return np.exp(-np.square(self.commands[:, 2] - self.base_ang_vel[:, 2]) / 0.25)

    def _reward_lateral_vertical_velocity(self):
        return np.square(self.base_lin_vel[:, 1:]).sum(axis=1)

    def _reward_roll_pitch_ang_vel(self):
        return np.square(self.base_ang_vel[:, :2]).sum(axis=1)

    def _reward_power(self):
        return np.abs((self.sim.actuator_force * self.dof_vel).sum(axis=1))
