# SPDX-License-Identifier: MIT
# Inspired by CPG-RL, Copyright (c) 2024 EPFL BioRob; see licenses/CPG_RL_LICENSE.
"""AllGaits oscillators (https://arxiv.org/abs/2411.04787) driving Cartesian foot targets for Go2.

Order everywhere: FR, FL, HR, HL. Actions are [mu(4), omega(4), height, clearance], all in [-1, 1].
Frequencies in configuration are Hz; internal phase rates are rad/s. Touchdown is at theta = pi.
"""

import numpy as np

# Touchdown times as cycle fractions, ordered FR, FL, HR, HL (AllGaits Fig. 3).
GAIT_CONTACT_TIMES = {
    "walk": [0.0, 0.5, 0.75, 0.25],
    "trot": [0.0, 0.5, 0.5, 0.0],
    "pace": [0.0, 0.5, 0.0, 0.5],
    "bound": [0.0, 0.0, 0.5, 0.5],
}
SIDE = np.array([-1, 1, -1, 1])


def inverse_kinematics(feet, lengths):
    """Torso-aligned XYZ of each foot site relative to its abduction origin -> (abad, thigh, calf).

    Input shape (num_envs, 4, 3); the axes do not rotate with the abduction body. Go2 joint axes are +X
    (abduction) and +Y (thigh, calf), so for roll a, thigh h, calf k and side s:
        D = l2*cos(h) + l3*cos(h+k)
        x = -(l2*sin(h) + l3*sin(h+k))
        y = s*l1*cos(a) + D*sin(a)
        z = s*l1*sin(a) - D*cos(a)
    The downward branch D >= 0 with a negative calf angle places the knee behind the foot. Unreachable
    targets are projected radially; the environment clips joint limits separately.
    """
    l1, l2, l3 = lengths
    feet = np.asarray(feet, dtype=float)
    x, y, z = np.moveaxis(feet, -1, 0)
    x = -x
    planar_z = np.sqrt(np.maximum(y * y + z * z - l1 * l1, 1e-10))
    roll = np.arctan2(y, -z) - np.arctan2(SIDE * l1, planar_z)
    distance = np.sqrt(x * x + planar_z * planar_z)
    scale = np.clip(distance, abs(l2 - l3) + 1e-6, l2 + l3 - 1e-6) / distance
    x, planar_z = x * scale, planar_z * scale
    knee = -np.arccos(np.clip((x * x + planar_z * planar_z - l2 * l2 - l3 * l3) / (2 * l2 * l3), -1, 1))
    hip = np.arctan2(x, planar_z) - np.arctan2(l3 * np.sin(knee), l2 + l3 * np.cos(knee))
    return np.stack((roll, hip, knee), axis=-1).reshape(feet.shape[0], 12)


class AllGaitsCPG:
    def __init__(self, num_envs, cfg, dt):
        if cfg.gait not in GAIT_CONTACT_TIMES:
            raise ValueError(f"Unknown gait {cfg.gait!r}; choose {', '.join(GAIT_CONTACT_TIMES)}")
        if not np.isfinite(cfg.coupling_strength) or cfg.coupling_strength < 0:
            raise ValueError("Coupling strength must be finite and nonnegative")
        self.cfg, self.dt = cfg, dt
        shape = (num_envs, 4)
        self.r, self.r_dot, self.mu = np.ones(shape), np.zeros(shape), np.ones(shape)
        self.theta, self.theta_dot, self.omega = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        self.height = np.full((num_envs, 1), cfg.height)
        self.clearance = np.full((num_envs, 1), cfg.clearance)
        self.height_target, self.clearance_target = self.height.copy(), self.clearance.copy()
        # A later touchdown requires a lagging phase; the common pi shift puts touchdown at theta = pi.
        self.offsets = -2 * np.pi * np.asarray(GAIT_CONTACT_TIMES[cfg.gait])
        self.phase_bias = self.offsets[None, :] - self.offsets[:, None]
        self.coupling_weights = cfg.coupling_strength * (np.ones((4, 4)) - np.eye(4))

    def reset(self, ids):
        self.r[ids] = self.mu[ids] = 1.0
        self.theta[ids] = self.offsets % (2 * np.pi)
        for value in (self.r_dot, self.omega, self.theta_dot):
            value[ids] = 0
        self.height[ids] = self.height_target[ids] = self.cfg.height
        self.clearance[ids] = self.clearance_target[ids] = self.cfg.clearance

    def set_actions(self, actions):
        a = np.clip(actions, -1, 1)
        for dest, block, bounds in (
            (self.mu, a[:, :4], self.cfg.amplitude_range),
            (self.omega, a[:, 4:8], self.cfg.frequency_range),
            (self.height_target, a[:, 8:9], self.cfg.height_range),
            (self.clearance_target, a[:, 9:10], self.cfg.clearance_range),
        ):
            dest[:] = bounds[0] + (block + 1) * 0.5 * (bounds[1] - bounds[0])
        self.omega *= 2 * np.pi

    def step(self, phase_rate=None):
        # Filtered geometry: the IK target never jumps when the policy changes height or clearance.
        alpha = min(1.0, self.dt / self.cfg.geometry_tau)
        self.height += alpha * (self.height_target - self.height)
        self.clearance += alpha * (self.clearance_target - self.clearance)
        # r'' + a r' + a^2/4 (r - mu) = 0, exact over one physics tick.
        k = self.cfg.convergence / 2
        error = self.r - self.mu
        b = self.r_dot + k * error
        decay = np.exp(-k * self.dt)
        self.r[:] = self.mu + (error + b * self.dt) * decay
        self.r_dot[:] = (self.r_dot - k * b * self.dt) * decay
        delta = self.theta[:, None, :] - self.theta[:, :, None] - self.phase_bias
        self.theta_dot[:] = self.omega + (self.coupling_weights * self.r[:, None, :] * np.sin(delta)).sum(axis=2)
        if phase_rate is not None:
            self.theta_dot += phase_rate
        self.theta[:] = (self.theta + self.theta_dot * self.dt) % (2 * np.pi)
        return self.feet()

    def feet(self):
        x = -self.cfg.step_length * (self.r - 1) * np.cos(self.theta)
        y = np.broadcast_to(SIDE * self.cfg.link_lengths[0], x.shape)
        sine = np.sin(self.theta)
        z = -self.height + np.where(sine > 0, self.clearance, self.cfg.penetration) * sine
        return np.stack((x, y, z), axis=-1)

    def observations(self):
        def normalized(value, bounds):
            return 2 * (value - bounds[0]) / (bounds[1] - bounds[0]) - 1

        return np.concatenate(
            (
                self.r - 1,
                self.r_dot / self.cfg.convergence,
                np.sin(self.theta),
                np.cos(self.theta),
                self.theta_dot / (2 * np.pi * self.cfg.frequency_range[1]),
                normalized(self.height, self.cfg.height_range),
                normalized(self.clearance, self.cfg.clearance_range),
            ),
            axis=1,
        )
