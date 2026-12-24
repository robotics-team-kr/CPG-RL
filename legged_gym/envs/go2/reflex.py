"""Frozen perceptive base at its own rate, plus 100 Hz proprioceptive reflexes.

Phase reflex (rhythm generation): per-leg phase-rate offsets from contact, load, phase and hip angle.
Spatial reflex (pattern formation): per-leg foot-target offsets from proprioception and phase.
Neither reflex sees the elevation map; only the base does.
"""

import json
from pathlib import Path

import numpy as np
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from legged_gym.utils.helpers import class_to_dict, update_class_from_dict

from .go2 import Go2

KEPT = ("asset", "cpg", "init_state", "terrain", "commands", "fault")  # sections the base defines


class Go2Reflex(Go2):
    def __init__(self, cfg, headless=True):
        path = Path(cfg.reflex.base_checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"reflex.base_checkpoint must name a go2_base checkpoint: {path}")
        snapshot = json.loads((path.parent / "run_config.json").read_text())
        if snapshot["task"] != "go2_base":
            raise ValueError("The reflexes require a go2_base checkpoint")
        own_terrain = {key: getattr(cfg.terrain, key) for key in ("map_noise", "map_offset", "types", "curriculum")}
        update_class_from_dict(cfg, {key: snapshot["env"][key] for key in KEPT})
        update_class_from_dict(cfg.terrain, own_terrain)
        control_dt = cfg.sim.dt * cfg.control.decimation
        base_dt = snapshot["env"]["sim"]["dt"] * snapshot["env"]["control"]["decimation"]
        self.base_every = round(base_dt / control_dt)
        if snapshot["env"]["sim"]["dt"] != cfg.sim.dt or not np.isclose(self.base_every * control_dt, base_dt):
            raise ValueError("The base period must be a whole number of reflex steps at the same physics timestep")
        self.base_actions = np.zeros((cfg.env.num_envs, snapshot["env"]["env"]["num_actions"]))
        super().__init__(cfg, headless)
        data = torch.load(path, map_location="cpu", weights_only=False)
        contract = data["infos"]["legged_gym"]["contract"]
        if contract["observations"]["policy"] != self.base_obs.shape[1] or contract["cpg"] != class_to_dict(cfg.cpg):
            raise ValueError("Base checkpoint observation or CPG contract does not match")
        train = snapshot["train"]["policy"]
        self.base_policy = MLPModel(
            TensorDict({"policy": torch.from_numpy(self.base_obs.astype(np.float32))}, batch_size=[self.num_envs]),
            {"actor": ["policy"]},
            "actor",
            self.base_actions.shape[1],
            train["actor_hidden_dims"],
            train["activation"],
            train["obs_normalization"],
        )
        self.base_policy.load_state_dict(
            {k: v for k, v in data["actor_state_dict"].items() if not k.startswith("distribution")}, strict=True
        )
        self.base_policy.eval().requires_grad_(False)
        if cfg.terrain.curriculum:
            # Training continues the base's terrain and command curricula.
            self.load_training_state_dict(data["infos"]["legged_gym"]["training_state"])

    def _before_physics(self):
        due = self.episode_length_buf.numpy() % self.base_every == 0
        with torch.inference_mode():
            decided = self.base_policy(TensorDict({"policy": torch.from_numpy(self.base_obs.astype(np.float32))}))
        self.base_actions[due] = np.clip(decided.numpy()[due], -1, 1)
        self.cpg.set_actions(self.base_actions)
        settings = self.cfg.reflex
        self.phase_rate = self.actions[:, :4] * settings.phase_limit * settings.phase_enabled
        self.foot_offset[:] = self.actions[:, 4:].reshape(-1, 4, 3) * settings.foot_scale * settings.spatial_enabled
        self._apply_fault()

    def reset_idx(self, ids, *, update_curriculum=True):
        super().reset_idx(ids, update_curriculum=update_curriculum)
        self.base_actions[ids] = 0
        self.foot_offset[ids] = 0

    def compute_observations(self):
        self.base_obs = self.base_observation(self.base_actions)
        load = np.log1p(np.linalg.norm(self.sim.foot_contacts[:, :, 1:], axis=-1))
        phase = np.concatenate((np.sin(self.cpg.theta), np.cos(self.cpg.theta)), axis=1)
        thigh = (self.dof_pos - self.default_dof_pos)[:, 1::3]
        proprio = np.concatenate(
            (self.base_ang_vel, self.projected_gravity, self.dof_pos - self.default_dof_pos, self.dof_vel * 0.05),
            axis=1,
        )
        contact = self._feet_contact.astype(float)
        groups = {
            "phase": np.concatenate((contact, load, phase, thigh), axis=1),
            "spatial": np.concatenate((proprio, contact, phase, self.actions), axis=1),
        }
        clean = self.base_observation(self.base_actions, noisy=False)
        groups["critic"] = np.concatenate(
            (clean, self.elevation(believed=False), *groups.values(), self.base_actions), axis=1
        )
        self._publish(groups)

    def _reward_reflex_magnitude(self):
        return np.square(self.actions).mean(axis=1)
