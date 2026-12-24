# SPDX-License-Identifier: BSD-3-Clause
"""PPO construction and strict checkpoint contracts, adapted from legged-gym-mujoco."""

from copy import deepcopy

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

from .helpers import class_to_dict


def policy_contract(env):
    """Fields that must match when a saved policy is applied to this task."""
    return {
        "version": 4,
        "robot": env.cfg.asset.file,
        "asset_sha256": env.sim.asset_digest,
        "joint_names": env.dof_names,
        "observations": {key: value.shape[-1] for key, value in env.get_observations().items()},
        "actions": env.num_actions,
        "sim_dt": env.cfg.sim.dt,
        "decimation": env.cfg.control.decimation,
        "control": class_to_dict(env.cfg.control),
        "cpg": class_to_dict(env.cfg.cpg),
        "scan_offsets": list(env.cfg.terrain.scan_offsets),
    }


class TerminalPPO(PPO):
    """Bootstrap truncations from the actual terminal state, before automatic reset."""

    def process_env_step(self, obs, rewards, dones, extras):
        timeouts = extras.get("time_outs")
        if timeouts is not None and timeouts.any():
            terminal = extras["time_outs_obs"].to(self.device)
            with torch.no_grad():
                value = self.critic(terminal).squeeze(-1)
            rewards = rewards + self.gamma * value * timeouts.to(self.device)
        super().process_env_step(obs, rewards, dones, {k: v for k, v in extras.items() if k != "time_outs"})


def runner_config(cfg):
    policy = cfg.policy
    groups = getattr(policy, "actor_groups", ["policy"])
    actor = {
        "class_name": "rsl_rl.models:MLPModel",
        "hidden_dims": policy.actor_hidden_dims,
        "activation": policy.activation,
        "obs_normalization": policy.obs_normalization,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules:GaussianDistribution",
            "std_type": "scalar",
            "init_std": policy.init_noise_std,
        },
    }
    if hasattr(policy, "group_outputs"):
        actor.update(class_name="legged_gym.utils.split_model:SplitMLPModel", group_outputs=policy.group_outputs)
    critic = {
        "class_name": "rsl_rl.models:MLPModel",
        "hidden_dims": policy.critic_hidden_dims,
        "activation": policy.activation,
        "obs_normalization": policy.obs_normalization,
    }
    return {
        "seed": cfg.seed,
        "num_steps_per_env": cfg.runner.num_steps_per_env,
        "save_interval": cfg.runner.save_interval,
        "obs_groups": {"actor": groups, "critic": ["critic"]},
        "actor": actor,
        "critic": critic,
        "algorithm": {
            **class_to_dict(cfg.algorithm),
            "rnd_cfg": None,
            "symmetry_cfg": None,
            "class_name": "legged_gym.utils.agent_factory:TerminalPPO",
        },
        "logger": "tensorboard",
        "check_for_nan": True,
    }


def override_learning_rate(algorithm, value):
    algorithm.learning_rate = value
    for group in algorithm.optimizer.param_groups:
        group["lr"] = value


class PPORunner(OnPolicyRunner):
    def save(self, path, infos=None):
        metadata = dict(infos or {})
        metadata["legged_gym"] = {
            "contract": policy_contract(self.env),
            "training_state": self.env.training_state_dict(),
            "next_iteration": self.current_learning_iteration + 1,
        }
        super().save(path, metadata)

    def load(self, path, load_cfg=None, strict=True, map_location=None, *, restore_env=True):
        checkpoint = torch.load(path, weights_only=False, map_location="cpu")
        state = (checkpoint.get("infos") or {}).get("legged_gym")
        if state is None or state.get("contract") != policy_contract(self.env):
            raise ValueError("Checkpoint robot, CPG, observation or control contract does not match")
        del checkpoint
        infos = super().load(path, load_cfg, strict, map_location or "cpu")
        if restore_env:
            self.current_learning_iteration = state["next_iteration"]
            self.env.load_training_state_dict(state["training_state"])
        return infos


def create_agent(env, cfg, log_dir=None, device="cpu"):
    env.capture_terminal_observations = True
    return PPORunner(env, runner_config(deepcopy(cfg)), log_dir, device=device)
