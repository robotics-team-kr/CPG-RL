"""Dual-rate PPO with per-environment macro draining and exact boundary resumes."""

import random
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
import torch

from legged_gym.utils.coop_io import atomic_save, module_hash
from legged_gym.utils.helpers import class_to_dict

from .cooperative_actor_critic import Agent, SharedActor
from .history_encoder import HORIZON, STRIDE, HistoryEncoder, StateEstimator
from .multi_rate_rollout import DecisionBuffer


@dataclass
class PPOSettings:
    rollout_steps: int = 200
    hidden: tuple = (256, 256)
    gamma: float = float(np.exp(-0.01 / 2))
    lam_slow: float = 0.95
    lam_reflex: float = 0.95
    epochs: int = 4
    minibatches: int = 4
    clip: float = 0.2
    lr_slow: float = 0.00015
    lr_reflex: float = 0.0003
    entropy: float = 0.001
    target_kl: float = 0.01
    max_grad_norm: float = 1.0
    value_normalization: bool = True
    joint_initial_std: float = 0.032  # calibrated against initial gated-foot exploration, not terrain outcomes
    critic_warmup_iterations: int = 0  # first N updates fit critics only; actors stay at their initial policy
    encoder_latent: int = 32
    encoder_lr: float = 0.0003
    head_lr: float = 0.001
    representation_steps: int = 50  # SPR/head gradient steps per iteration on the latest rollout
    representation_batch: int = 512


class CooperativePPO:
    def __init__(self, env, base, audit, params=None, device="cpu", stage="cooperative_spatial"):
        self.env, self.base, self.audit = env, base, audit
        if not env.settings.enabled:
            raise ValueError("enabled=False is a legacy identity test mode; use stage=base for evaluation")
        self.params, self.device, self.stage = params or PPOSettings(), torch.device(device), stage
        p = self.params
        if min(p.rollout_steps, p.epochs, p.minibatches) < 1 or not 0 < p.gamma <= 1:
            raise ValueError("Invalid rollout/PPO settings")
        if p.critic_warmup_iterations < 0:
            raise ValueError("critic_warmup_iterations must be nonnegative")
        if not np.isfinite(p.joint_initial_std) or not np.exp(-5) <= p.joint_initial_std <= np.e:
            raise ValueError("joint_initial_std lies outside the actor's log_std bounds")
        self.encoder = (
            HistoryEncoder(env.history.shape[2], env.efference_dim, p.encoder_latent).to(self.device)
            if env.settings.encoder else None
        )
        self.estimator = StateEstimator.load(env.settings.estimator, self.device) if env.settings.estimator else None
        obs = self.observe()
        critic_dim = obs["critic"].shape[1]
        self.shared = (
            SharedActor(
                obs["slow"].shape[1], obs["reflex"].shape[1],
                env.slow_action_dim, env.reflex_action_dim, p.hidden,
            ).to(self.device)
            if stage == "monolithic" else None
        )
        self.agents = {
            role: Agent(
                (obs["slow"].shape[1] + obs["reflex"].shape[1]) if self.shared is not None else dim,
                critic_dim, actions, p.hidden,
                role == "reflex" and env.settings.residual_mode != "joint",
            ).to(
                self.device
            )
            for role, dim, actions in (
                ("slow", obs["slow"].shape[1], env.slow_action_dim),
                ("reflex", obs["reflex"].shape[1], env.reflex_action_dim),
            )
        }
        self.train_roles = {"slow", "reflex"}
        if env.settings.residual_mode == "joint":
            with torch.no_grad():
                self.agents["reflex"].log_std.fill_(np.log(p.joint_initial_std))
            # Match the mean-head learning scale to its calibrated exploration std.
            # Otherwise a shared Adam learning rate produces disproportionate joint-policy KL jumps.
            self.agents["reflex"].mean_scale = p.joint_initial_std / np.exp(-1)
        if stage in ("reflex_only", "joint_residual", "spatial_reflex", "sequential_slow_first"):
            self.train_roles = {"reflex"}
        elif stage in ("slow_only", "sequential"):
            self.train_roles = {"slow"}
        elif stage in ("base", "independent_merge"):
            self.train_roles = set()
        if self.shared is not None:
            # A single autoregressive joint PPO objective on the R timeline.
            # S log-probability appears only at actual S decision ticks.
            self.train_roles = {"reflex"}
            for agent in self.agents.values():
                agent.actor = torch.nn.Identity()
                agent.log_std.requires_grad_(False)
        self.optimizers = {
            role: torch.optim.Adam(agent.parameters(), lr=getattr(p, "lr_" + role))
            for role, agent in self.agents.items()
        }
        self.shared_optimizer = torch.optim.Adam(self.shared.parameters(), lr=p.lr_reflex) if self.shared else None
        if self.encoder is not None:
            self.encoder_optimizer = torch.optim.Adam(self.encoder.representation_parameters(), lr=p.encoder_lr)
            self.head_optimizer = torch.optim.Adam(self.encoder.head_parameters(), lr=p.head_lr)
        self.iteration, self.total_steps = 0, 0
        # EIPO-style dual state; the reference is the base-only task reward rate (measure_task_reference).
        self.task_reference = None
        self.base_hash = module_hash(base)
        self.last_durations = {}

    @torch.no_grad()
    def observe(self):
        """Environment observations with estimated sensing and history-encoder features.

        Estimator: estimated linear velocity/contact replace the true ones in every copy of the base observation.
        Encoder: z -> slow and critic; 1-step sensory prediction error -> reflex.
        """
        obs = self.env.observations_coop()
        if not self.env.keeps_history:
            return obs
        self.env.sync_history()
        window = torch.as_tensor(self.env.window(), dtype=torch.float32, device=self.device)
        if self.estimator is not None:
            velocity, logits = self.estimator(window)
            contact = torch.sigmoid(logits).cpu()
            self.env.estimated_contact[:] = (contact > 0.5).numpy()
            for key in ("base", "slow", "reflex"):
                obs[key][:, 3:6] = velocity.cpu()
                obs[key][:, 12:16] = (contact > 0.5).float()
            obs["reflex"] = torch.cat((obs["reflex"], contact), 1)
        if self.encoder is not None:
            history = torch.as_tensor(self.env.history[:, -2:], dtype=torch.float32, device=self.device)
            efference = torch.as_tensor(self.env.efference, dtype=torch.float32, device=self.device)
            valid = torch.as_tensor(self.env.history_age >= 1, dtype=torch.float32, device=self.device)
            z, error = (x.cpu() for x in self.encoder.features(window, history[:, 0], history[:, 1], efference, valid))
            obs["slow"] = torch.cat((obs["slow"], z), 1)
            obs["reflex"] = torch.cat((obs["reflex"], error, valid.cpu()[:, None]), 1)
            obs["critic"] = torch.cat((obs["critic"], z), 1)
            obs["window"] = window.cpu()
        return obs

    @torch.no_grad()
    def terminal_critic(self, info):
        critic = info["terminal"]["critic"]
        if self.encoder is None:
            return critic
        window = torch.as_tensor(self.env.terminal_window, dtype=torch.float32, device=self.device)
        return torch.cat((critic, self.encoder.encode(window).cpu()), 1)

    def critic_input(self, data, batch):
        """Critic input with a fresh, differentiable latent so the value loss trains the encoder online."""
        if self.encoder is None:
            return data["critic"][batch]
        z = self.encoder.encode(data["window"][batch])
        return torch.cat((data["critic"][batch][:, : -z.shape[1]], z), 1)

    def actor_obs(self, obs, role):
        return torch.cat((obs["slow"], obs["reflex"]), dim=-1) if self.shared else obs[role]

    def distribution(self, obs, role):
        if self.shared:
            return self.shared.distribution(obs, role)
        return self.agents[role].distribution(obs)

    @torch.no_grad()
    def actions(self, obs, role, ids, deterministic=False, critic=None):
        x = self.actor_obs(obs, role)[ids].to(self.device)
        state = (obs["critic"] if critic is None else critic)[ids].to(self.device)
        dist = self.distribution(x, role)
        action = dist.mean if deterministic else dist.sample()
        logp = dist.log_prob(action).sum(-1)
        value = self.agents[role].value(state)
        return x.cpu().numpy(), state.cpu().numpy(), action.cpu().numpy(), logp.cpu().numpy(), value.cpu().numpy()

    @torch.no_grad()
    def collect(self):
        p, n = self.params, self.env.num_envs
        buffers = {role: DecisionBuffer(n, p.gamma, getattr(p, "lam_" + role)) for role in self.agents}
        pending = {role: [None] * n for role in self.agents}
        obs = self.observe()
        if self.encoder is not None:
            self.encoder.frame_norm.update(torch.as_tensor(self.env.history[:, -1], dtype=torch.float32, device=self.device))
            self.encoder.efference_norm.update(torch.as_tensor(self.env.efference, dtype=torch.float32, device=self.device))
            obs = self.observe()
        representation = {k: [] for k in ("window", "previous", "current", "efference", "valid", "keep", "episode")}
        episode_id = np.zeros(n, dtype=int)
        # Update only before collection; no statistic changes between sampling and PPO ratio evaluation.
        for role in self.train_roles:
            agent = self.agents[role]
            agent.obs_norm.update(self.actor_obs(obs, role).to(self.device))
            agent.critic_norm.update(obs["critic"].to(self.device))
        if self.shared:
            self.shared.norm.update(self.actor_obs(obs, "slow").to(self.device))
        episodes, ticks, actual_steps = [], 0, 0
        task_sum = energy_sum = 0.0
        while True:
            draining = ticks >= p.rollout_steps
            active = (
                np.ones(n, dtype=bool)
                if not draining
                else np.array([any(pending[role][i] is not None for role in pending) for i in range(n)])
            )
            if not active.any():
                break
            pre_decision_critic = obs["critic"].clone()
            sampled_slow = {}
            for role in ("slow", "reflex"):
                countdown = getattr(self.env, role + "_countdown")
                ids = np.flatnonzero(active & (countdown == 0))
                if not len(ids):
                    continue
                # During drain, R may make decisions while a held S action finishes;
                # S never starts a new macro once its existing macro has finished.
                if draining and role == "slow":
                    continue
                x, state, action, logp, value = self.actions(obs, role, ids, critic=pre_decision_critic)
                windows = obs["window"][ids].numpy() if self.encoder is not None else None
                for j, i in enumerate(ids):
                    if pending[role][i] is not None:
                        raise RuntimeError("Attempted to replace a pending decision")
                    pending[role][i] = dict(
                        obs=x[j],
                        critic=state[j],
                        action=action[j],
                        logp=logp[j],
                        value=value[j],
                        reward=0.0,
                        duration=0,
                    )
                    if windows is not None:
                        pending[role][i]["window"] = windows[j]
                    if self.shared and role == "slow":
                        sampled_slow[i] = (x[j], action[j], logp[j])
                    elif self.shared:
                        sx, sa, sl = sampled_slow.get(
                            i,
                            (np.zeros(self.shared.norm.mean.shape[0]), np.zeros(self.env.slow_action_dim), 0.0),
                        )
                        pending[role][i].update(slow_obs=sx, slow_action=sa, slow_due=float(i in sampled_slow))
                        pending[role][i]["logp"] += sl
                getattr(self.env, "set_" + role)(action, ids)
                # Crucial: R sees the current S action, with no future physics observations.
                obs = self.observe()
            base_actions = self.base(obs["base"].to(self.device)).cpu()
            _, reward, done, info = self.env.step_coop(base_actions, active)
            reward, done, timeouts = reward.numpy(), done.numpy(), info["time_outs"].numpy()
            if self.encoder is not None:
                # Pre-reset frames of continuing environments; terminal steps are left out of representation data.
                representation["window"].append(self.env.window())
                representation["previous"].append(self.env.history[:, -2].copy())
                representation["current"].append(self.env.history[:, -1].copy())
                representation["efference"].append(self.env.efference.copy())
                representation["valid"].append(self.env.history_age >= 1)
                representation["keep"].append(active & ~done)
                representation["episode"].append(episode_id.copy())
                episode_id = episode_id + done
            next_obs = self.observe()
            terminal_critic = self.terminal_critic(info)
            for role in pending:
                end = active & ((getattr(self.env, role + "_countdown") == 0) | done)
                # Value inputs are pre-next-S-decision states, including countdown and held past S.
                state = next_obs["critic"].clone()
                state[done] = terminal_critic[done]
                next_values = self.agents[role].value(state.to(self.device)).cpu().numpy()
                for i in np.flatnonzero(active):
                    row = pending[role][i]
                    if row is None:
                        continue
                    row["reward"] += p.gamma ** row["duration"] * float(reward[i])
                    row["duration"] += 1
                    if end[i]:
                        row.update(
                            next_value=float(next_values[i]),
                            terminal=bool(done[i] and not timeouts[i]),
                            boundary=bool(done[i]),
                        )
                        buffers[role].add(i, row)
                        pending[role][i] = None
            episodes.extend(info["episodes"])
            task_sum += float(info["task_reward"][active].sum())
            energy_sum += float(info["energy_cost"][active].sum())
            actual_steps += int(active.sum())
            ticks += 1
            obs = next_obs
            if ticks > p.rollout_steps + self.env.settings.slow_interval + self.env.settings.reflex_interval:
                raise RuntimeError("Macro drain exceeded its bounded duration")
        self.total_steps += actual_steps
        self.last_durations = {
            role: [row["duration"] for trajectory in buf.trajectories for row in trajectory]
            for role, buf in buffers.items()
        }
        self.last_rates = dict(task_rate=task_sum / actual_steps, energy_rate=energy_sum / actual_steps)
        self.representation_data = (
            {k: np.stack(v) for k, v in representation.items()} if self.encoder is not None else None
        )
        return buffers, episodes, actual_steps

    @torch.no_grad()
    def measure_task_reference(self, steps):
        """Task reward rate of the frozen base alone (all residuals zero), then reset every environment."""
        env, n = self.env, self.env.num_envs
        total = count = 0.0
        for _ in range(steps):
            env.set_slow(np.zeros((n, env.slow_action_dim)), np.arange(n))
            env.set_reflex(np.zeros((n, env.reflex_action_dim)), np.arange(n))  # zero foot/phase offsets
            obs = self.observe()
            _, _, _, info = env.step_coop(self.base(obs["base"].to(self.device)).cpu())
            total += float(info["task_reward"].sum())
            count += n
        env.reset_idx(np.arange(n))
        env.compute_observations()
        self.task_reference = total / count
        return self.task_reference

    def update_lagrange(self):
        """Dual ascent on lambda: raise it while the task rate is below margin * reference."""
        s = self.env.settings
        if s.objective != "energy_constrained":
            return {}
        if self.task_reference is None:
            raise RuntimeError("energy_constrained training needs measure_task_reference() first")
        target = s.task_margin * self.task_reference
        violation = (target - self.last_rates["task_rate"]) / max(abs(target), 1e-8)
        self.env.lagrange = float(np.clip(self.env.lagrange + s.lagrange_lr * violation, 0, s.lagrange_max))
        return dict(lagrange=self.env.lagrange, task_target=target, constraint_violation=violation)

    def update(self, buffers):
        p, stats = self.params, {}
        order = ("reflex", "slow") if self.iteration % 2 == 0 else ("slow", "reflex")
        for role in order:
            if role not in self.train_roles:
                continue
            data = buffers[role].tensors(self.device)
            agent, optimizer = self.agents[role], self.optimizers[role]
            if p.value_normalization:
                agent.normalize_returns(data["return"], optimizer)
            losses, kls, gradients = [], [], []
            stop = False
            for _ in range(p.epochs):
                indices = torch.randperm(len(data["obs"]), device=self.device)
                for batch in torch.tensor_split(indices, min(p.minibatches, len(indices))):
                    dist = self.distribution(data["obs"][batch], role)
                    logp = dist.log_prob(data["action"][batch]).sum(-1)
                    entropy = dist.entropy().sum(-1)
                    if self.shared:
                        slow_dist = self.shared.distribution(data["slow_obs"][batch], "slow")
                        logp = logp + data["slow_due"][batch] * slow_dist.log_prob(data["slow_action"][batch]).sum(-1)
                        entropy = entropy + data["slow_due"][batch] * slow_dist.entropy().sum(-1)
                    ratio = (logp - data["logp"][batch]).exp()
                    kl = ((ratio - 1) - (logp - data["logp"][batch])).mean()
                    if not torch.isfinite(kl) or not torch.isfinite(ratio).all():
                        raise FloatingPointError("Nonfinite PPO ratio")
                    kls.append(float(kl.detach()))
                    if float(kl.detach()) > p.target_kl * 1.5:
                        stop = True
                        break
                    advantage = data["advantage"][batch]
                    surrogate = -torch.minimum(
                        ratio * advantage, ratio.clamp(1 - p.clip, 1 + p.clip) * advantage
                    ).mean()
                    value_error = agent.value(self.critic_input(data, batch)) - data["return"][batch]
                    value_loss = (value_error / agent.return_norm.var[0].sqrt()).square().mean()
                    actor_weight = float(self.iteration >= p.critic_warmup_iterations)
                    loss = actor_weight * (surrogate - p.entropy * entropy.mean()) + 0.5 * value_loss
                    optimizer.zero_grad()
                    if self.shared_optimizer:
                        self.shared_optimizer.zero_grad()
                    if self.encoder is not None:
                        self.encoder_optimizer.zero_grad()
                    loss.backward()
                    if self.encoder is not None:
                        # Only the value loss reaches the encoder: actor inputs hold detached latents.
                        torch.nn.utils.clip_grad_norm_(self.encoder.representation_parameters(), p.max_grad_norm)
                        self.encoder_optimizer.step()
                    parameters = list(agent.parameters()) + (list(self.shared.parameters()) if self.shared else [])
                    norm = torch.nn.utils.clip_grad_norm_(parameters, p.max_grad_norm)
                    if not torch.isfinite(norm):
                        raise FloatingPointError("Nonfinite PPO gradient")
                    optimizer.step()
                    if self.shared_optimizer:
                        self.shared_optimizer.step()
                    losses.append(float(loss.detach()))
                    gradients.append(float(norm))
                if stop:
                    break
            stats[role + "_loss"] = float(np.mean(losses)) if losses else 0.0
            stats[role + "_kl"] = float(np.mean(kls))
            stats[role + "_grad_norm"] = float(np.mean(gradients)) if gradients else 0.0
            stats[role + "_decisions"] = len(data["obs"])
        if self.encoder is not None:
            stats.update(self.update_representation())
        if module_hash(self.base) != self.base_hash:
            raise RuntimeError("Frozen base parameters/normalizer changed")
        self.iteration += 1
        return stats

    def update_representation(self):
        """SPR latent prediction and the Reflex heads on the latest rollout (time, env) arrays."""
        p, d = self.params, self.representation_data
        T = len(d["keep"])
        span = STRIDE * HORIZON
        t_idx, e_idx = np.nonzero(d["keep"])
        # SPR anchors need every future frame target in the same episode and kept.
        ahead = t_idx + span < T
        future_t = np.clip(t_idx + span, 0, T - 1)
        same = ahead & (d["episode"][future_t, e_idx] == d["episode"][t_idx, e_idx])
        for k in range(1, HORIZON + 1):
            tk = np.clip(t_idx + STRIDE * k, 0, T - 1)
            same &= d["keep"][tk, e_idx]
        anchors = np.flatnonzero(same)
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.device)
        rng = np.random.default_rng(self.iteration)
        spr_losses, forward_losses = [], []
        for _ in range(p.representation_steps):
            if len(anchors):
                pick = anchors[rng.integers(len(anchors), size=min(p.representation_batch, len(anchors)))]
                t, e = t_idx[pick], e_idx[pick]
                future = np.stack([d["window"][t + STRIDE * k, e] for k in range(1, HORIZON + 1)], 1)
                commands = np.stack([d["efference"][t + STRIDE * (k - 1) + 1, e] for k in range(1, HORIZON + 1)], 1)
                spr = self.encoder.spr_loss(tensor(d["window"][t, e]), tensor(future), tensor(commands))
                self.encoder_optimizer.zero_grad()
                spr.backward()
                torch.nn.utils.clip_grad_norm_(self.encoder.representation_parameters(), p.max_grad_norm)
                self.encoder_optimizer.step()
                self.encoder.update_target()
                spr_losses.append(float(spr.detach()))
            pick = rng.integers(len(t_idx), size=min(p.representation_batch, len(t_idx)))
            t, e = t_idx[pick], e_idx[pick]
            forward_loss = self.encoder.head_loss(
                tensor(d["previous"][t, e]), tensor(d["current"][t, e]), tensor(d["efference"][t, e]), tensor(d["valid"][t, e])
            )
            self.head_optimizer.zero_grad()
            forward_loss.backward()
            self.head_optimizer.step()
            forward_losses.append(float(forward_loss.detach()))
        return dict(
            spr_loss=float(np.mean(spr_losses)) if spr_losses else float("nan"),
            forward_loss=float(np.mean(forward_losses)),
        )

    @torch.no_grad()
    def act_step(self, deterministic=True, active=None):
        obs = self.observe()
        active = np.ones(self.env.num_envs, dtype=bool) if active is None else active
        for role in ("slow", "reflex"):
            ids = np.flatnonzero(active & (getattr(self.env, role + "_countdown") == 0))
            if len(ids):
                _, _, action, _, _ = self.actions(obs, role, ids, deterministic)
                getattr(self.env, "set_" + role)(action, ids)
                obs = self.observe()
        return self.env.step_coop(self.base(obs["base"].to(self.device)).cpu(), active)

    def save(self, path):
        if self.env.slow_countdown.any() or self.env.reflex_countdown.any():
            raise RuntimeError("Save only at drained decision boundaries")
        atomic_save(
            dict(
                version=1,
                learner_device=str(self.device),
                runtime_versions={
                    "torch": str(torch.__version__),
                    "mujoco": mujoco.__version__,
                    "numpy": np.__version__,
                },
                stage=self.stage,
                settings=asdict(self.env.settings),
                params=asdict(self.params),
                audit=self.audit,
                environment_config=class_to_dict(self.env.cfg),
                iteration=self.iteration,
                total_steps=self.total_steps,
                dual=dict(lagrange=self.env.lagrange, task_reference=self.task_reference),
                agents={k: v.state_dict() for k, v in self.agents.items()},
                optimizers={k: v.state_dict() for k, v in self.optimizers.items()},
                shared=self.shared.state_dict() if self.shared else None,
                shared_optimizer=self.shared_optimizer.state_dict() if self.shared_optimizer else None,
                encoder=self.encoder.state_dict() if self.encoder is not None else None,
                encoder_optimizers=(
                    dict(representation=self.encoder_optimizer.state_dict(), heads=self.head_optimizer.state_dict())
                    if self.encoder is not None else None
                ),
                environment=self.env.state_dict(),
                torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
                mps_rng=torch.mps.get_rng_state() if self.device.type == "mps" else None,
                cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
            ),
            path,
        )

    def load(self, path, resume=True, roles=None):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["audit"]["checkpoint_sha256"] != self.audit["checkpoint_sha256"]:
            raise ValueError("Residual checkpoint uses a different frozen base")
        for key, default in (
            ("residual_mode", "spatial"),
            ("compact_spatial_actions", False),
            ("direction_enabled", False),
            ("direction_scale", 1.0),
        ):
            if state["settings"].get(key, default) != getattr(self.env.settings, key):
                raise ValueError(f"Residual action contract mismatch: {key}")
        if resume and (
            state.get("learner_device") != str(self.device)
            or state["audit"].get("source_sha256") != self.audit.get("source_sha256")
            or state.get("runtime_versions")
            != {"torch": str(torch.__version__), "mujoco": mujoco.__version__, "numpy": np.__version__}
        ):
            raise ValueError(
                "Exact resume requires the same source, runtime versions and learner device; use warm-start otherwise"
            )
        if resume and (
            state["settings"] != asdict(self.env.settings)
            or state["params"] != asdict(self.params)
            or state["stage"] != self.stage
            or state["environment_config"] != class_to_dict(self.env.cfg)
        ):
            raise ValueError("Exact resume requires matching settings, stage and PPO configuration")
        for role in roles or self.agents:
            self.agents[role].load_state_dict(state["agents"][role], strict=True)
            if resume:
                self.optimizers[role].load_state_dict(state["optimizers"][role])
        if self.shared is not None:
            if state["shared"] is None:
                raise ValueError("Monolithic checkpoint required")
            self.shared.load_state_dict(state["shared"])
            if resume:
                self.shared_optimizer.load_state_dict(state["shared_optimizer"])
        if self.encoder is not None:
            if state.get("encoder") is None:
                raise ValueError("History-encoder checkpoint required")
            self.encoder.load_state_dict(state["encoder"])
            if resume:
                self.encoder_optimizer.load_state_dict(state["encoder_optimizers"]["representation"])
                self.head_optimizer.load_state_dict(state["encoder_optimizers"]["heads"])
        if resume:
            self.env.load_state_dict(state["environment"])
            self.iteration, self.total_steps = state["iteration"], state["total_steps"]
            dual = state.get("dual") or {}
            self.env.lagrange = dual.get("lagrange", self.env.lagrange)
            self.task_reference = dual.get("task_reference")
            torch.set_rng_state(state["torch_rng"])
            np.random.set_state(state["numpy_rng"])
            random.setstate(state["python_rng"])
            if self.device.type == "mps" and state.get("mps_rng") is not None:
                torch.mps.set_rng_state(state["mps_rng"])
            if self.device.type == "cuda" and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
