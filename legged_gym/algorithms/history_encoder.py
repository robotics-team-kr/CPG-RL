"""Proprioceptive history encoder for the blind CPG/Reflex agents.

- Latent z (slow CPG): SPR-style multi-step self-prediction in latent space with an EMA target, plus critic-loss
  backprop applied by the PPO update. No reconstruction: the offline probe showed sensory targets pull z towards
  gait phase, which the CPG already knows.
- 1-step sensory prediction error (Reflex): a separate forward model sharing no parameters with z. The error compares the current measurement with a prediction made from the previous frame and the motor command
  that produced it, so it never uses a future observation.
- StateEstimator: linear velocity and foot contact from the same window, trained offline with simulator labels and
  frozen afterwards. Its estimates replace the true values in the frozen base's observation (no foot sensors, no
  velocity sensor on the robot), so base, residual actors and every compared arm share one sensing model.
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn

from .cooperative_actor_critic import RunningNorm, mlp

STRIDE, FRAMES = 5, 20  # 0.05 s frames over a 1 s window
HORIZON = 4  # latent targets 0.05-0.2 s ahead


class HistoryEncoder(nn.Module):
    def __init__(self, frame_dim, efference_dim, latent=32):
        super().__init__()
        self.frame_norm, self.efference_norm = RunningNorm(frame_dim), RunningNorm(efference_dim)
        self.enc = mlp(FRAMES * frame_dim, latent, (256, 256))
        self.trans = mlp(latent + efference_dim, latent, (256, 256))
        self.proj = mlp(latent, 64, (128,))
        self.pred = mlp(64, 64, (128,))
        self.target = nn.ModuleDict(dict(enc=copy.deepcopy(self.enc), proj=copy.deepcopy(self.proj))).requires_grad_(False)
        self.forward_head = mlp(frame_dim + efference_dim, frame_dim, (128, 128))

    def representation_parameters(self):
        return [p for m in (self.enc, self.trans, self.proj, self.pred) for p in m.parameters()]

    def head_parameters(self):
        return list(self.forward_head.parameters())

    def encode(self, window):
        """window: raw frames (B, FRAMES, frame_dim) -> latent (B, latent)."""
        return self.enc(self.frame_norm(window).flatten(1))

    @torch.no_grad()
    def features(self, window, previous, current, efference, valid):
        z = self.encode(window)
        predicted = self.forward_head(torch.cat((self.frame_norm(previous), self.efference_norm(efference)), 1))
        error = (self.frame_norm(current) - predicted) * valid[:, None]
        return z, error

    @torch.no_grad()
    def update_target(self, tau=0.99):
        for target, online in ((self.target["enc"], self.enc), (self.target["proj"], self.proj)):
            for p, q in zip(target.parameters(), online.parameters()):
                p.mul_(tau).add_(q, alpha=1 - tau)

    def spr_loss(self, window, future_windows, efferences):
        """future_windows: (B, HORIZON, FRAMES, D); efferences: (B, HORIZON, E), first command of each 0.05 s segment."""
        z = self.encode(window)
        loss = 0.0
        for k in range(future_windows.shape[1]):
            z = z + self.trans(torch.cat((z, self.efference_norm(efferences[:, k])), 1))
            with torch.no_grad():
                target = self.target["proj"](self.target["enc"](self.frame_norm(future_windows[:, k]).flatten(1)))
            loss = loss + (2 - 2 * F.cosine_similarity(self.pred(self.proj(z)), target, dim=1)).mean()
        return loss / future_windows.shape[1]

    def head_loss(self, previous, current, efference, valid):
        predicted = self.forward_head(torch.cat((self.frame_norm(previous), self.efference_norm(efference)), 1))
        error = (predicted - self.frame_norm(current)).square().mean(1)
        return (error * valid).sum() / valid.sum().clamp_min(1)


class StateEstimator(nn.Module):
    def __init__(self, frame_dim):
        super().__init__()
        self.frame_norm = RunningNorm(frame_dim)
        self.net = mlp(FRAMES * frame_dim, 3 + 4, (256, 128))

    def forward(self, window):
        """-> body linear velocity (B, 3), contact logits (B, 4)."""
        out = self.net(self.frame_norm(window).flatten(1))
        return out[:, :3], out[:, 3:]

    @staticmethod
    def load(path, device="cpu"):
        state = torch.load(path, map_location=device, weights_only=False)
        model = StateEstimator(state["frame_dim"]).to(device)
        model.load_state_dict(state["model"])
        return model.requires_grad_(False).eval()
