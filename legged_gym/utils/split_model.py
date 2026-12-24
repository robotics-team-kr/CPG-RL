"""Actor with one MLP per observation group, so each reflex sees only its own inputs."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from torch import nn


class SplitMLP(nn.Module):
    def __init__(self, widths, outputs, hidden_dims, activation):
        super().__init__()
        self.widths = list(widths)
        self.branches = nn.ModuleList(MLP(w, o, hidden_dims, activation) for w, o in zip(widths, outputs))

    def forward(self, x):
        parts = torch.split(x, self.widths, dim=-1)
        return torch.cat([branch(part) for branch, part in zip(self.branches, parts)], dim=-1)


class SplitMLPModel(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, group_outputs, hidden_dims, activation, **kwargs):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, **kwargs)
        if sum(group_outputs) != output_dim or len(group_outputs) != len(self.obs_groups):
            raise ValueError("group_outputs needs one width per actor group, summing to the action count")
        widths = [obs[group].shape[-1] for group in self.obs_groups]
        self.mlp = SplitMLP(widths, group_outputs, hidden_dims, activation)
