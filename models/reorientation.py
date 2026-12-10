import torch
import torch.nn as nn
import torch.nn.functional as F

class MovingFrameTransform(nn.Module):

    def __init__(self, ambient_rank, intrinsic_rank, hidden, skew_rank, max_gate, frame_init_scale):
        super().__init__()
        if not 0 < intrinsic_rank <= ambient_rank:
            raise ValueError('Require 0 < d <= R')
        self.ambient_rank = ambient_rank
        self.intrinsic_rank = intrinsic_rank
        self.skew_rank = skew_rank
        self.max_gate = max_gate
        self.generator = nn.Sequential(nn.Linear(intrinsic_rank, hidden), nn.SiLU(inplace=True), nn.Linear(hidden, 2 * ambient_rank * skew_rank))
        nn.init.normal_(self.generator[-1].weight, std=frame_init_scale)
        nn.init.zeros_(self.generator[-1].bias)
        self.raw_gate = nn.Parameter(torch.zeros(()))

    def forward(self, base_core):
        z = base_core[:, :self.intrinsic_rank]
        safe = F.pad(z, (0, self.ambient_rank - self.intrinsic_rank))
        uv = self.generator(z).view(z.shape[0], 2, self.ambient_rank, self.skew_rank)
        u, v = (uv[:, 0], uv[:, 1])
        skew = (u @ v.transpose(1, 2) - v @ u.transpose(1, 2)) / (self.skew_rank * self.ambient_rank) ** 0.5
        half = 0.5 * self.max_gate * torch.tanh(self.raw_gate) * skew
        eye = torch.eye(self.ambient_rank, device=z.device, dtype=z.dtype).unsqueeze(0)
        return torch.linalg.solve(eye - half, (eye + half) @ safe.unsqueeze(-1)).squeeze(-1)
