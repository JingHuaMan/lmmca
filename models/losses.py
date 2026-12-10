from __future__ import annotations
from typing import Sequence
import torch
import torch.nn.functional as F

def lmmca_velocity_smoothness(velocity: torch.Tensor) -> torch.Tensor:
    dz = velocity[:, :, 1:, :, :] - velocity[:, :, :-1, :, :]
    dy = velocity[:, :, :, 1:, :] - velocity[:, :, :, :-1, :]
    dx = velocity[:, :, :, :, 1:] - velocity[:, :, :, :, :-1]
    return (dz.square().mean() + dy.square().mean() + dx.square().mean()) / 3.0
