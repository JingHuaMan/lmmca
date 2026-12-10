from __future__ import annotations
from typing import Dict, Sequence, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LMMCASpatialTransformer(nn.Module):

    def __init__(self, padding_mode: str='border'):
        super().__init__()
        self.padding_mode = padding_mode
        self._grid_cache: Dict[Tuple, torch.Tensor] = {}

    def _base_grid(self, spatial: Sequence[int], device, dtype) -> torch.Tensor:
        d, h, w = [int(v) for v in spatial]
        key = (d, h, w, str(device), str(dtype))
        grid = self._grid_cache.get(key)
        if grid is None or grid.device != device:
            z = 2.0 * (torch.arange(d, device=device, dtype=dtype) + 0.5) / d - 1.0
            y = 2.0 * (torch.arange(h, device=device, dtype=dtype) + 0.5) / h - 1.0
            x = 2.0 * (torch.arange(w, device=device, dtype=dtype) + 0.5) / w - 1.0
            zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')
            grid = torch.stack((xx, yy, zz), dim=-1).unsqueeze(0)
            self._grid_cache[key] = grid
        return grid

    def forward(self, source: torch.Tensor, displacement_zyx: torch.Tensor) -> torch.Tensor:
        if source.ndim != 5 or displacement_zyx.ndim != 5:
            raise ValueError('source and displacement must be 5D tensors')
        if displacement_zyx.shape[1] != 3:
            raise ValueError('displacement must have 3 channels ordered as (z, y, x)')
        if source.shape[0] != displacement_zyx.shape[0] or source.shape[2:] != displacement_zyx.shape[2:]:
            raise ValueError('source and displacement batch/spatial shapes must match')
        b, _, d, h, w = source.shape
        base = self._base_grid((d, h, w), source.device, source.dtype).expand(b, -1, -1, -1, -1)
        dz = displacement_zyx[:, 0] * (2.0 / float(d))
        dy = displacement_zyx[:, 1] * (2.0 / float(h))
        dx = displacement_zyx[:, 2] * (2.0 / float(w))
        delta = torch.stack((dx, dy, dz), dim=-1)
        grid = base + delta
        return F.grid_sample(source, grid, mode='bilinear', padding_mode=self.padding_mode, align_corners=False)

class LMMCASVFIntegrator(nn.Module):

    def __init__(self, steps: int=7, padding_mode: str='border'):
        super().__init__()
        self.steps = int(steps)
        self.transformer = LMMCASpatialTransformer(padding_mode=padding_mode)

    def forward(self, velocity_zyx: torch.Tensor) -> torch.Tensor:
        displacement = velocity_zyx.float() / float(2 ** self.steps)
        for _ in range(self.steps):
            displacement = displacement + self.transformer(displacement, displacement)
        return displacement.to(dtype=velocity_zyx.dtype)

class LMMCASpectralCodec:

    def __init__(self, parent_size: Sequence[int]):
        if len(parent_size) != 3:
            raise ValueError('parent_size must contain kD, kH, kW')
        self.parent_size = tuple((int(v) for v in parent_size))
        if min(self.parent_size) <= 0:
            raise ValueError('all parent dimensions must be positive')
        self._basis_cache: Dict[Tuple, torch.Tensor] = {}

    @staticmethod
    def _dct_rows(k: int, n: int, device, dtype) -> torch.Tensor:
        if k > n:
            raise ValueError(f'DCT parent size {k} cannot exceed spatial size {n}')
        x = torch.arange(n, device=device, dtype=dtype) + 0.5
        freq = torch.arange(k, device=device, dtype=dtype).unsqueeze(1)
        rows = torch.cos(math.pi / float(n) * freq * x.unsqueeze(0))
        rows[0] *= math.sqrt(1.0 / float(n))
        if k > 1:
            rows[1:] *= math.sqrt(2.0 / float(n))
        return rows

    def _basis(self, k: int, n: int, device, dtype) -> torch.Tensor:
        key = (k, n, str(device), str(dtype))
        value = self._basis_cache.get(key)
        if value is None or value.device != device:
            value = self._dct_rows(k, n, device, dtype)
            self._basis_cache[key] = value
        return value

    @property
    def dimension(self) -> int:
        kd, kh, kw = self.parent_size
        return 3 * kd * kh * kw

    def encode(self, velocity_zyx: torch.Tensor) -> torch.Tensor:
        if velocity_zyx.ndim != 5 or velocity_zyx.shape[1] != 3:
            raise ValueError('velocity must be Bx3xDxHxW')
        x = velocity_zyx.float()
        _, _, d, h, w = x.shape
        kd, kh, kw = self.parent_size
        bd = self._basis(kd, d, x.device, x.dtype)
        bh = self._basis(kh, h, x.device, x.dtype)
        bw = self._basis(kw, w, x.device, x.dtype)
        y = torch.einsum('qd,bcdhw->bcqhw', bd, x)
        y = torch.einsum('rh,bcqhw->bcqrw', bh, y)
        y = torch.einsum('sw,bcqrw->bcqrs', bw, y)
        return y.reshape(x.shape[0], -1)

    def decode(self, coefficient: torch.Tensor, spatial_shape: Sequence[int]) -> torch.Tensor:
        if coefficient.ndim != 2 or coefficient.shape[1] != self.dimension:
            raise ValueError(f'coefficient must be Bx{self.dimension}, got {tuple(coefficient.shape)}')
        d, h, w = [int(v) for v in spatial_shape]
        kd, kh, kw = self.parent_size
        c = coefficient.float().reshape(coefficient.shape[0], 3, kd, kh, kw)
        bd = self._basis(kd, d, c.device, c.dtype)
        bh = self._basis(kh, h, c.device, c.dtype)
        bw = self._basis(kw, w, c.device, c.dtype)
        y = torch.einsum('qd,bcqrs->bcdrs', bd, c)
        y = torch.einsum('rh,bcdrs->bcdhs', bh, y)
        y = torch.einsum('sw,bcdhs->bcdhw', bw, y)
        return y.to(dtype=coefficient.dtype)

class LMMCAOjaBasis(nn.Module):

    def __init__(self, dimension: int, max_rank: int, init_samples: int, buffer_size: int, learning_rate: float, centering: bool=False, covariance_decay: float=0.95, min_energy: float=1e-08):
        super().__init__()
        self.dimension = int(dimension)
        self.max_rank = int(max_rank)
        self.init_samples = max(int(init_samples), self.max_rank)
        self.buffer_size = max(1, int(buffer_size))
        self.learning_rate = float(learning_rate)
        self.centering = bool(centering)
        self.covariance_decay = float(covariance_decay)
        self.min_energy = float(min_energy)
        if self.max_rank > self.dimension:
            raise ValueError('max_rank cannot exceed DCT parent dimension')
        self.register_buffer('basis', torch.zeros(self.dimension, self.max_rank, dtype=torch.float32))
        self.register_buffer('eigenvalues', torch.zeros(self.max_rank, dtype=torch.float32))
        self.register_buffer('mean', torch.zeros(self.dimension, dtype=torch.float32))
        self.register_buffer('init_storage', torch.zeros(self.init_samples, self.dimension, dtype=torch.float32))
        self.register_buffer('update_storage', torch.zeros(self.buffer_size, self.dimension, dtype=torch.float32))
        self.register_buffer('init_count', torch.zeros((), dtype=torch.long))
        self.register_buffer('update_count', torch.zeros((), dtype=torch.long))
        self.register_buffer('seen_count', torch.zeros((), dtype=torch.long))
        self.register_buffer('num_updates', torch.zeros((), dtype=torch.long))
        self.register_buffer('ready', torch.zeros((), dtype=torch.bool))

    def extra_repr(self) -> str:
        return f'dimension={self.dimension}, max_rank={self.max_rank}, init_samples={self.init_samples}, buffer_size={self.buffer_size}, centering={self.centering}'

    @torch.no_grad()
    def observe(self, coefficient: torch.Tensor, step_scale: float=1.0) -> None:
        if coefficient.ndim != 2 or coefficient.shape[1] != self.dimension:
            raise ValueError('invalid coefficient shape for Oja basis')
        h = coefficient.detach().float()
        energy = h.square().sum(dim=1)
        valid = torch.isfinite(energy) & (energy > self.min_energy)
        h = h[valid]
        if h.numel() == 0:
            return
        offset = 0
        if not bool(self.ready.item()):
            remaining = self.init_samples - int(self.init_count.item())
            take = min(remaining, int(h.shape[0]))
            if take > 0:
                start = int(self.init_count.item())
                self.init_storage[start:start + take].copy_(h[:take])
                self.init_count.add_(take)
                offset = take
            current_count = int(self.init_count.item())
            if current_count >= self.init_samples:
                self._initialize_from_data()
        if bool(self.ready.item()) and offset < h.shape[0]:
            self._append_updates(h[offset:], step_scale=float(step_scale))

    @torch.no_grad()
    def _initialize_from_data(self) -> None:
        x_raw = self.init_storage[:self.init_samples]
        if self.centering:
            self.mean.copy_(x_raw.mean(dim=0))
            x = x_raw - self.mean
        else:
            self.mean.zero_()
            x = x_raw
        self.seen_count.fill_(self.init_samples)
        _, singular_values, vh = torch.linalg.svd(x, full_matrices=False)
        m = vh[:self.max_rank].transpose(0, 1).contiguous()
        m, _ = torch.linalg.qr(m, mode='reduced')
        self.basis.copy_(m)
        eig = singular_values[:self.max_rank].square() / float(max(self.init_samples, 1))
        self.eigenvalues.copy_(eig.clamp_min(0.0))
        self.ready.fill_(True)
        self.update_count.zero_()

    @torch.no_grad()
    def _center_update_batch(self, h: torch.Tensor) -> torch.Tensor:
        if not self.centering:
            return h
        old_n = int(self.seen_count.item())
        batch_n = int(h.shape[0])
        new_n = old_n + batch_n
        batch_mean = h.mean(dim=0)
        if old_n == 0:
            self.mean.copy_(batch_mean)
        else:
            self.mean.add_((batch_mean - self.mean) * (float(batch_n) / float(new_n)))
        self.seen_count.fill_(new_n)
        return h - self.mean

    @torch.no_grad()
    def _append_updates(self, h: torch.Tensor, step_scale: float) -> None:
        h = self._center_update_batch(h)
        offset = 0
        while offset < h.shape[0]:
            count = int(self.update_count.item())
            take = min(self.buffer_size - count, int(h.shape[0]) - offset)
            self.update_storage[count:count + take].copy_(h[offset:offset + take])
            self.update_count.add_(take)
            offset += take
            if int(self.update_count.item()) >= self.buffer_size:
                self._oja_update(self.update_storage, step_scale=step_scale)
                self.update_count.zero_()

    @torch.no_grad()
    def _oja_update(self, h: torch.Tensor, step_scale: float) -> None:
        energy = h.square().sum(dim=1).mean()
        if not torch.isfinite(energy) or float(energy.item()) <= self.min_energy:
            return
        old = self.basis.clone()
        projected = h @ old
        covariance_times_basis = h.transpose(0, 1) @ projected / float(h.shape[0])
        small_covariance = old.transpose(0, 1) @ covariance_times_basis
        correction = old @ torch.triu(small_covariance)
        gradient = covariance_times_basis - correction
        eta = self.learning_rate * max(0.0, float(step_scale))
        proposal = old + eta * gradient / (energy + 1e-12)
        updated, _ = torch.linalg.qr(proposal, mode='reduced')
        signs = torch.sign(torch.diagonal(old.transpose(0, 1) @ updated))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        updated = updated * signs.unsqueeze(0)
        self.basis.copy_(updated)
        batch_eigen = (h @ updated).square().mean(dim=0)
        if int(self.num_updates.item()) == 0:
            self.eigenvalues.copy_(batch_eigen)
        else:
            self.eigenvalues.mul_(self.covariance_decay).add_(batch_eigen, alpha=1.0 - self.covariance_decay)
        self.num_updates.add_(1)

    def centered(self, coefficient: torch.Tensor) -> torch.Tensor:
        if self.centering:
            return coefficient.float() - self.mean.unsqueeze(0)
        return coefficient.float()

    def project(self, coefficient: torch.Tensor, rank: int | None=None) -> torch.Tensor:
        if not bool(self.ready.item()):
            raise RuntimeError('Oja basis is not initialized yet')
        r = self.max_rank if rank is None else int(rank)
        return self.centered(coefficient) @ self.basis[:, :r]

    def coefficient_from_core(self, core: torch.Tensor, rank: int) -> torch.Tensor:
        if not bool(self.ready.item()):
            raise RuntimeError('Oja basis is not initialized yet')
        r = int(rank)
        coefficient = core[:, :r].float() @ self.basis[:, :r].transpose(0, 1)
        if self.centering:
            coefficient = coefficient + self.mean.unsqueeze(0)
        return coefficient

    def explained_energy(self, coefficient: torch.Tensor) -> torch.Tensor:
        centered = self.centered(coefficient)
        projected = centered @ self.basis @ self.basis.transpose(0, 1)
        numerator = projected.square().sum(dim=1)
        denominator = centered.square().sum(dim=1).clamp_min(1e-12)
        return (numerator / denominator).mean()
