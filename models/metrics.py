import torch
import torch.nn.functional as F
from torchmetrics import Metric

def _require_2d3d(x: torch.Tensor, is_3d: bool, name: str):
    need = 3 if is_3d else 2
    min_ndim = 1 + 1 + need
    if x.ndim < min_ndim:
        raise ValueError(f"[{name}] expects {('3D' if is_3d else '2D')} tensors with at least {min_ndim} dims, got shape={tuple(x.shape)}")

class NMI(Metric):
    full_state_update: bool = False

    def __init__(self, opt=None, bins: int=64, eps: float=1e-12, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, 'is_3d', False)) if opt is not None else False
        self.bins = int(bins)
        self.eps = eps
        self.add_state('values', default=torch.tensor([], dtype=torch.float32), dist_reduce_fx='cat')

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.float()
        target = target.float()
        if preds.shape != target.shape:
            raise ValueError(f'[NMI] preds/target shape mismatch: {preds.shape} vs {target.shape}')
        _require_2d3d(preds, self.is_3d, 'NMI')
        N = preds.size(0)
        x = preds.reshape(N, -1)
        y = target.reshape(N, -1)
        out_vals = []
        for i in range(N):
            xi = x[i]
            yi = y[i]
            lo = torch.min(torch.min(xi), torch.min(yi))
            hi = torch.max(torch.max(xi), torch.max(yi))
            if not torch.isfinite(lo) or not torch.isfinite(hi) or hi - lo < self.eps:
                out_vals.append(torch.tensor(0.0, device=xi.device, dtype=xi.dtype))
                continue
            scale = (self.bins - 1) / (hi - lo + self.eps)
            xi_q = torch.clamp(((xi - lo) * scale).floor().long(), 0, self.bins - 1)
            yi_q = torch.clamp(((yi - lo) * scale).floor().long(), 0, self.bins - 1)
            idx = xi_q * self.bins + yi_q
            joint = torch.bincount(idx, minlength=self.bins * self.bins).float()
            joint = joint.view(self.bins, self.bins)
            joint_prob = joint / (joint.sum() + self.eps)
            px = joint_prob.sum(dim=1)
            py = joint_prob.sum(dim=0)
            Hx = -(px * (px + self.eps).log()).sum()
            Hy = -(py * (py + self.eps).log()).sum()
            Hxy = -(joint_prob * (joint_prob + self.eps).log()).sum()
            I = Hx + Hy - Hxy
            nmi = 2.0 * I / (Hx + Hy + self.eps)
            out_vals.append(nmi)
        vals = torch.stack(out_vals)
        self.values = torch.cat([self.values.to(vals.device, vals.dtype), vals.detach()])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()

class SSIM(Metric):
    full_state_update: bool = False

    def __init__(self, opt=None, data_range: float=1.0, kernel_size: int=11, sigma: float=None, k1: float=0.01, k2: float=0.03, padding_mode: str='reflect', eps: float=1e-12, **kwargs):
        super().__init__(**kwargs)
        self.is_3d = bool(getattr(opt, 'is_3d', False)) if opt is not None else False
        self.data_range = float(data_range)
        self.kernel_size = int(kernel_size)
        assert self.kernel_size % 2 == 1 and self.kernel_size >= 3, 'kernel_size must be odd and >=3'
        self.sigma = float(sigma) if sigma is not None else self.kernel_size / 5.0
        self.k1 = float(k1)
        self.k2 = float(k2)
        self.C1 = (self.k1 * self.data_range) ** 2
        self.C2 = (self.k2 * self.data_range) ** 2
        self.padding_mode = padding_mode
        self.eps = float(eps)
        self.add_state('values', default=torch.tensor([], dtype=torch.float32), dist_reduce_fx='cat')
        self._cached = {'C': None, 'nd': None, 'device': None, 'dtype': None, 'kernel': None, 'pad': None}

    def _gaussian_1d(self, k: int, sigma: float, device, dtype):
        half = (k - 1) / 2.0
        x = torch.arange(-half, half + 1, device=device, dtype=dtype)
        g = torch.exp(-x ** 2 / (2 * sigma * sigma))
        g = g / (g.sum() + self.eps)
        return g

    def _make_kernel(self, C: int, nd: int, device, dtype):
        g1d = self._gaussian_1d(self.kernel_size, self.sigma, device, dtype)
        if nd == 2:
            kernel2d = torch.outer(g1d, g1d)
            kernel2d = kernel2d / (kernel2d.sum() + self.eps)
            kernel = kernel2d[None, None, :, :].repeat(C, 1, 1, 1)
            pad = (self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2)
        elif nd == 3:
            k = self.kernel_size
            gz = g1d.view(k, 1, 1)
            gy = g1d.view(1, k, 1)
            gx = g1d.view(1, 1, k)
            kernel3d = gz * gy * gx
            kernel3d = kernel3d / (kernel3d.sum() + self.eps)
            kernel = kernel3d[None, None, :, :, :].repeat(C, 1, 1, 1, 1)
            pad = (self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2)
        else:
            raise ValueError('SSIM only supports 2D or 3D inputs.')
        return (kernel, pad)

    def _prepare_kernel(self, x: torch.Tensor):
        nd = 3 if self.is_3d else 2
        C = x.shape[1]
        dev, dt = (x.device, x.dtype)
        need_rebuild = self._cached['kernel'] is None or self._cached['C'] != C or self._cached['nd'] != nd or (self._cached['device'] != dev) or (self._cached['dtype'] != dt)
        if need_rebuild:
            kernel, pad = self._make_kernel(C, nd, dev, dt)
            self._cached.update({'C': C, 'nd': nd, 'device': dev, 'dtype': dt, 'kernel': kernel, 'pad': pad})

    def _pad(self, x: torch.Tensor):
        return F.pad(x, self._cached['pad'], mode=self.padding_mode)

    def _conv(self, x: torch.Tensor):
        nd = self._cached['nd']
        kernel = self._cached['kernel']
        groups = x.shape[1]
        if nd == 2:
            return F.conv2d(x, kernel, stride=1, padding=0, groups=groups)
        else:
            return F.conv3d(x, kernel, stride=1, padding=0, groups=groups)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        x = preds.float()
        y = target.float()
        if x.shape != y.shape:
            raise ValueError(f'[SSIM] preds/target shape mismatch: {x.shape} vs {y.shape}')
        if self.is_3d:
            if x.ndim != 5:
                raise ValueError(f'[SSIM] expects 3D tensors [N,C,D,H,W], got {tuple(x.shape)}')
        elif x.ndim != 4:
            raise ValueError(f'[SSIM] expects 2D tensors [N,C,H,W], got {tuple(x.shape)}')
        self._prepare_kernel(x)
        x_pad = self._pad(x)
        y_pad = self._pad(y)
        mu_x = self._conv(x_pad)
        mu_y = self._conv(y_pad)
        x2 = x_pad * x_pad
        y2 = y_pad * y_pad
        xy = x_pad * y_pad
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x = self._conv(x2) - mu_x2
        sigma_y = self._conv(y2) - mu_y2
        sigma_xy = self._conv(xy) - mu_xy
        num = (2 * mu_xy + self.C1) * (2 * sigma_xy + self.C2)
        den = (mu_x2 + mu_y2 + self.C1) * (sigma_x + sigma_y + self.C2)
        ssim_map = num / (den + self.eps)
        red_dims = tuple(range(1, ssim_map.ndim))
        ssim_per_sample = ssim_map.mean(dim=red_dims)
        ssim_batch = ssim_per_sample.mean()
        self.values = torch.cat([self.values.to(ssim_batch.device, ssim_batch.dtype), ssim_batch.detach().reshape(1)])

    def compute(self) -> torch.Tensor:
        if self.values.numel() == 0:
            return torch.tensor(0.0)
        return self.values.mean()
