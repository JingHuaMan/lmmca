from __future__ import annotations
import math
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.base_model import BaseModel
from models.losses import lmmca_velocity_smoothness
from models.networks import LMMCADenseNet, LMMCAMultiScaleCoreNet
from models.ops import LMMCASpectralCodec, LMMCAOjaBasis, LMMCASVFIntegrator
from models.reorientation import MovingFrameTransform
import logging
logger = logging.getLogger('LMMCA')
EPS = 1e-08

class LMMCASingleNetworkBundle(nn.Module):

    def __init__(self, rank: int, dense_channels: Sequence[int], core_channels: Sequence[int], norm: str='instance', core_norm: str='instance', core_norm_groups: int=8, core_final_linear_bias: bool=True, use_signed_difference: bool=False, use_coordinate_channels: bool=False, core_use_multiscale_features: bool=False):
        super().__init__()
        self.use_signed_difference = bool(use_signed_difference)
        self.use_coordinate_channels = bool(use_coordinate_channels)
        self.core_use_multiscale_features = bool(core_use_multiscale_features)
        input_channels = 4 if self.use_signed_difference else 3
        if self.use_coordinate_channels:
            input_channels += 3
        self.dense = LMMCADenseNet(input_channels, dense_channels, norm)
        self.core = LMMCAMultiScaleCoreNet(self.dense.encoder_channels, int(rank), core_channels, norm=core_norm, norm_groups=int(core_norm_groups), final_linear_bias=bool(core_final_linear_bias))

    @staticmethod
    def _coordinate_channels(reference: torch.Tensor) -> torch.Tensor:
        b, _, d, h, w = reference.shape
        dtype = reference.dtype
        device = reference.device
        z = torch.linspace(-1.0, 1.0, d, device=device, dtype=dtype).view(1, 1, d, 1, 1)
        y = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, 1, h, 1)
        x = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, 1, w)
        return torch.cat((z.expand(b, 1, d, h, w), y.expand(b, 1, d, h, w), x.expand(b, 1, d, h, w)), dim=1)

    def make_input(self, first: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        fields = [first, last, torch.abs(first - last)]
        if self.use_signed_difference:
            fields.append(last - first)
        if self.use_coordinate_channels:
            fields.append(self._coordinate_channels(first))
        return torch.cat(fields, dim=1)

    def forward_dense_for_core(self, x: torch.Tensor):
        return self.dense.forward_with_features(x)
        return self.dense.forward_with_bottleneck(x)

class LMMCAModel(BaseModel):

    def __init__(self, opt):
        super().__init__(opt)
        if not bool(getattr(opt, 'is_3d', False)):
            raise ValueError('LMMCA is a 3D model; use --is_3d')
        self.rank = int(opt.core_rank)
        if self.rank <= 0:
            raise ValueError('--core_rank must be positive')
        self.codec = LMMCASpectralCodec(opt.parent_size)
        if self.rank > self.codec.dimension:
            raise ValueError(f'--core_rank {self.rank} exceeds DCT parent dimension {self.codec.dimension}')
        core_norm_type = str(getattr(opt, 'core_norm_type', '') or opt.norm_type).lower()
        if core_norm_type == 'batch':
            core_norm_type = 'instance'
        if core_norm_type not in {'instance', 'group', 'none'}:
            raise ValueError(f'unsupported core norm type: {core_norm_type}')
        self.net_main = LMMCASingleNetworkBundle(rank=self.rank, dense_channels=opt.dense_channels, core_channels=opt.core_channels, norm=opt.norm_type, core_norm=core_norm_type, core_norm_groups=int(opt.core_norm_groups), core_final_linear_bias=not bool(getattr(opt, 'core_no_final_linear_bias', False)), use_signed_difference=bool(getattr(opt, 'use_signed_frame_difference', False)), use_coordinate_channels=bool(getattr(opt, 'use_coordinate_channels', False)), core_use_multiscale_features=bool(getattr(opt, 'core_use_multiscale_features', False))).to(self.device)
        self.net_basis = LMMCAOjaBasis(dimension=self.codec.dimension, max_rank=self.rank, init_samples=int(opt.oja_init_samples), buffer_size=int(opt.oja_buffer), learning_rate=float(opt.oja_lr), centering=bool(opt.centering), covariance_decay=float(opt.oja_cov_decay), min_energy=float(opt.oja_min_energy)).to(self.device)
        self.model_names = ['net_main', 'net_basis']
        self.loss_names = ['loss_main', 'loss_dense_image', 'loss_dense_smooth', 'loss_core_image', 'loss_core_dense_weight_mean', 'loss_core_velocity', 'loss_core_score', 'core_target_scale', 'loss_core_smooth', 'loss_dense_projection', 'dense_projection_scale', 'basis_ready', 'basis_updates', 'basis_init_count', 'basis_explained', 'core_sqrt_lambda_mean', 'core_sqrt_lambda_min', 'core_velocity_relative_l2', 'dense_projection_relative_l2']
        self.integrator = LMMCASVFIntegrator(opt.int_steps, opt.padding_mode).to(self.device)
        self.transformer = self.integrator.transformer
        self.first_frame = None
        self.last_frame = None
        self.video = None
        self.video_pred = None
        self.disp_seq = None
        self.image_paths = None
        self.n_first_frame = None
        self.n_last_frame = None
        self._basis_ready_epoch: Optional[int] = None
        self._invalid_basis_checkpoint = False
        self._invalid_basis_warning_emitted = False
        self._eval_iteration = 0
        self.dense_velocity = None
        self.projected_velocity = None
        self.core_velocity = None
        self.moving_warped = None
        self.fixed_warped = None
        self.core_moving_warped = None
        self.core_fixed_warped = None
        self.projected_moving_warped = None
        self.projected_fixed_warped = None
        self.difference = None
        self.core_difference = None
        self.projected_difference = None
        self.projection_gap_magnitude = None
        self.core_gap_magnitude = None
        self._zero_losses()
        self.net_main.core.manifold_transform = MovingFrameTransform(self.rank, opt.manifold_intrinsic_rank, opt.manifold_hidden, opt.manifold_skew_rank, opt.manifold_max_gate, opt.manifold_frame_init_scale).to(self.device)

    def _module_parameter_groups(self):
        use_no_decay = bool(getattr(self.opt, 'set_bias_norm_zero_weight_decay', False))
        weight_decay = float(getattr(self.opt, 'optimizer_weight_decay', 0.0) or 0.0)
        global_max = max(float(getattr(self.opt, 'optimizer_lr', 0.0) or 0.0), 1e-12)
        global_min = max(float(getattr(self.opt, 'lr_scheduler_eta_min', 0.0) or 0.0), 0.0)
        minimum_ratio = min(1.0, global_min / global_max)
        specs = (('dense', self.net_main.dense, float(self.opt.dense_lr)), ('core', self.net_main.core, float(self.opt.core_lr)))
        groups = []
        self._lr_group_specs = []
        for module_name, module, maximum_lr in specs:
            if maximum_lr <= 0:
                raise ValueError(f'{module_name}_lr must be positive')
            decay_parameters = []
            no_decay_parameters = []
            for parameter_name, parameter in module.named_parameters():
                if not parameter.requires_grad:
                    continue
                no_decay = parameter_name.endswith('.bias') or parameter.ndim <= 1
                if use_no_decay and no_decay:
                    no_decay_parameters.append(parameter)
                else:
                    decay_parameters.append(parameter)
            minimum_lr = maximum_lr * minimum_ratio
            for suffix, parameters, group_decay in (('decay', decay_parameters, weight_decay), ('no_decay', no_decay_parameters, 0.0)):
                if not parameters:
                    continue
                group_name = f'{module_name}_{suffix}'
                groups.append({'params': parameters, 'lr': maximum_lr, 'weight_decay': group_decay, 'group_name': group_name})
                self._lr_group_specs.append({'name': group_name, 'maximum': maximum_lr, 'minimum': minimum_lr})
        return groups

    def set_optimizers(self):
        if bool(getattr(self.opt, 'use_lightning_fabric', False)):
            raise NotImplementedError('LMMCA currently does not support Lightning Fabric')
        optimizer_name = str(getattr(self.opt, 'optimizer', 'adamw')).lower()
        if optimizer_name == 'adamw':
            optimizer_class = torch.optim.AdamW
        elif optimizer_name == 'adam':
            optimizer_class = torch.optim.Adam
        else:
            raise ValueError('LMMCA currently supports --optimizer adamw or adam')
        betas = getattr(self.opt, 'optimizer_betas', (0.9, 0.99))
        if not isinstance(betas, (list, tuple)) or len(betas) != 2:
            raise ValueError('optimizer_betas must contain exactly two values')
        self.optimizer_main = optimizer_class(self._module_parameter_groups(), betas=(float(betas[0]), float(betas[1])), eps=float(getattr(self.opt, 'optimizer_eps', 1e-08)))
        self.optimizers = [self.optimizer_main]
        self.schedulers = []
        self.optimizer_main.zero_grad(set_to_none=True)
        self._apply_learning_rates()

    def _lr_values(self) -> List[float]:
        scheduler_name = str(getattr(self.opt, 'lr_scheduler', 'cosineannealinglr')).lower()
        if scheduler_name != 'cosineannealinglr':
            raise ValueError('LMMCA module-specific LR currently requires cosineannealinglr')
        current_iteration = max(0, int(getattr(self.opt, 'current_iteration', 0)))
        warmup_iterations = max(0, int(getattr(self.opt, 'warmup_iters', 0)))
        start_factor = min(1.0, max(0.0, float(self.opt.warmup_start_factor)))
        if warmup_iterations > 0 and current_iteration <= warmup_iterations:
            progress = current_iteration / float(max(warmup_iterations, 1))
            factor = start_factor + (1.0 - start_factor) * progress
            return [spec['maximum'] * factor for spec in self._lr_group_specs]
        iterations_per_epoch = max(1, int(getattr(self.opt, 'iters_per_epoch', 1)))
        epoch_progress = current_iteration / float(iterations_per_epoch)
        t_max = max(1.0, float(getattr(self.opt, 'lr_scheduler_T_max', self.opt.epochs_num)))
        cosine_t = min(max(epoch_progress, 0.0), t_max)
        cosine = 0.5 * (1.0 + math.cos(math.pi * cosine_t / t_max))
        return [spec['minimum'] + (spec['maximum'] - spec['minimum']) * cosine for spec in self._lr_group_specs]

    def _apply_learning_rates(self) -> None:
        if not hasattr(self, 'optimizer_main'):
            return
        values = self._lr_values()
        if len(values) != len(self.optimizer_main.param_groups):
            raise RuntimeError('learning-rate specification does not match optimizer groups')
        for group, value in zip(self.optimizer_main.param_groups, values):
            group['lr'] = float(value)

    def update_learning_rate(self):
        old_values = [group['lr'] for group in self.optimizer_main.param_groups]
        self._apply_learning_rates()
        if getattr(self.opt, 'lr_update_mode', 'epoch') == 'epoch':
            new_values = [group['lr'] for group in self.optimizer_main.param_groups]
            names = [spec['name'] for spec in self._lr_group_specs]
            summary = ', '.join((f'{name}:{old:.3e}->{new:.3e}' for name, old, new in zip(names, old_values, new_values)))
            logger.info(f'LMMCA learning rates {summary}')

    def set_input(self, data_dict):
        self.image_paths = data_dict['video_path']
        self.first_frame = data_dict['first_frame'].to(self.device).float()
        self.last_frame = data_dict['last_frame'].to(self.device).float()
        self._n_first_frame_values = data_dict.get('n_first_frame', None)
        self._n_last_frame_values = data_dict.get('n_last_frame', None)
        if not self.opt.is_train and 'video' in data_dict:
            video = data_dict['video'].to(self.device).float()
            if video.ndim == 5:
                video = video.unsqueeze(0)
            self.n_first_frame = self._scalar_index(data_dict['n_first_frame'])
            self.n_last_frame = self._scalar_index(data_dict['n_last_frame'])
            self.video = video[:, self.n_first_frame:self.n_last_frame + 1, 0, ...]

    @staticmethod
    def _scalar_index(value) -> int:
        if torch.is_tensor(value):
            return int(value.reshape(-1)[0].item())
        if isinstance(value, (list, tuple)):
            return int(value[0])
        return int(value)

    def _zero_losses(self):
        zero = torch.tensor(0.0, device=self.device)
        for name in self.loss_names:
            setattr(self, name, zero.clone())

    def _model_input(self) -> torch.Tensor:
        return self.net_main.make_input(self.first_frame, self.last_frame)

    def _warp_pair(self, velocity: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        displacement = self.integrator(velocity)
        inverse_displacement = self.integrator(-velocity)
        moving_warped = self.transformer(self.first_frame, displacement)
        fixed_warped = self.transformer(self.last_frame, inverse_displacement)
        return (moving_warped, fixed_warped, displacement, inverse_displacement)

    @staticmethod
    def _charbonnier_map(pred: torch.Tensor, target: torch.Tensor, eps: float=0.001) -> torch.Tensor:
        return torch.sqrt((pred - target).square() + float(eps) ** 2)

    @staticmethod
    def _lncc_loss_map(pred: torch.Tensor, target: torch.Tensor, window: int, eps: float=1e-05) -> torch.Tensor:
        window = int(window)
        if window <= 1:
            reduce_dims = tuple(range(1, pred.ndim))
            pred0 = pred - pred.mean(dim=reduce_dims, keepdim=True)
            target0 = target - target.mean(dim=reduce_dims, keepdim=True)
            corr = (pred0 * target0).mean(dim=reduce_dims, keepdim=True) / (pred0.square().mean(dim=reduce_dims, keepdim=True).sqrt() * target0.square().mean(dim=reduce_dims, keepdim=True).sqrt() + eps)
            return torch.ones_like(pred) * (1.0 - corr)
        if window % 2 == 0:
            window += 1
        pad = window // 2
        mean_p = F.avg_pool3d(pred, window, stride=1, padding=pad)
        mean_t = F.avg_pool3d(target, window, stride=1, padding=pad)
        mean_pp = F.avg_pool3d(pred * pred, window, stride=1, padding=pad)
        mean_tt = F.avg_pool3d(target * target, window, stride=1, padding=pad)
        mean_pt = F.avg_pool3d(pred * target, window, stride=1, padding=pad)
        var_p = (mean_pp - mean_p.square()).clamp_min(0.0)
        var_t = (mean_tt - mean_t.square()).clamp_min(0.0)
        cov = mean_pt - mean_p * mean_t
        corr = cov / torch.sqrt(var_p * var_t + eps)
        return 1.0 - corr

    @staticmethod
    def _weighted_mean(loss_map: torch.Tensor, weight: Optional[torch.Tensor]) -> torch.Tensor:
        if weight is None:
            return loss_map.mean()
        weight = weight.to(device=loss_map.device, dtype=loss_map.dtype)
        if weight.shape[2:] != loss_map.shape[2:]:
            weight = F.interpolate(weight, size=loss_map.shape[2:], mode='trilinear', align_corners=False)
        if weight.shape[1] == 1 and loss_map.shape[1] != 1:
            weight = weight.expand(-1, loss_map.shape[1], *weight.shape[2:])
        return (weight * loss_map).sum() / weight.sum().clamp_min(EPS)

    def _image_similarity_loss(self, pred: torch.Tensor, target: torch.Tensor, weight: Optional[torch.Tensor]=None) -> torch.Tensor:
        loss_map = pred.new_zeros(pred.shape)
        if float(self.opt.char_weight) != 0.0:
            loss_map = loss_map + float(self.opt.char_weight) * self._charbonnier_map(pred, target)
        if float(self.opt.ncc_weight) != 0.0:
            loss_map = loss_map + float(self.opt.ncc_weight) * self._lncc_loss_map(pred, target, self.opt.ncc_window)
        return self._weighted_mean(loss_map, weight)

    def _endpoint_loss(self, velocity: torch.Tensor, moving_warped: torch.Tensor, fixed_warped: torch.Tensor, weight: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        forward_image = self._image_similarity_loss(moving_warped, self.last_frame, weight)
        backward_image = self._image_similarity_loss(fixed_warped, self.first_frame, weight)
        image = forward_image + backward_image
        smooth = lmmca_velocity_smoothness(velocity)
        return (image, forward_image, backward_image, smooth)

    def _basis_ready(self) -> bool:
        return bool(self.net_basis.ready.item())

    def _projection_from_coefficient(self, coefficient: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        core = self.net_basis.project(coefficient, self.rank)
        projected_coefficient = self.net_basis.coefficient_from_core(core, self.rank)
        projected_velocity = self.codec.decode(projected_coefficient, self.first_frame.shape[2:])
        return (core, projected_velocity)

    def _core_lambda_floor(self) -> float:
        return max(float(getattr(self.opt, 'core_whitening_lambda_floor', 1e-08)), EPS)

    def _core_sqrt_lambda(self, reference: Optional[torch.Tensor]=None) -> torch.Tensor:
        eigenvalues = self.net_basis.eigenvalues[:self.rank].detach().clamp_min(self._core_lambda_floor())
        sqrt_lambda = torch.sqrt(eigenvalues)
        if reference is not None:
            sqrt_lambda = sqrt_lambda.to(device=reference.device, dtype=reference.dtype)
        else:
            sqrt_lambda = sqrt_lambda.to(self.device)
        return sqrt_lambda

    def _score_to_model_core(self, score: torch.Tensor) -> torch.Tensor:
        if not bool(getattr(self.opt, 'core_use_whitening', False)):
            return score.float()
        sqrt_lambda = self._core_sqrt_lambda(score).unsqueeze(0)
        return score.float() / sqrt_lambda

    def _model_core_to_score(self, core: torch.Tensor) -> torch.Tensor:
        if not bool(getattr(self.opt, 'core_use_whitening', False)):
            return core.float()
        sqrt_lambda = self._core_sqrt_lambda(core).unsqueeze(0)
        return core.float() * sqrt_lambda

    def _core_to_velocity(self, core: torch.Tensor, spatial_shape: Sequence[int]) -> torch.Tensor:
        score = self._model_core_to_score(core)
        coefficient = self.net_basis.coefficient_from_core(score, self.rank)
        return self.codec.decode(coefficient, spatial_shape)

    def _base_core(self, dense_features, spatial_shape: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        proxy_lowres, residual_core, feature_vector = self.net_main.core(dense_features)
        proxy_velocity = F.interpolate(proxy_lowres, size=tuple((int(v) for v in spatial_shape)), mode='trilinear', align_corners=False)
        proxy_score = self.net_basis.project(self.codec.encode(proxy_velocity), self.rank)
        proxy_core = self._score_to_model_core(proxy_score)
        return (proxy_core + residual_core, proxy_velocity, proxy_core, feature_vector)

    def _dense_projection_scale(self) -> float:
        if not self._basis_ready():
            return 0.0
        current_epoch = int(getattr(self.opt, 'current_epoch', 0))
        if self._basis_ready_epoch is None:
            self._basis_ready_epoch = current_epoch
        warmup = int(getattr(self.opt, 'dense_projection_warmup_epochs', 0))
        if warmup <= 0:
            return 1.0
        progress = max(0.0, min(1.0, (current_epoch - self._basis_ready_epoch + 1.0) / float(warmup)))
        return progress * progress * (3.0 - 2.0 * progress)

    def optimize_parameters(self):
        self._apply_learning_rates()
        self._zero_losses()
        x = self._model_input()
        dense_velocity, dense_features = self.net_main.forward_dense_for_core(x)
        self.loss_core_dense_weight_mean = dense_velocity.new_tensor(1.0)
        dense_moving, dense_fixed, dense_displacement, dense_inverse = self._warp_pair(dense_velocity)
        dense_image, dense_forward, dense_backward, dense_smooth = self._endpoint_loss(dense_velocity, dense_moving, dense_fixed)
        dense_coefficient = self.codec.encode(dense_velocity)
        self.net_basis.observe(dense_coefficient.detach(), step_scale=float(self.opt.oja_step_scale))
        basis_ready = self._basis_ready()
        projection_scale = self._dense_projection_scale()
        target_scale = 1.0
        self.dense_projection_scale = dense_velocity.new_tensor(projection_scale)
        self.core_target_scale = dense_velocity.new_tensor(target_scale)
        total = float(self.opt.dense_image_weight) * dense_image + float(self.opt.dense_smooth_weight) * dense_smooth
        projected_velocity = dense_velocity.detach()
        target_core = None
        pred_core = None
        pred_score = None
        core_feature = None
        core_velocity = dense_velocity.detach()
        core_moving = dense_moving.detach()
        core_fixed = dense_fixed.detach()
        core_displacement = dense_displacement.detach()
        core_inverse = dense_inverse.detach()
        dense_projection_loss = dense_velocity.new_zeros(())
        core_image = dense_velocity.new_zeros(())
        core_velocity_loss = dense_velocity.new_zeros(())
        core_score_loss = dense_velocity.new_zeros(())
        core_smooth = dense_velocity.new_zeros(())
        projected_velocity_detached = None
        if basis_ready:
            target_score, projected_velocity_for_dense = self._projection_from_coefficient(dense_coefficient)
            projected_velocity = projected_velocity_for_dense
            with torch.no_grad():
                target_score_detached, projected_velocity_detached = self._projection_from_coefficient(dense_coefficient.detach())
            target_core = self._score_to_model_core(target_score_detached.detach()).detach()
            pred_core, _, _, core_feature = self._predict_core_from_dense_features(dense_features, self.first_frame.shape[2:])
            pred_score = self._model_core_to_score(pred_core)
            core_velocity = self._core_to_velocity(pred_core, self.first_frame.shape[2:])
            core_moving, core_fixed, core_displacement, core_inverse = self._warp_pair(core_velocity)
            core_image_weight = self._core_image_loss_weight(dense_velocity)
            core_image, _, _, core_smooth = self._endpoint_loss(core_velocity, core_moving, core_fixed, weight=core_image_weight)
            core_velocity_loss = F.smooth_l1_loss(core_velocity, projected_velocity_detached)
            core_score_loss = F.smooth_l1_loss(pred_core, target_core)
            dense_projection_loss = F.smooth_l1_loss(dense_velocity - projected_velocity_for_dense, torch.zeros_like(dense_velocity))
            total = total + (float(self.opt.core_image_weight) * core_image + float(self.opt.core_velocity_weight) * core_velocity_loss + target_scale * float(self.opt.core_score_weight) * core_score_loss + float(self.opt.core_smooth_weight) * core_smooth + projection_scale * float(self.opt.dense_projection_weight) * dense_projection_loss)
        self.backward_loss(total)
        self.loss_main = total.detach()
        self.loss_dense_image = dense_image.detach()
        self.loss_dense_smooth = dense_smooth.detach()
        self.loss_core_image = core_image.detach()
        self.loss_core_dense_weight_mean = self.loss_core_dense_weight_mean.detach()
        self.loss_core_velocity = core_velocity_loss.detach()
        self.loss_core_score = core_score_loss.detach()
        self.loss_core_smooth = core_smooth.detach()
        self.loss_dense_projection = dense_projection_loss.detach()
        self.optimizers_step_integration()

    def _predict_core_from_dense_features(self, dense_features, spatial_shape):
        base, velocity, proxy, features = self._base_core(dense_features, spatial_shape)
        return (self.net_main.core.manifold_transform(base), velocity, proxy, features)

    @torch.no_grad()
    def forward(self):
        if not self._basis_ready():
            raise RuntimeError('Checkpoint basis is not initialized; continue training before evaluation.')
        features = self.net_main.dense.encode(self._model_input())
        core, _, _, _ = self._predict_core_from_dense_features(features, self.first_frame.shape[2:])
        velocity = self._core_to_velocity(core, self.first_frame.shape[2:])
        frames = []
        for t in torch.linspace(0, 1, self.video.shape[1], device=self.device):
            left = self.transformer(self.first_frame, self.integrator(t * velocity))
            right = self.transformer(self.last_frame, self.integrator(-(1 - t) * velocity))
            frames.append((1 - t) * left + t * right)
        self.video_pred = torch.cat(frames, dim=1)
        return self.video_pred

    def _core_image_loss_weight(self, dense_velocity: torch.Tensor) -> Optional[torch.Tensor]:
        alpha = float(getattr(self.opt, 'core_image_dense_weight_alpha', 0.0) or 0.0)
        if alpha == 0.0:
            self.loss_core_dense_weight_mean = dense_velocity.new_tensor(1.0)
            return None
        gamma = max(float(getattr(self.opt, 'core_image_dense_weight_gamma', 1.0) or 1.0), EPS)
        magnitude2 = dense_velocity.detach().float().square().sum(dim=1, keepdim=True)
        weight = 1.0 + alpha * magnitude2 / (magnitude2 + gamma * gamma + EPS)
        self.loss_core_dense_weight_mean = weight.mean().detach()
        return weight.detach()
