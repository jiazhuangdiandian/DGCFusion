"""Separate VIS/IR image-depth task coupling and intermediate feature exchange."""
import torch
from torch import nn
from .net import TransformerBlock, DirectResidualBlock, Restormer_Decoder
from .modes import MODES, required_depth
from .geometry import ModalityGeometryRefinement
from .coupling import COUPLING_MODES, ProgressiveTaskCoupling
from .window_exchange import CROSS_MODAL_MODES, WindowCrossModalExchange


class ModalityTaskEncoder(nn.Module):
    """One raw-image modality, progressively encoded as image and depth tasks."""
    def __init__(self, input_channels, image_channels, depth_channels, stages,
                 image_blocks, heads, refine_blocks, attention_grid, geometry):
        super().__init__()
        self.image_stem = nn.Conv2d(input_channels, image_channels, 3, padding=1)
        self.image_stages = nn.ModuleList()
        blocks = max(stages, image_blocks)
        for stage in range(stages):
            count = blocks//stages+int(stage < blocks % stages)
            layers = [TransformerBlock(image_channels, heads) for _ in range(count)]
            if stage == stages-1:
                layers.extend(DirectResidualBlock(image_channels) for _ in range(refine_blocks))
            self.image_stages.append(nn.Sequential(*layers))
        self.has_depth_task = depth_channels > 0
        if self.has_depth_task:
            # No teacher depth is concatenated into the depth-task encoder.
            self.depth_stem = nn.Sequential(nn.Conv2d(input_channels, depth_channels, 3, padding=1),
                                           nn.GELU(), nn.Conv2d(depth_channels, depth_channels, 3, padding=1))
            self.depth_stages = nn.ModuleList([nn.Sequential(
                nn.Conv2d(depth_channels, depth_channels, 3, padding=1), nn.GELU(),
                nn.Conv2d(depth_channels, depth_channels, 3, padding=1)) for _ in range(stages)])
            self.task_coupling = nn.ModuleList([ProgressiveTaskCoupling(image_channels,
                depth_channels, heads=heads, grid=attention_grid) for _ in range(stages)])
            self.geometry = ModalityGeometryRefinement(image_channels, depth_channels, **geometry)
            self.depth_head = nn.Sequential(nn.Conv2d(depth_channels, depth_channels, 3, padding=1),
                nn.GELU(), nn.Conv2d(depth_channels, 1, 1), nn.Sigmoid())

    def initial(self, image):
        return self.image_stem(image), self.depth_stem(image) if self.has_depth_task else None

    def stage(self, index, image_features, depth_features, depth, appearance,
              valid, use_depth, coupling_mode):
        image_features = self.image_stages[index](image_features)
        if not self.has_depth_task:
            return image_features, None, None, {}
        image_features, details = self.geometry(image_features, depth, appearance, valid,
                                                 use_depth=use_depth)
        depth_features = depth_features+self.depth_stages[index](depth_features)
        image_features, depth_features = self.task_coupling[index](
            image_features, depth_features, coupling_mode)
        return image_features, depth_features, self.depth_head(depth_features), details


class DualStreamCoupledFusionDepth(nn.Module):
    def __init__(self, dim=64, num_blocks=(4, 4), heads=(8, 8), refine_blocks=2,
                 branch_dim=32, window=5, sigma_space=2., sigma_appearance=.2,
                 tau_depth=.1, mode='dual', coupling_blocks=2, attention_grid=8,
                 coupling_mode='bidirectional', cross_modal_mode='geometry', cross_window=8):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'Unknown mode: {mode}')
        if coupling_mode not in COUPLING_MODES or cross_modal_mode not in CROSS_MODAL_MODES:
            raise ValueError('Unknown task or cross-modal coupling mode')
        if (dim < 4 or branch_dim < 1 or len(num_blocks) != 2 or len(heads) != 2
                or min(num_blocks) < 1 or min(heads) < 1 or refine_blocks < 0
                or coupling_blocks < 2 or attention_grid < 1 or cross_window < 1):
            raise ValueError('Invalid architecture dimensions; at least two coupling stages are required')
        self.mode, self.coupling_mode = mode, coupling_mode
        self.cross_modal_mode, self.stages = cross_modal_mode, int(coupling_blocks)
        self.has_depth_task = mode != 'direct'
        self.image_channels = max(2, dim//2)
        self.depth_channels = max(1, branch_dim//2) if self.has_depth_task else 0
        geometry = dict(window=window, sigma_space=sigma_space,
                        sigma_appearance=sigma_appearance, tau_depth=tau_depth)
        encoder = dict(image_channels=self.image_channels, depth_channels=self.depth_channels,
            stages=self.stages, image_blocks=num_blocks[0], heads=heads[0],
            refine_blocks=refine_blocks, attention_grid=attention_grid, geometry=geometry)
        self.vis_encoder = ModalityTaskEncoder(3, **encoder)
        self.ir_encoder = ModalityTaskEncoder(1, **encoder)
        self.cross_exchange = nn.ModuleList([WindowCrossModalExchange(self.image_channels,
            self.depth_channels, heads[0], cross_window) for _ in range(self.stages-1)])
        self.fusion_projection = nn.Sequential(nn.Conv2d(2*self.image_channels, dim, 1),
            nn.GELU(), nn.Conv2d(dim, dim, 3, padding=1))
        self.DIDF_Decoder = Restormer_Decoder(dim=dim, num_blocks=num_blocks, heads=heads)

    def _depth_input(self, name, depth, mask, ir, needed):
        if name not in needed:
            return torch.zeros_like(ir), torch.zeros_like(ir, dtype=torch.bool)
        if depth is None or mask is None or depth.shape != ir.shape or mask.shape != ir.shape:
            raise ValueError(f'{name} depth/mask matching the image grid is required in {self.mode} mode')
        mask = mask.detach().bool() & torch.isfinite(depth)
        depth = torch.where(mask, torch.nan_to_num(depth.detach()), 0.).float().clamp(0, 1)
        return depth, mask

    def forward(self, vis, ir, depth_vis=None, depth_ir=None,
                valid_vis=None, valid_ir=None, return_aux=False):
        if vis.ndim != 4 or vis.shape[1] != 3 or ir.shape != vis[:, :1].shape:
            raise ValueError('Expected aligned Bx3xHxW VIS and Bx1xHxW IR')
        if min(vis.shape[-2:]) < 2:
            raise ValueError('Spatial dimensions must be >=2')
        needed = required_depth(self.mode)
        dv, mv = self._depth_input('vis', depth_vis, valid_vis, ir, needed)
        di, mi = self._depth_input('ir', depth_ir, valid_ir, ir, needed)
        fv, gv = self.vis_encoder.initial(vis)
        fi, gi = self.ir_encoder.initial(ir)
        av = .299*vis[:, :1]+.587*vis[:, 1:2]+.114*vis[:, 2:3]
        pv, pi = [], []
        guidance_vis, guidance_ir = dv, di
        depth_to_image = self.coupling_mode in ('bidirectional', 'depth_to_fusion')
        # Geometry-aware Q/K would otherwise provide an alternate G->F path
        # when the explicit task direction has been ablated.
        exchange_mode = self.cross_modal_mode
        if not depth_to_image and exchange_mode == 'geometry':
            exchange_mode = 'image_only'
        if not self.has_depth_task and exchange_mode == 'geometry':
            exchange_mode = 'image_only'
        aux = dict(valid_vis=mv, valid_ir=mi)
        for index in range(self.stages):
            fv, gv, prediction_vis, details_vis = self.vis_encoder.stage(index,
                fv, gv, guidance_vis, av, mv, 'vis' in needed, self.coupling_mode)
            fi, gi, prediction_ir, details_ir = self.ir_encoder.stage(index,
                fi, gi, guidance_ir, ir, mi, 'ir' in needed, self.coupling_mode)
            if self.has_depth_task:
                pv.append(prediction_vis)
                pi.append(prediction_ir)
                guidance_vis = prediction_vis if depth_to_image and 'vis' in needed else dv
                guidance_ir = prediction_ir if depth_to_image and 'ir' in needed else di
            if index < self.stages-1:
                fv, fi = self.cross_exchange[index](fv, fi, gv, gi, exchange_mode)
        if self.has_depth_task:
            # Final task outputs also participate in the image path. On modes
            # with no teacher geometry, this is appearance-only aggregation.
            fv, details_vis = self.vis_encoder.geometry(fv, guidance_vis, av, mv,
                                                        use_depth='vis' in needed)
            fi, details_ir = self.ir_encoder.geometry(fi, guidance_ir, ir, mi,
                                                       use_depth='ir' in needed)
            aux.update(depth_pred_vis=pv[-1], depth_pred_ir=pi[-1],
                       depth_predictions_vis=tuple(pv), depth_predictions_ir=tuple(pi),
                       depth_task_features_vis=gv, depth_task_features_ir=gi,
                       geometry_delta_vis=details_vis['geometry_delta'],
                       geometry_delta_ir=details_ir['geometry_delta'],
                       depth_boundary_vis=details_vis['depth_boundary'],
                       depth_boundary_ir=details_ir['depth_boundary'])
        features = self.fusion_projection(torch.cat((fv, fi), dim=1))
        aux.update(image_task_features_vis=fv, image_task_features_ir=fi)
        fused, _ = self.DIDF_Decoder(None, features)
        return (fused, features, aux) if return_aux else (fused, features)


CoupledFusionDepth = DualStreamCoupledFusionDepth
FusedDepthGuidedFusion = DualStreamCoupledFusionDepth


def build_model(settings):
    return DualStreamCoupledFusionDepth(**settings)
