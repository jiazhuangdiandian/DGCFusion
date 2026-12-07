"""Frozen official Depth Anything V2, used independently on VIS and IR."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import sha256

OFFICIAL_REVISION = 'a561b849ebae10a6f5ef49e26c83cbbcd36c71bf'
PREPROCESS_VERSION = 'rgb_float01_official_resize_normalize_v1'
MODEL_CONFIGS = {
    'vits': dict(features=64, out_channels=[48, 96, 192, 384]),
    'vitb': dict(features=128, out_channels=[96, 192, 384, 768]),
    'vitl': dict(features=256, out_channels=[256, 512, 1024, 1024]),
}


def teacher_metadata(weights, encoder='vits', input_size=518):
    """Validate identity without loading the network (for cache reuse)."""
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f'{weights}: check DEPTH_WEIGHTS in config.py')
    if encoder not in MODEL_CONFIGS or input_size < 14:
        raise ValueError('Invalid depth encoder or input size')
    return dict(model='DepthAnythingV2', encoder=encoder,
                weights_sha256=sha256(weights), input_size=input_size,
                source_revision=OFFICIAL_REVISION, preprocess=PREPROCESS_VERSION)


class FrozenDepthEstimator(nn.Module):
    def __init__(self, weights, encoder='vits', input_size=518, device='cpu'):
        super().__init__()
        from third_party.depth_anything_v2.dpt import DepthAnythingV2
        from third_party.depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet
        import cv2
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f'{weights}: run python scripts/download_depth.py')
        if encoder not in MODEL_CONFIGS or input_size < 14:
            raise ValueError('Invalid depth encoder or input size')
        self.model = DepthAnythingV2(encoder=encoder, **MODEL_CONFIGS[encoder])
        self.model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        self.model.requires_grad_(False)
        self.to(device)
        self.train(False)
        self.transforms = [Resize(input_size, input_size, resize_target=False,
                                  keep_aspect_ratio=True, ensure_multiple_of=14,
                                  resize_method='lower_bound',
                                  image_interpolation_method=cv2.INTER_CUBIC),
                           NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225]),
                           PrepareForNet()]
        self.metadata = teacher_metadata(weights, encoder, input_size)

    def train(self, mode=True):
        # Even enclosing_module.train() must not unfreeze the teacher's behavior.
        return super().train(False)

    @torch.no_grad()
    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('Depth estimator expects Bx3xHxW RGB float [0,1]')
        if not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError('Invalid depth estimator input range')
        h, w = rgb.shape[-2:]
        results = []
        device = next(self.model.parameters()).device
        for item in rgb.detach().cpu():
            sample = {'image': item.permute(1, 2, 0).numpy().astype(np.float32)}
            for transform in self.transforms:
                sample = transform(sample)
            image = torch.from_numpy(sample['image']).unsqueeze(0).to(device)
            raw = self.model(image)
            raw = F.interpolate(raw[:, None], (h, w), mode='bilinear', align_corners=True)
            results.append(raw.float().cpu())
        return torch.cat(results, dim=0)

    @torch.no_grad()
    def predict_pair(self, vis, ir):
        if ir.shape != vis[:, :1].shape:
            raise ValueError('VIS/IR must be aligned and have identical sizes')
        return self(vis), self(ir.repeat(1, 3, 1, 1))
