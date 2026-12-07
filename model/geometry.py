"""Modality-local geometric assessment and residual feature organization."""
import torch
from torch import nn
import torch.nn.functional as F


def shifted(x, dy, dx, radius):
    h, w = x.shape[-2:]
    padded = F.pad(x, (radius,) * 4)
    return padded[..., radius + dy:radius + dy + h,
                  radius + dx:radius + dx + w]


class DepthAssessment(nn.Module):
    """Local affinities from this modality's depth and image appearance.

    The first stage uses frozen source pseudo-depth. Subsequent/final stages
    may use that modality's predicted depth. Affinity measures similarity, not
    whether a predicted geometry is physically true. Invalid pairs retain only
    spatial/appearance aggregation. No quality gate or usage floor is imposed.
    """
    def __init__(self, window=5, sigma_space=2., sigma_appearance=.2, tau_depth=.1):
        super().__init__()
        if window < 1 or window % 2 != 1:
            raise ValueError('window must be a positive odd integer')
        if min(sigma_space, sigma_appearance, tau_depth) <= 0:
            raise ValueError('Geometry scales must be positive')
        self.radius = window//2
        self.sigma_space = float(sigma_space)
        self.sigma_appearance = float(sigma_appearance)
        self.tau_depth = float(tau_depth)

    def forward(self, values, depth, appearance, valid, use_depth=True):
        valid = valid.bool() & torch.isfinite(depth)
        depth = torch.where(valid, torch.nan_to_num(depth), 0.)
        appearance = appearance.detach()
        numerator = torch.zeros_like(values)
        denominator = torch.zeros_like(depth)
        boundary = torch.zeros_like(depth)
        boundary_count = torch.zeros_like(depth)
        inside = torch.ones_like(depth)
        r = self.radius
        for dy in range(-r, r+1):
            for dx in range(-r, r+1):
                exists = shifted(inside, dy, dx, r)
                delta_a = appearance-shifted(appearance, dy, dx, r)
                distance = ((dy*dy+dx*dx)/(2*self.sigma_space**2)
                            + delta_a.square().mean(dim=1, keepdim=True)
                            /(2*self.sigma_appearance**2))
                if use_depth:
                    pair_valid = valid & shifted(valid, dy, dx, r)
                    delta_d = (depth-shifted(depth, dy, dx, r)).abs()
                    distance = distance+torch.where(pair_valid, delta_d/self.tau_depth, 0.)
                    if dy or dx:
                        boundary = boundary+delta_d*pair_valid
                        boundary_count = boundary_count+pair_valid
                weight = torch.exp(-distance)*exists
                numerator = numerator+weight*shifted(values, dy, dx, r)
                denominator = denominator+weight
        context = numerator/denominator.clamp_min(1e-8)
        boundary = boundary/boundary_count.clamp_min(1.)
        return context, boundary


class ModalityGeometryRefinement(nn.Module):
    """Depth assessment acts on a single modality's current image features."""
    def __init__(self, channels, hidden=16, **kwargs):
        super().__init__()
        self.value = nn.Conv2d(channels, hidden, 1, bias=False)
        self.assessment = DepthAssessment(**kwargs)
        self.output = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, features, depth, appearance, valid, use_depth=True):
        values = self.value(features)
        context, boundary = self.assessment(values, depth, appearance, valid, use_depth)
        correction = self.output(context-values)
        return features+correction, dict(geometry_delta=correction, depth_boundary=boundary)
