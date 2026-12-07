"""Pooled attention adaptation of progressive fusion/depth feature interaction.

The interaction order follows self/cross/self/cross task updates. Attention runs
on at most grid x grid adaptive-average-pooled tokens; residual updates are
bilinearly returned to the original feature grid. This is not MRFS PC-Att.
"""
from torch import nn
import torch.nn.functional as F


COUPLING_MODES = ('bidirectional', 'depth_to_fusion', 'fusion_to_depth', 'none')


def _heads(channels, preferred):
    preferred = min(channels, preferred)
    while preferred > 1 and channels % preferred:
        preferred -= 1
    return preferred


class PooledAttentionUpdate(nn.Module):
    """A residual self/cross update using a bounded number of spatial tokens."""
    def __init__(self, channels, context_channels=None, heads=8, grid=8):
        super().__init__()
        if channels < 1 or heads < 1 or grid < 1:
            raise ValueError('Attention dimensions and grid must be positive')
        context_channels = context_channels or channels
        self.grid = int(grid)
        self.query_norm = nn.LayerNorm(channels)
        self.context_norm = nn.LayerNorm(context_channels)
        self.attention = nn.MultiheadAttention(channels, _heads(channels, heads),
            kdim=context_channels, vdim=context_channels, batch_first=True)
        self.feed_norm = nn.LayerNorm(channels)
        self.feed_forward = nn.Sequential(nn.Linear(channels, 2*channels),
                                         nn.GELU(), nn.Linear(2*channels, channels))

    def _tokens(self, feature):
        size = tuple(min(self.grid, n) for n in feature.shape[-2:])
        tokens = F.adaptive_avg_pool2d(feature, size).flatten(2).transpose(1, 2)
        return tokens, size

    def forward(self, feature, context=None):
        query, size = self._tokens(feature)
        context, _ = self._tokens(feature if context is None else context)
        q, kv = self.query_norm(query), self.context_norm(context)
        update = self.attention(q, kv, kv, need_weights=False)[0]
        update = update + self.feed_forward(self.feed_norm(query + update))
        update = update.transpose(1, 2).reshape(feature.shape[0], feature.shape[1], *size)
        update = F.interpolate(update, feature.shape[-2:], mode='bilinear', align_corners=False)
        return feature + update


class ProgressiveTaskCoupling(nn.Module):
    """Fusion self -> fusion-to-depth -> depth self -> depth-to-fusion."""
    def __init__(self, image_channels, depth_channels, heads=8, grid=8):
        super().__init__()
        self.image_self = PooledAttentionUpdate(image_channels, heads=heads, grid=grid)
        self.fusion_to_depth = PooledAttentionUpdate(depth_channels, image_channels,
                                                    heads=heads, grid=grid)
        self.depth_self = PooledAttentionUpdate(depth_channels, heads=heads, grid=grid)
        self.depth_to_fusion = PooledAttentionUpdate(image_channels, depth_channels,
                                                    heads=heads, grid=grid)

    def forward(self, image_features, depth_features, mode='bidirectional'):
        if mode not in COUPLING_MODES:
            raise ValueError(f'Unknown coupling mode: {mode}')
        image_features = self.image_self(image_features)
        if mode in ('bidirectional', 'fusion_to_depth'):
            depth_features = self.fusion_to_depth(depth_features, image_features)
        depth_features = self.depth_self(depth_features)
        if mode in ('bidirectional', 'depth_to_fusion'):
            image_features = self.depth_to_fusion(image_features, depth_features)
        return image_features, depth_features
