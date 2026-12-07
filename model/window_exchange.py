"""Parallel local cross-modal attention with image-only value features.

Queries/keys can combine image and depth-task features. Values always come from
the other modality's image stream. Padding is masked before attention and then
cropped after window reconstruction. No depth map is fused in this module.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .coupling import _heads


CROSS_MODAL_MODES = ('geometry', 'image_only', 'none')


class WindowCrossAttention(nn.Module):
    def __init__(self, image_channels, depth_channels, heads=8, window_size=8):
        super().__init__()
        if image_channels < 1 or depth_channels < 0 or heads < 1 or window_size < 1:
            raise ValueError('Invalid window attention dimensions')
        self.window_size = int(window_size)
        self.heads = _heads(image_channels, heads)
        descriptor_channels = image_channels+depth_channels
        self.descriptor_norm = nn.LayerNorm(descriptor_channels)
        self.value_norm = nn.LayerNorm(image_channels, elementwise_affine=False)
        self.query = nn.Linear(descriptor_channels, image_channels, bias=False)
        self.key = nn.Linear(descriptor_channels, image_channels, bias=False)
        self.value = nn.Linear(image_channels, image_channels, bias=False)
        self.output = nn.Linear(image_channels, image_channels, bias=False)

    def _partition(self, feature):
        b, c, h, w = feature.shape
        size = self.window_size
        ph, pw = math.ceil(h/size)*size, math.ceil(w/size)*size
        padded = F.pad(feature, (0, pw-w, 0, ph-h))
        tokens = padded.reshape(b, c, ph//size, size, pw//size, size)
        tokens = tokens.permute(0, 2, 4, 3, 5, 1).reshape(-1, size*size, c)
        return tokens, (b, h, w, ph, pw)

    def _restore(self, tokens, metadata):
        b, h, w, ph, pw = metadata
        size, c = self.window_size, tokens.shape[-1]
        feature = tokens.reshape(b, ph//size, pw//size, size, size, c)
        feature = feature.permute(0, 5, 1, 3, 2, 4).reshape(b, c, ph, pw)
        return feature[..., :h, :w]

    def _attend(self, query_tokens, key_tokens, value_tokens, key_valid):
        """key_valid is Bwindows x tokens; True means real, non-padding."""
        q = self.query(self.descriptor_norm(query_tokens))
        k = self.key(self.descriptor_norm(key_tokens))
        v = self.value(self.value_norm(value_tokens))
        b, length, channels = q.shape
        width = channels//self.heads
        q = q.reshape(b, length, self.heads, width).transpose(1, 2)
        k = k.reshape(b, length, self.heads, width).transpose(1, 2)
        v = v.reshape(b, length, self.heads, width).transpose(1, 2)
        update = F.scaled_dot_product_attention(q, k, v,
                    attn_mask=key_valid[:, None, None, :], dropout_p=0.)
        update = update.transpose(1, 2).reshape(b, length, channels)
        return self.output(update)

    def forward(self, query_descriptor, context_descriptor, context_features):
        if (query_descriptor.shape != context_descriptor.shape
                or query_descriptor.shape[0] != context_features.shape[0]
                or query_descriptor.shape[-2:] != context_features.shape[-2:]):
            raise ValueError('Window attention requires aligned feature grids')
        q, metadata = self._partition(query_descriptor)
        k, _ = self._partition(context_descriptor)
        v, _ = self._partition(context_features)
        valid, _ = self._partition(torch.ones_like(context_features[:, :1], dtype=torch.bool))
        update = self._attend(q, k, v, valid[..., 0])
        return self._restore(update, metadata)


class WindowCrossModalExchange(nn.Module):
    def __init__(self, image_channels, depth_channels=0, heads=8, window_size=8):
        super().__init__()
        self.to_vis = WindowCrossAttention(image_channels, depth_channels, heads, window_size)
        self.to_ir = WindowCrossAttention(image_channels, depth_channels, heads, window_size)

    def forward(self, vis_features, ir_features, vis_depth_features=None,
                ir_depth_features=None, mode='geometry'):
        if mode not in CROSS_MODAL_MODES:
            raise ValueError(f'Unknown cross-modal mode: {mode}')
        if mode == 'none':
            return vis_features, ir_features
        if vis_depth_features is None:
            vis_descriptor, ir_descriptor = vis_features, ir_features
        else:
            if mode == 'image_only':
                vis_depth_features = torch.zeros_like(vis_depth_features)
                ir_depth_features = torch.zeros_like(ir_depth_features)
            vis_descriptor = torch.cat((vis_features, vis_depth_features), dim=1)
            ir_descriptor = torch.cat((ir_features, ir_depth_features), dim=1)
        # Both directions read the same pre-exchange features. An updated VIS
        # feature must not become the source of the parallel IR update.
        vis_update = self.to_vis(vis_descriptor, ir_descriptor, ir_features)
        ir_update = self.to_ir(ir_descriptor, vis_descriptor, vis_features)
        return vis_features+vis_update, ir_features+ir_update
