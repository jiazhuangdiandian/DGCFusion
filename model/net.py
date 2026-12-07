from __future__ import annotations

import numbers
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(torch.Size(normalized_shape)))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        shape = torch.Size(normalized_shape)
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, layernorm_type='WithBias'):
        super().__init__()
        self.body = BiasFree_LayerNorm(dim) if layernorm_type == 'BiasFree' else WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2, bias=False):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1,
                                groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, bias=False):
        super().__init__()
        heads = min(num_heads, dim)
        while dim % heads != 0 and heads > 1:
            heads -= 1
        self.num_heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, padding=1,
                                    groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        d = c // self.num_heads
        q = F.normalize(q.view(b, self.num_heads, d, h * w), dim=-1)
        k = F.normalize(k.view(b, self.num_heads, d, h * w), dim=-1)
        v = v.view(b, self.num_heads, d, h * w)
        attn = (q @ k.transpose(-2, -1)) * self.temperature.unsqueeze(0)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).view(b, c, h, w)
        return self.project_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=8, ffn_expansion_factor=2,
                 bias=False, LayerNorm_type='WithBias'):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=4, embed_dim=64, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, 3, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class DirectResidualBlock(nn.Module):
    """Stage-2 refinement block with no Stage-1-conditioned affine modulation.

    The convolutional refinement path is retained from the original Stage-2
    prior-refine path, but its normalization is permanently identity-affine.
    Thus no Stage-1 feature, prior, confidence, or explainability signal can
    enter the forward path.
    """
    def __init__(self, features: int):
        super().__init__()
        self.pad1 = nn.ReflectionPad2d(1)
        self.conv1 = nn.Conv2d(features, features, 3)
        self.act = nn.PReLU()
        self.pad2 = nn.ReflectionPad2d(1)
        self.conv2 = nn.Conv2d(features, features, 3)
        nn.init.zeros_(self.conv2.weight)
        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)

    @staticmethod
    def _instance_norm(x: torch.Tensor):
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + 1e-5)

    def forward(self, x):
        y = self.conv1(self.pad1(x))
        y = self.act(self._instance_norm(y))
        y = self.conv2(self.pad2(y))
        y = self._instance_norm(y)
        return x + y


class Restormer_Encoder(nn.Module):
    """Direct Stage-2 fusion encoder for the w/o Stage-1 ablation.

    Input path:
        VIS RGB (3ch) + IR gray (1ch) -> concat(4ch) -> patch embed
        -> Restormer encoder -> direct residual refinement.

    There is no predictor, Shared/Unique decomposition, prior adapter,
    Cross-Attention prompt, confidence map, or global prior modulation.
    """
    def __init__(self, inp_channels=4, dim=64, num_blocks=(4, 4), heads=(8, 8),
                 ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias',
                 refine_blocks=2):
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim, bias)
        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type)
            for _ in range(num_blocks[0])
        ])
        self.direct_refine = nn.Sequential(*[
            DirectResidualBlock(dim) for _ in range(refine_blocks)
        ])

    def forward(self, data_VIS, data_IR):
        source = torch.cat([data_VIS, data_IR[:, :1]], dim=1)
        base = self.encoder_level1(self.patch_embed(source))
        fused_feature = self.direct_refine(base)
        return base, fused_feature


class Restormer_Decoder(nn.Module):
    def __init__(self, inp_channels=1, out_channels=1, dim=64,
                 num_blocks=(4, 4), heads=(8, 8), ffn_expansion_factor=1,
                 bias=False, LayerNorm_type='WithBias'):
        super().__init__()
        del inp_channels
        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(dim, heads[1], ffn_expansion_factor, bias, LayerNorm_type)
            for _ in range(num_blocks[1])
        ])
        self.output = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1, bias=bias),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim // 2, out_channels, 3, padding=1, bias=bias),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, inp_img, feature):
        del inp_img
        x = self.encoder_level2(feature)
        return self.sigmoid(self.output(x)), feature
