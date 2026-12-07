from __future__ import annotations

import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def RGB2YCrCb(rgb_image):
    R, G, B = rgb_image[:, 0:1], rgb_image[:, 1:2], rgb_image[:, 2:3]
    Y = (0.299 * R + 0.587 * G + 0.114 * B).clamp(0, 1)
    Cr = ((R - Y) * 0.713 + 0.5).clamp(0, 1).detach()
    Cb = ((B - Y) * 0.564 + 0.5).clamp(0, 1).detach()
    return Y, Cb, Cr


def YCbCr2RGB(Y, Cb, Cr):
    ycrcb = torch.cat([Y, Cr, Cb], dim=1)
    B, C, H, W = ycrcb.shape
    flat = ycrcb.permute(0, 2, 3, 1).reshape(-1, 3)
    mat = torch.tensor([[1.0, 1.0, 1.0], [1.403, -0.714, 0.0],
                        [0.0, -0.344, 1.773]], device=Y.device, dtype=Y.dtype)
    bias = torch.tensor([0.0, -0.5, -0.5], device=Y.device, dtype=Y.dtype)
    out = (flat + bias).mm(mat).reshape(B, H, W, C).permute(0, 3, 1, 2)
    return out.clamp(0, 1)


def create_lr_scheduler(optimizer, num_step: int, epochs: int, warmup=True,
                        warmup_epochs=1, warmup_factor=1e-3):
    assert num_step > 0 and epochs > 0
    if not warmup:
        warmup_epochs = 0
    def f(x):
        if warmup and x <= warmup_epochs * num_step:
            alpha = float(x) / max(warmup_epochs * num_step, 1)
            return warmup_factor * (1 - alpha) + alpha
        denom = max((epochs - warmup_epochs) * num_step, 1)
        return max(0.0, 1 - (x - warmup_epochs * num_step) / denom) ** 0.9
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)


def gaussian(window_size, sigma):
    x = torch.arange(window_size).float()
    g = torch.exp(-((x - window_size // 2) ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def create_window(window_size, channel=1):
    g = gaussian(window_size, 1.5).unsqueeze(1)
    w = g.mm(g.t()).float().unsqueeze(0).unsqueeze(0)
    return w.expand(channel, 1, window_size, window_size).contiguous()


def ssim(img1, img2, window_size=24, window=None, size_average=True, val_range=None):
    if val_range is None:
        max_val = 255 if torch.max(img1) > 128 else 1
        min_val = -1 if torch.min(img1) < -0.5 else 0
        L = max_val - min_val
    else:
        L = val_range
    channel = img1.shape[1]
    if window is None:
        real_size = min(window_size, img1.shape[-2], img1.shape[-1])
        window = create_window(real_size, channel).to(img1.device, img1.dtype)
    mu1 = F.conv2d(img1, window, groups=channel)
    mu2 = F.conv2d(img2, window, groups=channel)
    mu1_sq, mu2_sq, mu12 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    s1 = F.conv2d(img1 * img1, window, groups=channel) - mu1_sq
    s2 = F.conv2d(img2 * img2, window, groups=channel) - mu2_sq
    s12 = F.conv2d(img1 * img2, window, groups=channel) - mu12
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    value = ((2 * mu12 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2) + 1e-8)
    return value.mean() if size_average else value.mean((1, 2, 3))


class L_SSIM(nn.Module):
    def __init__(self, window_size=48):
        super().__init__()
        self.window_size = window_size
    def forward(self, img1, img2):
        return 1.0 - ssim(img1, img2, window_size=self.window_size)


class GradientMaxLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])[None, None]
        sy = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])[None, None]
        self.register_buffer('sobel_x', sx)
        self.register_buffer('sobel_y', sy)
    def gradient(self, image):
        if image.shape[1] != 1:
            image = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        image = F.pad(image, (1, 1, 1, 1), mode='replicate')
        return (F.conv2d(image, self.sobel_x).abs(), F.conv2d(image, self.sobel_y).abs())
    def forward(self, a, b, fused):
        ax, ay = self.gradient(a); bx, by = self.gradient(b); fx, fy = self.gradient(fused)
        return F.l1_loss(fx, torch.maximum(ax, bx)) + F.l1_loss(fy, torch.maximum(ay, by))


class fusion_loss(nn.Module):
    """Original PhyFusion image fusion objective without the removed TeV term."""
    def __init__(self):
        super().__init__()
        self.ssim_loss = L_SSIM(48)
        self.grad_loss = GradientMaxLoss()
    def forward(self, image_visible_y, image_infrared, image_fused):
        loss_ssim = self.ssim_loss(image_visible_y, image_fused) + self.ssim_loss(image_infrared, image_fused)
        loss_grad = self.grad_loss(image_visible_y, image_infrared, image_fused)
        loss_int = torch.mean((image_fused - image_visible_y) ** 2) + \
                   torch.mean((image_fused < image_infrared) * (image_fused - image_infrared).abs())
        return loss_ssim, loss_grad, loss_int


def charbonnier_loss(pred, target, eps=1e-3):
    return torch.sqrt((pred - target).pow(2) + eps * eps).mean()


def cosine_feature_loss(pred, target):
    p = F.normalize(pred, dim=1, eps=1e-6)
    t = F.normalize(target, dim=1, eps=1e-6)
    return (1.0 - (p * t).sum(1)).mean()


class SobelMagnitude(nn.Module):
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])[None, None]
        sy = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])[None, None]
        self.register_buffer('sx', sx); self.register_buffer('sy', sy)
    def forward(self, x):
        gx = F.conv2d(x, self.sx, padding=1); gy = F.conv2d(x, self.sy, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)
