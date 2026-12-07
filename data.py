"""Strict pairing and synchronized transformations of images and TWO depth maps."""
import hashlib
import json
import random
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from common import sha256
from model.modes import required_depth

EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
NORMALIZATION = 'full_image_valid_p02_p98_v1'


def index_images(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    index = {}
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix.lower() in EXTS:
            key = p.relative_to(root).with_suffix('').as_posix()
            if key in index:
                raise ValueError(f'Duplicate image ID {key} in {root}')
            index[key] = p
    return index


def paired_records(vis_dir, ir_dir, manifest=None):
    vis, ir = index_images(vis_dir), index_images(ir_dir)
    if set(vis) != set(ir):
        raise ValueError(f'Unpaired images: VIS-only={sorted(set(vis)-set(ir))[:5]}, '
                         f'IR-only={sorted(set(ir)-set(vis))[:5]}')
    names = sorted(vis)
    if manifest:
        names = [s.strip().replace('\\', '/') for s in
                 Path(manifest).read_text(encoding='utf-8-sig').splitlines()
                 if s.strip() and not s.lstrip().startswith('#')]
        if len(names) != len(set(names)):
            raise ValueError(f'Duplicate IDs in {manifest}')
        for name in names:
            if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts or name not in vis:
                raise ValueError(f'Unknown or unsafe sample ID: {name}')
    if not names:
        raise ValueError('No paired images selected')
    return [dict(name=n, vis=vis[n], ir=ir[n]) for n in names]


def read_pair(record):
    with Image.open(record['vis']) as im:
        vis = np.asarray(im.convert('RGB'), dtype=np.float32).copy() / 255.
    with Image.open(record['ir']) as im:
        if im.mode in ('I', 'F') or im.mode.startswith('I;16'):
            raise ValueError('Convert raw high-bit-depth IR to 8-bit using a fixed preprocessing rule first')
        ir = np.asarray(im.convert('L'), dtype=np.float32).copy() / 255.
    if vis.shape[:2] != ir.shape:
        raise ValueError(f"Unaligned dimensions: {record['name']}. Register images first.")
    return torch.from_numpy(vis).permute(2, 0, 1), torch.from_numpy(ir)[None]


def normalize_depth(raw, valid=None):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError('Depth must be a numeric HxW array')
    mask = np.isfinite(raw)
    if valid is not None:
        if np.asarray(valid).shape != raw.shape:
            raise ValueError('Depth/valid size mismatch')
        mask &= np.asarray(valid, dtype=bool)
    out = np.zeros_like(raw)
    if mask.any():
        low, high = np.percentile(raw[mask], [2, 98])
        if high - low > 1e-6:
            out[mask] = np.clip((raw[mask] - low) / (high - low), 0, 1)
        else:
            mask[:] = False
    return torch.from_numpy(out[None]), torch.from_numpy(mask[None])


def resize_sample(sample, size):
    for name in ('vis', 'ir'):
        sample[name] = F.interpolate(sample[name][None], size, mode='bilinear', align_corners=False)[0]
    for m in ('vis', 'ir'):
        d, v = sample['depth_' + m], sample['valid_' + m].float()
        den = F.interpolate(v[None], size, mode='bilinear', align_corners=False)[0]
        num = F.interpolate((d * v)[None], size, mode='bilinear', align_corners=False)[0]
        mask = den > .999
        sample['depth_' + m] = torch.where(mask, num / den.clamp_min(1e-8), 0.)
        sample['valid_' + m] = mask
    return sample


def transform_sample(sample, crop_size=None, augment=False):
    keys = ('vis', 'ir', 'depth_vis', 'depth_ir', 'valid_vis', 'valid_ir')
    if crop_size:
        h, w = sample['ir'].shape[-2:]
        if min(h, w) < crop_size:
            scale = crop_size / min(h, w)
            resize_sample(sample, (round(h * scale), round(w * scale)))
        h, w = sample['ir'].shape[-2:]
        top = random.randint(0, h-crop_size) if augment else (h-crop_size)//2
        left = random.randint(0, w-crop_size) if augment else (w-crop_size)//2
        for key in keys:
            sample[key] = sample[key][:, top:top+crop_size, left:left+crop_size]
    if augment:
        flip_x, flip_y, turns = random.random() < .5, random.random() < .5, random.randint(0, 3)
        for key in keys:
            x = sample[key]
            if flip_x:
                x = x.flip(-1)
            if flip_y:
                x = x.flip(-2)
            sample[key] = torch.rot90(x, turns, (-2, -1))
    for key in keys:
        sample[key] = sample[key].contiguous()
    return sample


class FusionDataset(Dataset):
    def __init__(self, vis_dir, ir_dir, manifest=None, cache_dir=None,
                 mode='dual', crop_size=None, augment=False):
        self.records = paired_records(vis_dir, ir_dir, manifest)
        self.crop_size, self.augment = crop_size, augment
        self.required = required_depth(mode)
        self.cache = Path(cache_dir) if cache_dir else None
        self.depth_metadata = None
        if self.required:
            if self.cache is None or not (self.cache / 'metadata.json').is_file():
                raise FileNotFoundError('Run scripts/prepare_depth.py and pass --cache-dir')
            self.depth_metadata = json.loads((self.cache / 'metadata.json').read_text(encoding='utf-8'))
            if self.depth_metadata.get('normalization') != NORMALIZATION:
                raise ValueError('Incompatible depth normalization metadata')
        self.content_ids = set()
        signatures = []
        for rec in self.records:
            rec['hashes'] = {m: sha256(rec[m]) for m in ('vis', 'ir')}
            content_id = (rec['hashes']['vis'], rec['hashes']['ir'])
            self.content_ids.add(content_id)
            signatures.append((rec['name'], *content_id))
            for m in self.required:
                file = self.cache / m / (rec['name'] + '.npz')
                if not file.is_file():
                    raise FileNotFoundError(file)
                with np.load(file, allow_pickle=False) as z:
                    if str(z['source_sha256'].item()) != rec['hashes'][m]:
                        raise ValueError(f'Stale depth cache: {file}')
                    expected = self.depth_metadata['teacher']['weights_sha256']
                    if str(z['weights_sha256'].item()) != expected:
                        raise ValueError(f'Wrong teacher checkpoint in {file}')
        self.fingerprint = hashlib.sha256(json.dumps(signatures).encode()).hexdigest()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        vis, ir = read_pair(rec)
        sample = dict(vis=vis, ir=ir, name=rec['name'])
        for m in ('vis', 'ir'):
            if m in self.required:
                with np.load(self.cache / m / (rec['name'] + '.npz'), allow_pickle=False) as z:
                    d, v = normalize_depth(z['depth_raw'], z['valid'])
                if d.shape != ir.shape:
                    raise ValueError(f"Depth dimensions mismatch: {rec['name']}/{m}")
            else:
                d, v = torch.zeros_like(ir), torch.ones_like(ir, dtype=torch.bool)
            sample['depth_' + m], sample['valid_' + m] = d, v
        return transform_sample(sample, self.crop_size, self.augment)


def model_inputs(batch, device):
    return {k: batch[k].to(device, non_blocking=True) for k in
            ('vis', 'ir', 'depth_vis', 'depth_ir', 'valid_vis', 'valid_ir')}
