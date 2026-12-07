"""Synthetic fixtures verify software plumbing, never fusion/depth quality."""
from pathlib import Path
import numpy as np
from PIL import Image
from common import sha256, write_json
from data import NORMALIZATION


def create_fixture(root, fake_cache=True):
    root = Path(root)
    for name in ('train/vi', 'train/ir', 'test/vi', 'test/ir', 'cache'):
        (root / name).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12)
    for idx in range(4):
        split = 'train' if idx < 3 else 'test'
        rgb = rng.integers(0, 256, (24, 28, 3), dtype=np.uint8)
        ir = rng.integers(0, 256, (24, 28), dtype=np.uint8)
        Image.fromarray(rgb).save(root / split / 'vi' / f'{idx}.png')
        Image.fromarray(ir).save(root / split / 'ir' / f'{idx}.png')
        if fake_cache:
            for mod, folder in [('vis', 'vi'), ('ir', 'ir')]:
                directory = root / 'cache' / mod
                directory.mkdir(exist_ok=True)
                raw = rng.random((24, 28), dtype=np.float32)
                np.savez_compressed(directory / f'{idx}.npz', depth_raw=raw,
                                    valid=np.ones_like(raw, dtype=bool),
                                    source_sha256=np.array(sha256(root / split / folder / f'{idx}.png')),
                                    weights_sha256=np.array('synthetic-test-only'))
    if fake_cache:
        write_json(root / 'cache' / 'metadata.json', dict(format_version=1,
                   teacher=dict(weights_sha256='synthetic-test-only'), normalization=NORMALIZATION))
    return root
