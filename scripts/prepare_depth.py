"""Create missing/stale depth predictions and reuse matching cached files."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from tqdm import tqdm
import config
from common import resolve_device, sha256, write_json
from data import paired_records, read_pair, normalize_depth, NORMALIZATION
from depth_estimator import FrozenDepthEstimator, teacher_metadata


def cache_matches(path, source_hash, weight_hash, shape):
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            return (str(z['source_sha256'].item()) == source_hash
                    and str(z['weights_sha256'].item()) == weight_hash
                    and z['depth_raw'].shape == tuple(shape)
                    and z['valid'].shape == tuple(shape)
                    and z['depth_raw'].dtype == np.float32)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return False


def prepare(args, required=('vis', 'ir'), allow_updates=True):
    torch.set_num_threads(args.cpu_threads)
    vis_dir, ir_dir = config.resolve_path(args.vis_dir), config.resolve_path(args.ir_dir)
    records = paired_records(vis_dir, ir_dir, config.resolve_path(args.list))
    cache, weights = config.resolve_path(args.cache_dir), config.resolve_path(args.weights)
    if cache is None:
        raise ValueError('Set TRAIN_CACHE_DIR in config.py')
    metadata = dict(format_version=1, teacher=teacher_metadata(weights, args.encoder, args.input_size),
                    normalization=NORMALIZATION)
    metadata_file = cache / 'metadata.json'
    if metadata_file.exists():
        existing = json.loads(metadata_file.read_text(encoding='utf-8'))
        if existing != metadata:
            raise ValueError('Cache teacher settings differ: choose a new TRAIN_CACHE_DIR')
    elif not allow_updates:
        raise ValueError('Depth cache metadata is missing while resuming')
    pending, reused = [], 0
    for rec in tqdm(records, desc='Checking depth cache'):
        vis, ir = read_pair(rec)
        hashes = {m: sha256(rec[m]) for m in required}
        missing = [m for m in required if not cache_matches(
            cache / m / (rec['name'] + '.npz'), hashes[m],
            metadata['teacher']['weights_sha256'], ir.shape[-2:])]
        reused += len(required) - len(missing)
        if missing:
            pending.append((rec, hashes, missing))
    if pending and not allow_updates:
        raise ValueError('Depth cache is incomplete or stale while resuming; restore the original data/cache')
    if not pending:
        if not metadata_file.exists():
            write_json(metadata_file, metadata)
        print(f'Reusing {reused} cached depth maps; no teacher forward needed.', flush=True)
        return metadata
    teacher = FrozenDepthEstimator(weights, args.encoder, args.input_size, resolve_device(args.device))
    write_json(metadata_file, metadata)
    invalid, generated = 0, 0
    for rec, hashes, missing in tqdm(pending, desc='Frozen DA-V2 depth'):
        vis, ir = read_pair(rec)
        for m in missing:
            rgb = vis[None] if m == 'vis' else ir[None].repeat(1, 3, 1, 1)
            array = teacher(rgb)[0, 0].numpy().astype(np.float32)
            valid = np.isfinite(array)
            _, norm_valid = normalize_depth(array, valid)
            invalid += int(not norm_valid.any())
            dest = cache / m / (rec['name'] + '.npz')
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix('.npz.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f, depth_raw=array, valid=valid,
                                    source_sha256=np.array(hashes[m]),
                                    weights_sha256=np.array(metadata['teacher']['weights_sha256']))
            tmp.replace(dest)
            generated += 1
    # Release the frozen teacher before fusion training allocates GPU memory.
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f'Generated {generated} depth maps, reused {reused}; '
          f'uninformative/invalid new maps: {invalid}', flush=True)
    return metadata


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vis-dir', default=config.TRAIN_VIS_DIR)
    p.add_argument('--ir-dir', default=config.TRAIN_IR_DIR)
    p.add_argument('--list', default=None, help='Optional relative sample IDs without extensions')
    p.add_argument('--cache-dir', default=config.TRAIN_CACHE_DIR)
    p.add_argument('--weights', default=config.DEPTH_WEIGHTS)
    p.add_argument('--encoder', choices=['vits', 'vitb', 'vitl'], default=config.DEPTH_ENCODER)
    p.add_argument('--input-size', type=int, default=config.DEPTH_INPUT_SIZE)
    p.add_argument('--device', default=config.DEVICE)
    p.add_argument('--cpu-threads', type=int, default=config.CPU_THREADS)
    return p


if __name__ == '__main__':
    prepare(parser().parse_args())
