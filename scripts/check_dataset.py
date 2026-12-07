"""Optionally check the configured training folders; no split lists required."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import FusionDataset
import config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vis-dir', default=config.TRAIN_VIS_DIR)
    p.add_argument('--ir-dir', default=config.TRAIN_IR_DIR)
    p.add_argument('--cache-dir', default=None)
    args = p.parse_args()
    cache = config.resolve_path(args.cache_dir)
    ds = FusionDataset(config.resolve_path(args.vis_dir), config.resolve_path(args.ir_dir),
                       cache_dir=cache, mode='dual' if cache else 'direct')
    for i in range(len(ds)):
        ds[i]
    print('Pairs:', len(ds), 'fingerprint:', ds.fingerprint)
    print('Pairing, sizes and requested cache checks passed.')


if __name__ == '__main__':
    main()
