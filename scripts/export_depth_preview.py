"""Export cached numeric depth to PNG previews; no fusion checkpoint is needed."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm
import config
from common import write_json
from data import normalize_depth


def export(args):
    cache = config.resolve_path(args.cache_dir)
    output = config.resolve_path(args.output)
    if cache is None or not cache.is_dir():
        raise FileNotFoundError('Depth cache is missing. Run python scripts/prepare_depth.py first.')
    if output is None or args.limit < 0:
        raise ValueError('Provide an output directory and a nonnegative limit')
    counts, rows, names = {}, [], {}
    for modality in ('vis', 'ir'):
        files = sorted((cache / modality).rglob('*.npz'))
        if args.limit:
            files = files[:args.limit]
        names[modality] = set()
        for path in tqdm(files, desc=f'Export {modality} depth'):
            with np.load(path, allow_pickle=False) as z:
                raw = z['depth_raw']
                normalized, valid = normalize_depth(raw, z['valid'])
            values, mask = normalized[0].numpy(), valid[0].numpy()
            gray = np.round(values * 255).astype(np.uint8)
            # OpenCV returns BGR; Pillow expects RGB. Invalid pixels are black.
            color = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)
            color[~mask] = 0
            relative = path.relative_to(cache / modality).with_suffix('.png')
            for kind, array in [('gray', gray), ('color', color),
                                ('valid', mask.astype(np.uint8) * 255)]:
                dest = output / modality / kind / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(array).save(dest)
            names[modality].add(relative)
            finite = np.isfinite(raw)
            rows.append(dict(modality=modality, name=relative.as_posix(),
                valid_fraction=float(mask.mean()),
                raw_min=float(raw[finite].min()) if finite.any() else None,
                raw_max=float(raw[finite].max()) if finite.any() else None))
        counts[modality] = len(files)
    if not any(counts.values()):
        raise FileNotFoundError(f'No vis/ir .npz depth files found under {cache}')
    comparisons = 0
    for relative in sorted(names['vis'] & names['ir']):
        with Image.open(output/'vis/color'/relative) as vis, Image.open(output/'ir/color'/relative) as ir:
            if vis.size != ir.size:
                continue
            # Keep each depth image at its original resolution.
            width, height = vis.size
            panel = Image.new('RGB', (width * 2, height + 24), 'white')
            panel.paste(vis, (0, 24))
            panel.paste(ir, (width, 24))
            draw = ImageDraw.Draw(panel)
            draw.text((4, 5), 'VIS depth', fill='black')
            draw.text((width + 4, 5), 'IR depth', fill='black')
            dest = output/'comparison'/relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            panel.save(dest)
            comparisons += 1
    write_json(output/'report.json', dict(cache=str(cache), counts=counts,
        comparisons=comparisons, normalization='Independent valid p02/p98 per image, as in training',
        note='Display only; no metric distance. Equal colors across images need not mean equal depth. '
             'Black pixels with a black valid-mask pixel have no usable normalized depth.', images=rows))
    print(f'Saved {counts} depth previews and {comparisons} comparisons to {output}')
    return counts


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', default=config.TRAIN_CACHE_DIR)
    p.add_argument('--output', default=config.ROOT/'OUTPUT'/'depth_preview')
    p.add_argument('--limit', type=int, default=0, help='Max images per modality; 0 exports all')
    return p


if __name__ == '__main__':
    export(parser().parse_args())
