"""Fuse new images with either cached or online frozen depth predictions."""
import argparse
from pathlib import Path
import time
import torch
from tqdm import tqdm
import config
from common import resolve_device, load_checkpoint, save_image, write_json
from data import FusionDataset, paired_records, read_pair, normalize_depth, model_inputs
from model.system import build_model
from model.modes import required_depth
from diagnostics import save_depth_outputs
from util import RGB2YCrCb, YCbCr2RGB
from train import FORMAT, loss_values
from util import fusion_loss


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def run(args):
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    for key in ('checkpoint', 'vis_dir', 'ir_dir', 'list', 'cache_dir', 'depth_weights', 'output'):
        setattr(args, key, config.resolve_path(getattr(args, key)))
    if args.checkpoint is None:
        args.checkpoint = config.resolve_path(config.RUN_DIR) / 'final_model.pth'
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f'Train first, or set TEST_CHECKPOINT in config.py: {args.checkpoint}')
    ck = load_checkpoint(args.checkpoint)
    if ck.get('format') != FORMAT:
        raise ValueError('Use a DualStreamCoupledFusionDepth v1 checkpoint; earlier models and DA-V2 weights are incompatible')
    model = build_model(ck['model_config']).to(device)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()
    mode = ck['model_config']['mode']
    needs_depth = bool(required_depth(mode))
    teacher, dataset = None, None
    if needs_depth and not args.cache_dir:
        from depth_estimator import FrozenDepthEstimator
        expected = ck['depth_metadata']['teacher']
        teacher = FrozenDepthEstimator(args.depth_weights, expected['encoder'],
                                       expected['input_size'], device)
        if teacher.metadata != expected:
            raise ValueError('Online depth teacher/preprocessing does not match training metadata')
        records = paired_records(args.vis_dir, args.ir_dir, args.list)
    else:
        dataset = FusionDataset(args.vis_dir, args.ir_dir, args.list, args.cache_dir, mode=mode)
        if needs_depth and dataset.depth_metadata != ck['depth_metadata']:
            raise ValueError('Inference cache does not match the trained depth pipeline')
        records = dataset.records
    out = Path(args.output)
    criterion = fusion_loss().to(device)
    rows = []
    with torch.no_grad():
        for index, rec in enumerate(tqdm(records, desc='Fusion')):
            if dataset is not None:
                sample = dataset[index]
            else:
                vis, ir = read_pair(rec)
                sample = dict(vis=vis, ir=ir, name=rec['name'])
            synchronize(device)
            start = time.perf_counter()
            if teacher is not None:
                dv, di = teacher.predict_pair(sample['vis'][None], sample['ir'][None])
                for m, d in [('vis', dv), ('ir', di)]:
                    sample['depth_' + m], sample['valid_' + m] = normalize_depth(d[0, 0].numpy())
            batch = {k: v[None] if isinstance(v, torch.Tensor) else [v] for k, v in sample.items()}
            inputs = model_inputs(batch, device)
            synchronize(device)
            fusion_start = time.perf_counter()
            fused, _, aux = model(**inputs, return_aux=True)
            synchronize(device)
            end = time.perf_counter()
            _, cb, cr = RGB2YCrCb(inputs['vis'])
            rgb = YCbCr2RGB(fused, cb, cr)
            name = rec['name'] + '.png'
            save_image(fused, out / 'y' / name)
            save_image(rgb, out / 'rgb' / name)
            if args.save_diagnostics and needs_depth:
                save_depth_outputs(inputs['depth_vis'], inputs['depth_ir'], aux, out, name)
            metrics = {k: float(v) for k, v in loss_values(criterion, inputs, fused, aux, ck['train_config']).items()}
            rows.append(dict(name=rec['name'], fusion_seconds=end-fusion_start,
                             depth_and_fusion_seconds=end-start if teacher is not None else None,
                             losses=metrics))
    write_json(out / 'report.json', dict(mode=mode, count=len(rows),
               depth_note='Two task predictions, each weakly supervised by its own frozen teacher prior. '
                          'There is no fused depth target or calibrated metric depth. Losses are not quality scores.',
               timing_note='Includes first-call overhead; excludes disk read/write. '
                           'Cached mode does not include depth prediction.',
               mean_losses={k: sum(r['losses'][k] for r in rows)/len(rows)
                            for k in rows[0]['losses']}, images=rows))
    print('Saved RGB and luminance outputs:', out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default=config.TEST_CHECKPOINT)
    p.add_argument('--vis-dir', '--vis_dir', default=config.TEST_VIS_DIR)
    p.add_argument('--ir-dir', '--ir_dir', default=config.TEST_IR_DIR)
    p.add_argument('--list', default=None)
    p.add_argument('--cache-dir', default=config.TEST_CACHE_DIR, help='Empty means online depth')
    p.add_argument('--depth-weights', default=config.DEPTH_WEIGHTS)
    p.add_argument('--output', default=config.TEST_OUTPUT_DIR)
    p.add_argument('--device', default=config.DEVICE)
    p.add_argument('--cpu-threads', type=int, default=config.CPU_THREADS)
    p.add_argument('--save-diagnostics', action=argparse.BooleanOptionalAction, default=config.SAVE_DIAGNOSTICS)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
