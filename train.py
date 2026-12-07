"""Read paths from config.py, prepare frozen depth, and train without validation."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import config
from common import (resolve_device, seed_all, seed_worker, rng_state, restore_rng,
                    load_checkpoint, atomic_save, write_json)
from data import FusionDataset, model_inputs
from model.system import build_model, MODES
from model.modes import required_depth
from util import fusion_loss, RGB2YCrCb, create_lr_scheduler
from task_losses import dual_depth_task_loss
from gradient_control import fusion_priority_backward

FORMAT = 'dual_stream_coupled_fusion_depth_train_only_v1'


def loss_values(criterion, batch, fused, aux=None, loss_settings=None):
    vy, _, _ = RGB2YCrCb(batch['vis'])
    ssim, grad, intensity = criterion(vy, batch['ir'], fused)
    image_total = ssim + 10*grad + intensity
    settings = loss_settings or {}
    supervision = settings.get('pseudo_supervision', config.PSEUDO_SUPERVISION)
    if aux and ('depth_predictions_vis' in aux or 'depth_predictions_ir' in aux):
        terms = dual_depth_task_loss(aux, batch, supervision=supervision,
            order_epsilon=settings.get('order_epsilon', config.ORDER_EPSILON),
            order_margin=settings.get('order_margin', config.ORDER_MARGIN),
            anchor_tolerance=settings.get('anchor_tolerance', config.ANCHOR_TOLERANCE))
    else:
        # The direct ablation has no depth-task encoder or heads.
        terms = {key+suffix: fused.sum()*0. for key in
                 ('depth_value', 'depth_grad', 'depth_rank', 'depth_interval', 'relation_support')
                 for suffix in ('', '_vis', '_ir')}
    depth_value, depth_grad = terms['depth_value'], terms['depth_grad']
    depth_rank, depth_interval = terms['depth_rank'], terms['depth_interval']
    depth_weight = settings.get('depth_loss_weight', config.DEPTH_LOSS_WEIGHT)
    gradient_weight = settings.get('depth_grad_weight', config.DEPTH_GRAD_WEIGHT)
    if supervision == 'own_l1':
        depth_total = depth_value+gradient_weight*depth_grad
    else:
        depth_total = (settings.get('depth_rank_weight', config.DEPTH_RANK_WEIGHT)*depth_rank
            + settings.get('depth_interval_weight', config.DEPTH_INTERVAL_WEIGHT)*depth_interval)
    return dict(total=image_total+depth_weight*depth_total,
                image_total=image_total, ssim=ssim, grad=grad, intensity=intensity,
                depth_total=depth_total, **terms)


def run_epoch(model, loader, device, criterion, optimizer, scheduler, loss_settings=None):
    model.train()
    settings = loss_settings or {}
    totals, count = {}, 0
    for batch in tqdm(loader, desc='Train', leave=False):
        inputs = model_inputs(batch, device)
        optimizer.zero_grad(set_to_none=True)
        fused, _, aux = model(**inputs, return_aux=True)
        losses = loss_values(criterion, inputs, fused, aux, loss_settings)
        if not all(torch.isfinite(v).all() for v in losses.values()):
            raise FloatingPointError(f'Non-finite loss on {batch["name"]}')
        policy = settings.get('gradient_policy', config.GRADIENT_POLICY)
        if policy == 'fusion_priority':
            auxiliary = settings.get('depth_loss_weight', config.DEPTH_LOSS_WEIGHT)*losses['depth_total']
            diagnostics = fusion_priority_backward(losses['image_total'], auxiliary, model.parameters(),
                max_aux_ratio=settings.get('max_aux_grad_ratio', config.MAX_AUX_GRAD_RATIO))
            losses.update(diagnostics)
        elif policy == 'joint':
            losses['total'].backward()
        else:
            raise ValueError(f'Unknown gradient policy: {policy}')
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP,
                                      error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        bs = inputs['vis'].shape[0]
        count += bs
        for key, value in losses.items():
            scalar = value.detach() if isinstance(value, torch.Tensor) else value
            totals[key] = totals.get(key, 0.) + float(scalar) * bs
    return {key: value / count for key, value in totals.items()}


def train(args):
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    for key in ('vis_dir', 'ir_dir', 'cache_dir', 'run_dir', 'resume', 'depth_weights'):
        setattr(args, key, config.resolve_path(getattr(args, key)))
    for key, setting in [('vis_dir', 'TRAIN_VIS_DIR'), ('ir_dir', 'TRAIN_IR_DIR')]:
        path = getattr(args, key)
        if path is None or not path.is_dir():
            raise FileNotFoundError(f'Set {setting} in config.py to an existing image directory: {path}')
    ck = load_checkpoint(args.resume) if args.resume else None
    if ck and ck.get('format') != FORMAT:
        raise ValueError('Resume requires a DualStreamCoupledFusionDepth v1 checkpoint; older architectures are incompatible.')
    model_cfg = dict(ck['model_config'] if ck else config.MODEL_DEFAULTS)
    for attr, key in [('dim', 'dim'), ('blocks', 'num_blocks'), ('heads', 'heads'),
                      ('branch_dim', 'branch_dim'), ('window', 'window'), ('mode', 'mode'),
                      ('cross_modal_mode', 'cross_modal_mode'), ('cross_window', 'cross_window'),
                      ('coupling_mode', 'coupling_mode')]:
        value = getattr(args, attr)
        if value is not None:
            if ck and value != model_cfg[key]:
                raise ValueError(f'Cannot change {key} while resuming')
            model_cfg[key] = value
    settings = dict(epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, crop_size=config.CROP_SIZE,
                    lr=config.LR, weight_decay=config.WEIGHT_DECAY, seed=config.SEED,
                    workers=config.NUM_WORKERS, depth_loss_weight=config.DEPTH_LOSS_WEIGHT,
                    depth_grad_weight=config.DEPTH_GRAD_WEIGHT,
                    pseudo_supervision=config.PSEUDO_SUPERVISION,
                    depth_rank_weight=config.DEPTH_RANK_WEIGHT,
                    depth_interval_weight=config.DEPTH_INTERVAL_WEIGHT,
                    order_epsilon=config.ORDER_EPSILON, order_margin=config.ORDER_MARGIN,
                    anchor_tolerance=config.ANCHOR_TOLERANCE,
                    gradient_policy=config.GRADIENT_POLICY,
                    max_aux_grad_ratio=config.MAX_AUX_GRAD_RATIO)
    if ck:
        settings.update(ck['train_config'])
    for key in settings:
        value = getattr(args, key, None)
        if value is not None:
            if ck and value != settings[key]:
                raise ValueError(f'Cannot change {key} while resuming; use the saved training schedule')
            settings[key] = value
    if min(settings['epochs'], settings['batch_size'], settings['crop_size']) < 1:
        raise ValueError('epochs, batch size and crop size must be positive')
    if settings['crop_size'] < 2 or settings['workers'] < 0:
        raise ValueError('Invalid crop size or worker count')
    if settings['depth_loss_weight'] < 0 or settings['depth_grad_weight'] < 0:
        raise ValueError('Depth loss weights must be nonnegative')
    import math
    for key in ('depth_loss_weight', 'depth_grad_weight', 'depth_rank_weight',
                'depth_interval_weight', 'order_epsilon', 'order_margin',
                'anchor_tolerance', 'max_aux_grad_ratio'):
        if not math.isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if settings['pseudo_supervision'] not in ('relation_interval', 'own_l1'):
        raise ValueError('Invalid pseudo supervision mode')
    if settings['gradient_policy'] not in ('fusion_priority', 'joint'):
        raise ValueError('Invalid gradient policy')
    if args.save_every < 0:
        raise ValueError('SAVE_EVERY must be >=0')
    out = args.run_dir
    if out is None:
        raise ValueError('Set RUN_DIR in config.py')
    if not ck and any((out / name).exists() for name in ('latest_model.pth', 'final_model.pth')):
        raise FileExistsError('Run exists: change RUN_DIR or set RESUME in config.py')
    required = required_depth(model_cfg['mode'])
    if required and args.auto_depth:
        from scripts.prepare_depth import prepare
        prepare(argparse.Namespace(vis_dir=args.vis_dir, ir_dir=args.ir_dir, list=None,
                cache_dir=args.cache_dir, weights=args.depth_weights, encoder=args.depth_encoder,
                input_size=args.depth_input_size, device=args.device, cpu_threads=args.cpu_threads),
                required=required, allow_updates=ck is None)
    # Teacher initialization consumes RNG. Reset AFTER preparation so cache
    # misses and cache hits produce the same fusion initialization/augmentations.
    seed_all(settings['seed'])
    ds_args = dict(vis_dir=args.vis_dir, ir_dir=args.ir_dir, cache_dir=args.cache_dir,
                   mode=model_cfg['mode'])
    train_ds = FusionDataset(**ds_args,
                             crop_size=settings['crop_size'], augment=True)
    if ck and (ck['train_fingerprint'] != train_ds.fingerprint or
               ck['depth_metadata'] != train_ds.depth_metadata):
        raise ValueError('Data or teacher/cache configuration changed since checkpoint')
    generator = torch.Generator().manual_seed(settings['seed'])
    loader = DataLoader(train_ds, batch_size=settings['batch_size'], shuffle=True,
                        num_workers=settings['workers'], worker_init_fn=seed_worker,
                        generator=generator, pin_memory=device.type == 'cuda')
    model = build_model(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    scheduler = create_lr_scheduler(optimizer, len(loader), settings['epochs'])
    criterion = fusion_loss().to(device)
    start = 1
    if ck:
        model.load_state_dict(ck['model'], strict=True)
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        restore_rng(ck['rng'])
        generator.set_state(ck['loader_rng'])
        start = ck['epoch'] + 1
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'run_config.json', dict(model=model_cfg, training=settings,
               depth=train_ds.depth_metadata, train_fingerprint=train_ds.fingerprint,
               training_regime='train_only', train_vis_dir=str(args.vis_dir),
               train_ir_dir=str(args.ir_dir), train_ids=[r['name'] for r in train_ds.records]))
    print(f'Mode={model_cfg["mode"]}; train={len(train_ds)}; device={device}; '
          f'parameters={sum(p.numel() for p in model.parameters()):,}', flush=True)
    if start > settings['epochs']:
        atomic_save(ck, out / 'final_model.pth')
        print('Training already complete; final_model.pth is available.', flush=True)
        return model
    for epoch in range(start, settings['epochs'] + 1):
        train_metrics = run_epoch(model, loader, device, criterion, optimizer, scheduler, settings)
        payload = dict(format=FORMAT, model_config=model_cfg, train_config=settings,
                       model=model.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), epoch=epoch, training_regime='train_only',
                       rng=rng_state(), loader_rng=generator.get_state(),
                       train_fingerprint=train_ds.fingerprint,
                       depth_metadata=train_ds.depth_metadata,
                       train_metrics=train_metrics)
        atomic_save(payload, out / 'latest_model.pth')
        if args.save_every and epoch % args.save_every == 0:
            atomic_save(payload, out / f'epoch_{epoch:04d}.pth')
        if epoch == settings['epochs']:
            atomic_save(payload, out / 'final_model.pth')
        row = dict(epoch=epoch, train=train_metrics, lr=optimizer.param_groups[0]['lr'])
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        print(f'Epoch {epoch}/{settings["epochs"]}: train={train_metrics["total"]:.6f}', flush=True)
        if args.stop_after_epoch and epoch >= args.stop_after_epoch:
            break
    print('Saved checkpoints:', out, flush=True)
    return model


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vis-dir', '--vis_dir', default=config.TRAIN_VIS_DIR)
    p.add_argument('--ir-dir', '--ir_dir', default=config.TRAIN_IR_DIR)
    p.add_argument('--cache-dir', default=config.TRAIN_CACHE_DIR)
    p.add_argument('--run-dir', default=config.RUN_DIR)
    p.add_argument('--resume', default=config.RESUME)
    p.add_argument('--device', default=config.DEVICE)
    p.add_argument('--cpu-threads', type=int, default=config.CPU_THREADS)
    p.add_argument('--auto-depth', action=argparse.BooleanOptionalAction, default=config.AUTO_PREPARE_DEPTH)
    p.add_argument('--depth-weights', default=config.DEPTH_WEIGHTS)
    p.add_argument('--depth-encoder', choices=['vits', 'vitb', 'vitl'], default=config.DEPTH_ENCODER)
    p.add_argument('--depth-input-size', type=int, default=config.DEPTH_INPUT_SIZE)
    p.add_argument('--save-every', type=int, default=config.SAVE_EVERY)
    p.add_argument('--mode', choices=MODES, default=None)
    p.add_argument('--cross-modal-mode', choices=['geometry', 'image_only', 'none'], default=None)
    p.add_argument('--cross-window', type=int, default=None)
    p.add_argument('--coupling-mode', choices=['bidirectional', 'depth_to_fusion', 'fusion_to_depth', 'none'], default=None)
    for name in ('dim', 'branch-dim', 'window', 'epochs', 'batch-size', 'crop-size', 'seed', 'workers'):
        p.add_argument('--' + name, type=int, default=None)
    p.add_argument('--blocks', type=int, nargs=2, default=None)
    p.add_argument('--heads', type=int, nargs=2, default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--weight-decay', type=float, default=None)
    p.add_argument('--depth-loss-weight', type=float, default=None)
    p.add_argument('--depth-grad-weight', type=float, default=None)
    p.add_argument('--pseudo-supervision', choices=['relation_interval', 'own_l1'], default=None)
    p.add_argument('--gradient-policy', choices=['fusion_priority', 'joint'], default=None)
    p.add_argument('--max-aux-grad-ratio', type=float, default=None)
    p.add_argument('--stop-after-epoch', type=int, default=None,
                   help='Optional epoch-boundary stop, retaining the full saved schedule')
    return p


if __name__ == '__main__':
    train(parser().parse_args())
