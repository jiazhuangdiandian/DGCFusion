"""Real-weight integration: edit config, launch with no arguments, then test."""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
import subprocess
import json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import torch
import config
from common import resolve_device, load_checkpoint
from data import read_pair, paired_records
from depth_estimator import FrozenDepthEstimator
from scripts.prepare_depth import prepare, parser as prepare_parser
from test import run, parser as test_parser
from tests.fixtures import create_fixture


def state_hash(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', default=str(config.DEPTH_WEIGHTS))
    p.add_argument('--device', default='cpu')
    p.add_argument('--input-size', type=int, default=518)
    args = p.parse_args()
    args.weights = str(config.resolve_path(args.weights))
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as temp:
        root = create_fixture(temp, fake_cache=False)
        teacher = FrozenDepthEstimator(args.weights, input_size=args.input_size,
                                       device=resolve_device(args.device))
        before = state_hash(teacher)
        teacher.train()
        assert not teacher.training and not teacher.model.training
        assert all(not x.requires_grad for x in teacher.parameters())
        rec = paired_records(root/'train/vi', root/'train/ir')[0]
        vis, ir = read_pair(rec)
        dv, di = teacher.predict_pair(vis[None], ir[None])
        assert dv.shape == di.shape == (1, 1, 24, 28)
        assert torch.isfinite(dv).all() and torch.isfinite(di).all()
        assert not dv.requires_grad and not di.requires_grad
        assert before == state_hash(teacher)
        assert all(x.grad is None for x in teacher.parameters())
        del teacher
        # Copy only source into an isolated temporary application. Write dataset
        # paths into its config.py exactly as a user would; run actual entrypoints
        # with NO command-line arguments, from a different working directory.
        app = root/'app'
        for src in config.ROOT.rglob('*.py'):
            if '__pycache__' not in src.parts:
                dest = app/src.relative_to(config.ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(src.read_bytes())
        overrides = dict(TRAIN_VIS_DIR='../train/vi', TRAIN_IR_DIR='../train/ir',
            TEST_VIS_DIR='../test/vi', TEST_IR_DIR='../test/ir', TRAIN_CACHE_DIR='cache_train',
            RUN_DIR='run', TEST_CHECKPOINT='', TEST_OUTPUT_DIR='online', TEST_CACHE_DIR='',
            DEPTH_WEIGHTS=args.weights, DEPTH_INPUT_SIZE=args.input_size, DEVICE=args.device,
            EPOCHS=1, BATCH_SIZE=2, CROP_SIZE=16, CPU_THREADS=4, AUTO_PREPARE_DEPTH=True,
            RESUME='', SAVE_EVERY=1)
        with (app/'config.py').open('a', encoding='utf-8') as f:
            f.write('\n# Temporary integration-test configuration\n')
            for key, value in overrides.items():
                f.write(f'{key} = {value!r}\n')
            f.write("MODEL_DEFAULTS.update(dim=8, branch_dim=4, num_blocks=[1, 1], heads=[2, 2], window=3)\n")
        subprocess.run([sys.executable, str(app/'train.py')], cwd=root, check=True)
        checkpoint = app/'run/final_model.pth'
        first = load_checkpoint(checkpoint)
        assert first['training_regime'] == 'train_only' and 'val_metrics' not in first
        saved = json.loads((app/'run/run_config.json').read_text(encoding='utf-8'))
        assert saved['train_ids'] == ['0', '1', '2']
        assert not (app/'cache_train/vis/3.npz').exists()
        assert not (root/'splits').exists()
        cache_times = {p: p.stat().st_mtime_ns for p in (app/'cache_train').rglob('*.npz')}
        # A fresh run with the same cached priors must have the same random seed
        # behavior as the first run that actually initialized the depth network.
        with (app/'config.py').open('a', encoding='utf-8') as f:
            f.write("\nRUN_DIR = 'run_reuse'\n")
        subprocess.run([sys.executable, str(app/'train.py')], cwd=root, check=True)
        second = load_checkpoint(app/'run_reuse/final_model.pth')
        assert first['train_metrics'] == second['train_metrics']
        assert all(torch.equal(v, second['model'][k]) for k, v in first['model'].items())
        assert cache_times == {p: p.stat().st_mtime_ns for p in cache_times}
        subprocess.run([sys.executable, str(app/'test.py')], cwd=root, check=True)
        common = ['--vis-dir', str(root/'test/vi'), '--ir-dir', str(root/'test/ir')]
        prepare(prepare_parser().parse_args(common + ['--cache-dir', str(root/'cache_test'),
            '--weights', args.weights, '--device', args.device, '--input-size', str(args.input_size)]))
        inference = common + ['--checkpoint', str(checkpoint), '--device', args.device]
        run(test_parser().parse_args(inference + ['--cache-dir', str(root/'cache_test'),
                                                  '--output', str(root/'cached')]))
        cached = np.array(Image.open(root/'cached/y/3.png'))
        online = np.array(Image.open(app/'online/y/3.png'))
        assert np.array_equal(cached, online), 'Online/cached prediction mismatch'
        print('Verified: frozen real teacher, zero-argument train/test, no validation or lists,')
        print('automatic cache generation/reuse, identical seeded runs, and online/cache parity.')
        print('Inputs were synthetic fixtures. This is not a fusion-quality evaluation.')


if __name__ == '__main__':
    main()
