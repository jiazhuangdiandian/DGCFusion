import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import json
import torch
import config
from data import FusionDataset
from common import load_checkpoint
from train import train, parser as train_parser
from model.system import build_model
from test import run, parser as test_parser
from tests.fixtures import create_fixture


class PipelineTests(unittest.TestCase):
    def test_old_architecture_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = create_fixture(temp)
            checkpoint = root/'old.pth'
            torch.save(dict(format='robust_relation_coupled_fusion_depth_train_only_v2'), checkpoint)
            args = train_parser().parse_args(['--vis-dir', str(root/'train/vi'),
                '--ir-dir', str(root/'train/ir'), '--resume', str(checkpoint)])
            with self.assertRaisesRegex(ValueError, 'older architectures are incompatible'):
                train(args)

    def test_resume_matches_uninterrupted_and_cached_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = create_fixture(temp)
            base = ['--vis-dir', str(root/'train/vi'), '--ir-dir', str(root/'train/ir'),
                    '--cache-dir', str(root/'cache'), '--epochs', '2', '--batch-size', '2',
                    '--crop-size', '16', '--dim', '8', '--branch-dim', '4', '--window', '3',
                    '--blocks', '1', '1', '--heads', '2', '2', '--device', 'cpu', '--cpu-threads', '2',
                    '--no-auto-depth', '--save-every', '1']
            full, resumed = root/'full', root/'resumed'
            train(train_parser().parse_args(base + ['--run-dir', str(full)]))
            train(train_parser().parse_args(base + ['--run-dir', str(resumed), '--stop-after-epoch', '1']))
            self.assertFalse((resumed/'final_model.pth').exists())
            train(train_parser().parse_args(base + ['--run-dir', str(resumed), '--resume', str(resumed/'latest_model.pth')]))
            a, b = load_checkpoint(full/'latest_model.pth'), load_checkpoint(resumed/'latest_model.pth')
            self.assertEqual(a['epoch'], 2)
            self.assertEqual(a['train_metrics'], b['train_metrics'])
            self.assertNotIn('val_metrics', a)
            self.assertEqual(a['training_regime'], 'train_only')
            for key in a['model']:
                self.assertTrue(torch.equal(a['model'][key], b['model'][key]), key)
            self.assertTrue((full/'epoch_0002.pth').is_file())
            self.assertFalse((full/'best_model.pth').exists())
            run(test_parser().parse_args(['--checkpoint', str(full/'final_model.pth'),
                '--vis-dir', str(root/'test/vi'), '--ir-dir', str(root/'test/ir'),
                '--cache-dir', str(root/'cache'),
                '--output', str(root/'output'), '--device', 'cpu', '--cpu-threads', '2']))
            self.assertTrue((root/'output/rgb/3.png').is_file())
            self.assertTrue((root/'output/report.json').is_file())
            self.assertTrue((root/'output/depth_numeric/3.npz').is_file())
            for modality in ('vis', 'ir'):
                self.assertTrue((root/f'output/depth_pred_{modality}/color/3.png').is_file())
                self.assertTrue((root/f'output/depth_{modality}/color/3.png').is_file())
            self.assertTrue((root/'output/depth_comparison/3.png').is_file())
            self.assertFalse((root/'output/depth_fused').exists())
            from scripts.export_depth_preview import export, parser as preview_parser
            export(preview_parser().parse_args(['--cache-dir', str(root/'cache'),
                '--output', str(root/'preview')]))
            import numpy as np
            from PIL import Image
            with np.load(root/'output/depth_numeric/3.npz') as tested:
                for m in ('vis', 'ir'):
                    self.assertIn('depth_pred_'+m, tested.files)
                    expected = np.round(tested['depth_'+m]*255).astype(np.uint8)
                    displayed = np.array(Image.open(root/f'preview/{m}/gray/3.png'))
                    self.assertTrue(np.array_equal(expected, displayed))
                self.assertNotIn('depth_fused', tested.files)
                self.assertNotIn('depth_target', tested.files)
            # Stale caches must fail rather than silently guide with another image.
            Image.new('RGB', (28, 24), color=(1, 2, 3)).save(root/'train/vi/0.png')
            with self.assertRaisesRegex(ValueError, 'Stale depth cache'):
                FusionDataset(root/'train/vi', root/'train/ir', cache_dir=root/'cache')

    def test_config_only_training_and_test_without_any_lists(self):
        with tempfile.TemporaryDirectory() as temp:
            root = create_fixture(temp)
            settings = dict(config.MODEL_DEFAULTS, dim=8, branch_dim=4,
                            num_blocks=[1, 1], heads=[2, 2], window=3)
            with patch.multiple(config, ROOT=root, TRAIN_VIS_DIR='train/vi', TRAIN_IR_DIR='train/ir',
                    TRAIN_CACHE_DIR='cache', RUN_DIR='run', AUTO_PREPARE_DEPTH=False,
                    MODEL_DEFAULTS=settings, EPOCHS=1, CROP_SIZE=16, BATCH_SIZE=2,
                    DEVICE='cpu', CPU_THREADS=2, TEST_VIS_DIR='test/vi', TEST_IR_DIR='test/ir',
                    TEST_OUTPUT_DIR='output', TEST_CACHE_DIR='cache', TEST_CHECKPOINT=''):
                args = train_parser().parse_args([])
                self.assertFalse(hasattr(args, 'val_list'))
                self.assertFalse(hasattr(args, 'train_list'))
                train(args)
                run(test_parser().parse_args([]))
                with self.assertRaisesRegex(FileExistsError, 'Run exists'):
                    train(train_parser().parse_args([]))
            self.assertTrue((root/'run/final_model.pth').is_file())
            self.assertTrue((root/'output/y/3.png').is_file())
            self.assertFalse((root/'splits').exists())
            saved = json.loads((root/'run/run_config.json').read_text())
            self.assertEqual(saved['train_ids'], ['0', '1', '2'])
            self.assertNotIn('val_ids', saved)
            row = json.loads((root/'run/metrics.jsonl').read_text().strip())
            self.assertNotIn('validation', row)

    def test_direct_mode_skips_teacher_and_missing_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = create_fixture(temp, fake_cache=False)
            args = train_parser().parse_args(['--vis-dir', str(root/'train/vi'),
                '--ir-dir', str(root/'train/ir'), '--cache-dir', str(root/'missing-cache'),
                '--run-dir', str(root/'run'), '--mode', 'direct', '--epochs', '1',
                '--batch-size', '2', '--crop-size', '16', '--dim', '8',
                '--blocks', '1', '1', '--heads', '2', '2', '--device', 'cpu'])
            with patch('scripts.prepare_depth.prepare', side_effect=AssertionError('Unexpected teacher')):
                train(args)
            self.assertTrue((root/'run/final_model.pth').is_file())
            self.assertFalse((root/'missing-cache').exists())


if __name__ == '__main__':
    unittest.main()
