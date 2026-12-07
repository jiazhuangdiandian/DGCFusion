import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from PIL import Image
from common import sha256
from scripts.prepare_depth import prepare, parser
from tests.fixtures import create_fixture


class StubTeacher:
    calls = 0
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, rgb):
        type(self).calls += 1
        return rgb.mean(1, keepdim=True)


class CacheTests(unittest.TestCase):
    def test_cache_reuse_partial_refresh_and_resume_protection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = create_fixture(temp, fake_cache=False)
            weights = root/'stub-weight.bin'
            weights.write_bytes(b'unit-test-only')
            args = parser().parse_args(['--vis-dir', str(root/'train/vi'),
                '--ir-dir', str(root/'train/ir'), '--cache-dir', str(root/'cache'),
                '--weights', str(weights), '--device', 'cpu'])
            StubTeacher.calls = 0
            with patch('scripts.prepare_depth.FrozenDepthEstimator', StubTeacher):
                prepare(args)
                self.assertEqual(StubTeacher.calls, 6)
                paths = list((root/'cache').rglob('*.npz'))
                times = {p: p.stat().st_mtime_ns for p in paths}
                prepare(args)
                self.assertEqual(StubTeacher.calls, 6)
                self.assertEqual(times, {p: p.stat().st_mtime_ns for p in paths})
                changed = root/'cache/ir/0.npz'
                previous = sha256(changed)
                Image.new('L', (28, 24), color=13).save(root/'train/ir/0.png')
                with self.assertRaisesRegex(ValueError, 'stale while resuming'):
                    prepare(args, allow_updates=False)
                self.assertEqual(sha256(changed), previous)
                prepare(args)
                self.assertEqual(StubTeacher.calls, 7)
                for p in paths:
                    if p != changed:
                        self.assertEqual(times[p], p.stat().st_mtime_ns)
                # An incomplete download/write is repaired on a fresh training run.
                changed.write_bytes(b'not-a-npz')
                prepare(args)
                self.assertEqual(StubTeacher.calls, 8)
                args.input_size = 392
                with self.assertRaisesRegex(ValueError, 'teacher settings differ'):
                    prepare(args)

    def test_complete_cache_does_not_construct_teacher(self):
        with tempfile.TemporaryDirectory() as temp:
            root = create_fixture(temp, fake_cache=False)
            weights = root/'stub-weight.bin'
            weights.write_bytes(b'unit-test-only')
            args = parser().parse_args(['--vis-dir', str(root/'train/vi'),
                '--ir-dir', str(root/'train/ir'), '--cache-dir', str(root/'cache'),
                '--weights', str(weights), '--device', 'cpu'])
            with patch('scripts.prepare_depth.FrozenDepthEstimator', StubTeacher):
                prepare(args)
            with patch('scripts.prepare_depth.FrozenDepthEstimator', side_effect=AssertionError('Should reuse')):
                prepare(args, allow_updates=False)
