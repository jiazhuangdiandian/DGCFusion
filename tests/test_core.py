import random
import unittest
import numpy as np
import torch
from data import normalize_depth, transform_sample
from model.system import DualStreamCoupledFusionDepth, build_model
from model.modes import MODES, required_depth
from model.geometry import DepthAssessment


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model(self, mode='dual', **kwargs):
        settings = dict(dim=8, branch_dim=4, num_blocks=(2, 1), heads=(2, 2),
            window=3, mode=mode, coupling_blocks=2, cross_window=4)
        settings.update(kwargs)
        return DualStreamCoupledFusionDepth(**settings)

    def test_modes_and_checkpoint_roundtrip(self):
        vis, ir = torch.rand(1, 3, 7, 9), torch.rand(1, 1, 7, 9)
        dv, di = torch.rand_like(ir), torch.rand_like(ir)
        valid = torch.ones_like(ir, dtype=torch.bool)
        for mode in MODES:
            model = self.model(mode).eval()
            arguments = dict(vis=vis, ir=ir)
            for name, depth in [('vis', dv), ('ir', di)]:
                if name in required_depth(mode):
                    arguments['depth_'+name] = depth
                    arguments['valid_'+name] = valid
            with torch.no_grad():
                output, features, aux = model(**arguments, return_aux=True)
                copied = self.model(mode).eval()
                copied.load_state_dict(model.state_dict(), strict=True)
                self.assertTrue(torch.equal(output, copied(**arguments)[0]), mode)
            self.assertEqual(output.shape, ir.shape)
            self.assertEqual(features.shape, (1, 8, 7, 9))
            self.assertTrue(torch.isfinite(output).all())
            if mode == 'direct':
                self.assertNotIn('depth_pred_vis', aux)
                self.assertFalse(hasattr(model.vis_encoder, 'depth_stem'))
            else:
                for name in ('vis', 'ir'):
                    self.assertEqual(len(aux['depth_predictions_'+name]), 2)
                    self.assertEqual(aux['depth_pred_'+name].shape, ir.shape)
        with self.assertRaises(ValueError):
            self.model()(vis, ir)

    def test_source_depths_are_frozen_and_participate_without_blending(self):
        model = self.model()
        vis, ir = torch.rand(1, 3, 9, 11), torch.rand(1, 1, 9, 11)
        dv, di = torch.rand_like(ir, requires_grad=True), torch.rand_like(ir, requires_grad=True)
        mask = torch.ones_like(ir, dtype=torch.bool)
        out, _, aux = model(vis, ir, dv, di, mask, mask, True)
        out.mean().backward()
        self.assertIsNone(dv.grad)
        self.assertIsNone(di.grad)
        with torch.no_grad():
            other = model(vis, ir, torch.roll(dv, 1, -1), di, mask, mask)[0]
        self.assertGreater((other-out.detach()).abs().max().item(), 1e-7)
        self.assertNotIn('depth_fused', aux)

    def test_all_invalid_teacher_geometry_equals_appearance_mode(self):
        model = self.model().eval()
        ordinary = self.model('appearance').eval()
        ordinary.load_state_dict(model.state_dict())
        vis, ir = torch.rand(1, 3, 7, 9), torch.rand(1, 1, 7, 9)
        depth = torch.full_like(ir, float('nan'))
        mask = torch.zeros_like(ir, dtype=torch.bool)
        with torch.no_grad():
            a = model(vis, ir, depth, depth, mask, mask)[0]
            b = ordinary(vis, ir)[0]
        self.assertTrue(torch.equal(a, b))

    def test_tiny_dimensions_odd_width_and_validation(self):
        model = self.model(dim=5, branch_dim=3, heads=(8, 8), cross_window=8).eval()
        vis, ir = torch.rand(1, 3, 2, 3), torch.rand(1, 1, 2, 3)
        depth, valid = torch.rand_like(ir), torch.ones_like(ir, dtype=torch.bool)
        with torch.no_grad():
            output = model(vis, ir, depth, depth, valid, valid)[0]
        self.assertTrue(torch.isfinite(output).all())
        for settings in ({'coupling_blocks': 1}, {'attention_grid': 0},
                         {'cross_window': 0}, {'cross_modal_mode': 'bad'},
                         {'coupling_mode': 'bad'}, {'mode': 'fused_depth'}):
            with self.assertRaises(ValueError):
                self.model(**settings)

    def test_local_geometry_suppresses_cross_depth_boundary(self):
        graph = DepthAssessment(window=3, tau_depth=.03)
        values = torch.zeros(1, 1, 5, 8)
        values[..., 4:] = 1
        appearance = torch.zeros(1, 1, 5, 8)
        valid = torch.ones_like(values, dtype=torch.bool)
        ordinary, _ = graph(values, values, appearance, valid, use_depth=False)
        guided, _ = graph(values, values, appearance, valid)
        self.assertGreater(ordinary[0, 0, 2, 3].item(), .1)
        self.assertLess(guided[0, 0, 2, 3].item(), 1e-5)

    def test_normalization_and_synchronized_transforms(self):
        raw = np.arange(35, dtype=np.float32).reshape(5, 7)
        depth, valid = normalize_depth(raw)
        other, other_valid = normalize_depth(raw*7+13)
        self.assertTrue(torch.allclose(depth, other, atol=1e-6))
        self.assertTrue(torch.equal(valid, other_valid))
        sample = dict(vis=depth.repeat(3, 1, 1), ir=depth.clone(), depth_vis=depth.clone(),
            depth_ir=depth.clone(), valid_vis=valid.clone(), valid_ir=valid.clone(), name='coords')
        random.seed(3)
        transformed = transform_sample(sample, crop_size=8, augment=True)
        for name in ('depth_vis', 'depth_ir', 'ir'):
            self.assertTrue(torch.allclose(transformed['vis'][:1], transformed[name], atol=1e-6))


if __name__ == '__main__':
    unittest.main()
