import math
import unittest

import torch

from gradient_control import fusion_priority_backward


class FusionPriorityGradientTests(unittest.TestCase):
    def assert_finite_diagnostics(self, diagnostics):
        self.assertEqual(set(diagnostics), {'gradient_cos_before', 'gradient_cos_after',
                                           'gradient_projected', 'gradient_aux_scale'})
        self.assertTrue(all(math.isfinite(value) for value in diagnostics.values()))

    def test_analytic_conflict_projects_auxiliary_only(self):
        p = torch.nn.Parameter(torch.tensor([1., 2.], dtype=torch.float64))
        image_loss = p[0]
        auxiliary_loss = -2*p[0] + 3*p[1]
        diagnostics = fusion_priority_backward(image_loss, auxiliary_loss, [p], max_aux_ratio=10.)
        self.assertTrue(torch.allclose(p.grad, torch.tensor([1., 3.], dtype=p.dtype)))
        self.assertAlmostEqual(diagnostics['gradient_cos_before'], -2/math.sqrt(13))
        self.assertAlmostEqual(diagnostics['gradient_cos_after'], 0.)
        self.assertEqual(diagnostics['gradient_projected'], 1.)
        self.assertEqual(diagnostics['gradient_aux_scale'], 1.)
        self.assert_finite_diagnostics(diagnostics)

    def test_aligned_auxiliary_is_capped(self):
        p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        diagnostics = fusion_priority_backward(2*p[0], 6*p[0], [p], max_aux_ratio=.5)
        self.assertTrue(torch.equal(p.grad, torch.tensor([3., 0.], dtype=p.dtype)))
        self.assertEqual(diagnostics['gradient_projected'], 0.)
        self.assertAlmostEqual(diagnostics['gradient_aux_scale'], 1/6)
        self.assertAlmostEqual(diagnostics['gradient_cos_before'], 1.)
        self.assertAlmostEqual(diagnostics['gradient_cos_after'], 1.)

    def test_projection_uses_one_global_dot_and_norm(self):
        first = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
        second = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
        # Global vectors [1, 2] and [-3, 1] have dot -1. Per-parameter
        # projection would incorrectly erase both auxiliary coordinates.
        diagnostics = fusion_priority_backward(first+2*second, -3*first+second,
                                                 [first, second], max_aux_ratio=10.)
        self.assertAlmostEqual(first.grad.item(), -1.8)
        self.assertAlmostEqual(second.grad.item(), 3.4)
        self.assertEqual(diagnostics['gradient_projected'], 1.)
        self.assertAlmostEqual(diagnostics['gradient_cos_after'], 0.)

    def test_private_gradients_and_unused_parameters_are_preserved(self):
        shared = torch.nn.Parameter(torch.tensor([0., 0.]))
        image_only = torch.nn.Parameter(torch.tensor(0.))
        aux_only = torch.nn.Parameter(torch.tensor(0.))
        unused = torch.nn.Parameter(torch.tensor(0.))
        unused.grad = torch.ones_like(unused)
        image_loss = shared[0] + 4*image_only
        auxiliary_loss = -2*shared[0] + 3*shared[1] + 7*aux_only
        diagnostics = fusion_priority_backward(image_loss, auxiliary_loss,
            [shared, image_only, aux_only, unused], max_aux_ratio=.5)
        self.assertTrue(torch.allclose(shared.grad, torch.tensor([1., .5])))
        self.assertEqual(image_only.grad.item(), 4.)
        self.assertEqual(aux_only.grad.item(), 7.)
        self.assertIsNone(unused.grad)
        self.assertAlmostEqual(diagnostics['gradient_aux_scale'], 1/6)

    def test_none_constant_and_zero_gradients_are_finite(self):
        for auxiliary_kind in ('none', 'constant', 'zero'):
            p = torch.nn.Parameter(torch.tensor([1., 2.]))
            auxiliary = {'none': None, 'constant': torch.tensor(0.),
                         'zero': (p*0).sum()}[auxiliary_kind]
            diagnostics = fusion_priority_backward(p.sum(), auxiliary, [p])
            self.assertTrue(torch.equal(p.grad, torch.ones_like(p)))
            self.assert_finite_diagnostics(diagnostics)
        p = torch.nn.Parameter(torch.tensor([1., 2.]))
        diagnostics = fusion_priority_backward((p*0).sum(), p.sum(), [p])
        self.assertTrue(torch.equal(p.grad, torch.zeros_like(p)))
        self.assertEqual(diagnostics['gradient_aux_scale'], 0.)
        self.assert_finite_diagnostics(diagnostics)
        diagnostics = fusion_priority_backward(torch.tensor(0.), None, [])
        self.assert_finite_diagnostics(diagnostics)

    def test_no_shared_parameters_retains_full_private_gradients(self):
        primary = torch.nn.Parameter(torch.tensor(0.))
        auxiliary = torch.nn.Parameter(torch.tensor(0.))
        diagnostics = fusion_priority_backward(2*primary, 9*auxiliary,
                                                 [primary, auxiliary], max_aux_ratio=0.)
        self.assertEqual(primary.grad.item(), 2.)
        self.assertEqual(auxiliary.grad.item(), 9.)
        self.assertEqual(diagnostics['gradient_projected'], 0.)
        self.assert_finite_diagnostics(diagnostics)

    def test_tiny_model_combined_direction_descends_image_loss(self):
        torch.manual_seed(19)
        model = torch.nn.Linear(3, 2).double()
        x = torch.tensor([[1., -.2, .5], [-.4, 1., .3]], dtype=torch.float64)
        prediction = model(x)
        image_loss = prediction.square().mean()
        # Strong conflicting gradient plus a different output constraint.
        auxiliary_loss = -100*image_loss + (prediction[:, 0]-1).square().mean()
        parameters = list(model.parameters())
        image_gradients = torch.autograd.grad(image_loss, parameters, retain_graph=True)
        diagnostics = fusion_priority_backward(image_loss, auxiliary_loss,
                                                 parameters, max_aux_ratio=.5)
        primary_sq = sum(g.square().sum() for g in image_gradients)
        direction_dot = sum((g*p.grad).sum() for g, p in zip(image_gradients, parameters))
        self.assertGreaterEqual(direction_dot.item(), primary_sq.item()-1e-10)
        before = image_loss.item()
        with torch.no_grad():
            for parameter in parameters:
                parameter.add_(parameter.grad, alpha=-1e-5)
        self.assertLess(model(x).square().mean().item(), before)
        self.assert_finite_diagnostics(diagnostics)

    def test_invalid_ratio_rejected(self):
        for ratio in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                fusion_priority_backward(torch.tensor(0.), None, [], ratio)


if __name__ == '__main__':
    unittest.main()
