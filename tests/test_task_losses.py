import unittest

import torch

from task_losses import dual_depth_task_loss, own_teacher_target


class TaskLossTests(unittest.TestCase):
    def depth(self, values, requires_grad=False):
        return torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, -1).requires_grad_(requires_grad)

    def aux(self, vis, ir, mv=None, mi=None):
        return dict(depth_predictions_vis=vis, depth_predictions_ir=ir,
                    valid_vis=torch.ones_like(vis[0], dtype=torch.bool) if mv is None else mv,
                    valid_ir=torch.ones_like(ir[0], dtype=torch.bool) if mi is None else mi)

    def test_each_teacher_target_is_fixed_and_has_own_mask(self):
        vis = self.depth([.2, .3, .4, float('nan')], True)
        ir = self.depth([.6, .9, .8, .7], True)
        mask = torch.tensor([[[[True, True, False, True]]]])
        batch = dict(depth_vis=vis, depth_ir=ir)
        target, valid = own_teacher_target(batch, 'vis', mask)
        self.assertTrue(torch.equal(target, self.depth([.2, .3, 0., 0.])))
        self.assertTrue(torch.equal(valid, torch.tensor([[[[True, True, False, False]]]])))
        self.assertFalse(target.requires_grad)
        ir_target, _ = own_teacher_target(batch, 'ir', torch.ones_like(mask))
        self.assertTrue(torch.equal(ir_target, ir.detach()))

    def test_own_l1_uses_two_own_targets_never_a_shared_midpoint(self):
        vis, ir = self.depth([.1, .9], True), self.depth([.9, .1], True)
        own = self.aux((vis.detach().clone().requires_grad_(),),
                       (ir.detach().clone().requires_grad_(),))
        terms = dual_depth_task_loss(own, dict(depth_vis=vis, depth_ir=ir), supervision='own_l1')
        self.assertEqual(terms['depth_value'].item(), 0.)
        self.assertEqual(terms['depth_grad'].item(), 0.)
        shared = self.aux((self.depth([.5, .5], True),), (self.depth([.5, .5], True),))
        shared_terms = dual_depth_task_loss(shared, dict(depth_vis=vis, depth_ir=ir),
                                            supervision='own_l1')
        self.assertAlmostEqual(shared_terms['depth_value'].item(), .4, places=6)
        self.assertAlmostEqual(shared_terms['depth_grad'].item(), .8, places=6)
        (shared_terms['depth_value']+shared_terms['depth_grad']).backward()
        self.assertIsNone(vis.grad)
        self.assertIsNone(ir.grad)

    def test_own_l1_deep_supervision_reaches_all_stages(self):
        vis, ir = self.depth([.1, .4, .9]), self.depth([.9, .5, .2])
        predictions = {name: tuple(self.depth([.5, .5, .5], True) for _ in range(3))
                       for name in ('vis', 'ir')}
        aux = self.aux(predictions['vis'], predictions['ir'])
        terms = dual_depth_task_loss(aux, dict(depth_vis=vis, depth_ir=ir), supervision='own_l1')
        (terms['depth_value']+terms['depth_grad']).backward()
        for sequence in predictions.values():
            for prediction in sequence:
                self.assertGreater(prediction.grad.abs().max().item(), 0)

    def test_all_invalid_is_finite_graph_preserving_zero(self):
        vis, ir = self.depth([float('nan'), float('inf')], True), self.depth([.2, .8], True)
        pv, pi = self.depth([.4, .6], True), self.depth([.6, .4], True)
        invalid = torch.zeros_like(vis, dtype=torch.bool)
        for mode in ('relation_interval', 'own_l1'):
            terms = dual_depth_task_loss(self.aux((pv,), (pi,), invalid, invalid),
                dict(depth_vis=vis, depth_ir=ir), supervision=mode)
            self.assertTrue(all(torch.isfinite(value) and value.item() == 0. for value in terms.values()))
            sum(terms[key] for key in ('depth_rank', 'depth_interval', 'depth_value', 'depth_grad')).backward()
            self.assertEqual(pv.grad.abs().sum().item(), 0.)
            self.assertEqual(pi.grad.abs().sum().item(), 0.)
        self.assertIsNone(vis.grad)
        self.assertIsNone(ir.grad)

    def test_invalid_modality_does_not_borrow_other_teacher(self):
        vis, ir = self.depth([.1, .9]), self.depth([.9, .1])
        pv, pi = self.depth([.5, .5], True), self.depth([.5, .5], True)
        invalid = torch.zeros_like(vis, dtype=torch.bool)
        terms = dual_depth_task_loss(self.aux((pv,), (pi,), invalid), dict(depth_vis=vis, depth_ir=ir))
        self.assertEqual(terms['depth_rank_vis'].item(), 0.)
        self.assertEqual(terms['depth_interval_vis'].item(), 0.)
        self.assertGreater(terms['depth_rank_ir'].item(), 0.)
        self.assertAlmostEqual(terms['depth_rank'].item(), .5*terms['depth_rank_ir'].item())
        (terms['depth_rank']+terms['depth_interval']).backward()
        self.assertEqual(pv.grad.abs().sum().item(), 0.)
        self.assertGreater(pi.grad.abs().sum().item(), 0.)
