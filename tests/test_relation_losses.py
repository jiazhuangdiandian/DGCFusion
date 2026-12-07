import unittest

import torch

from task_losses import dual_depth_task_loss


class RelationLossTests(unittest.TestCase):
    def depth(self, values, requires_grad=False):
        return torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, -1).requires_grad_(requires_grad)

    def loss(self, pv, pi, vis, ir, mv=None, mi=None, **settings):
        aux = dict(depth_predictions_vis=pv, depth_predictions_ir=pi,
            valid_vis=torch.ones_like(vis, dtype=torch.bool) if mv is None else mv,
            valid_ir=torch.ones_like(ir, dtype=torch.bool) if mi is None else mi)
        return dual_depth_task_loss(aux, dict(depth_vis=vis, depth_ir=ir), **settings)

    def test_opposite_teachers_train_distinct_heads_without_agreement(self):
        vis, ir = self.depth([.1, .9], True), self.depth([.9, .1], True)
        pv, pi = self.depth([.5, .5], True), self.depth([.5, .5], True)
        terms = self.loss((pv,), (pi,), vis, ir)
        self.assertAlmostEqual(terms['depth_rank'].item(), .02, places=6)
        self.assertEqual(terms['relation_support_vis'].item(), 1.)
        self.assertEqual(terms['relation_support_ir'].item(), 1.)
        self.assertNotIn('relation_conflict', terms)
        (terms['depth_rank']+terms['depth_interval']).backward()
        self.assertLess(pv.grad[0, 0, 0, 1].item(), 0.)
        self.assertGreater(pi.grad[0, 0, 0, 1].item(), 0.)
        self.assertIsNone(vis.grad)
        self.assertIsNone(ir.grad)

    def test_changing_other_teacher_cannot_change_own_head_loss(self):
        vis, ir = self.depth([.1, .9]), self.depth([.9, .1])
        pv, pi = self.depth([.3, .7]), self.depth([.3, .7])
        first = self.loss((pv,), (pi,), vis, ir)
        second = self.loss((pv,), (pi,), vis, 1-ir)
        for key in ('depth_rank_vis', 'depth_interval_vis', 'relation_support_vis'):
            self.assertTrue(torch.equal(first[key], second[key]))
        self.assertGreater(first['depth_rank_ir'].item(), second['depth_rank_ir'].item())

    def test_uncertain_order_is_not_an_equality_target(self):
        vis, ir = self.depth([.4, .41]), self.depth([.1, .9])
        pv, pi = self.depth([.8, .2], True), self.depth([.3, .7], True)
        terms = self.loss((pv,), (pi,), vis, ir)
        self.assertEqual(terms['depth_rank_vis'].item(), 0.)
        self.assertEqual(terms['relation_support_vis'].item(), 0.)
        terms['depth_rank_vis'].backward()
        self.assertEqual(pv.grad.abs().sum().item(), 0.)

    def test_own_tolerance_band_does_not_allow_whole_cross_teacher_span(self):
        vis, ir = self.depth([.2, .2]), self.depth([.8, .8])
        inside = self.loss((self.depth([.18, .22]),), (self.depth([.78, .82]),), vis, ir)
        self.assertEqual(inside['depth_interval'].item(), 0.)
        middle = self.loss((self.depth([.5, .5]),), (self.depth([.5, .5]),), vis, ir)
        self.assertAlmostEqual(middle['depth_interval'].item(), .27, places=6)
        self.assertEqual(middle['depth_value'].item(), 0.)
        self.assertEqual(middle['depth_grad'].item(), 0.)

    def test_support_is_normalized_by_all_valid_candidates(self):
        teacher = self.depth([0., .01, 1.])
        flat = self.depth([.5, .5, .5])
        terms = self.loss((flat,), (flat,), teacher, teacher)
        # Two adjacent and one offset-2 pair; the first adjacent pair is
        # uncertain, but remains in the candidate denominator.
        self.assertAlmostEqual(terms['relation_support'].item(), 2/3, places=6)
        self.assertAlmostEqual(terms['depth_rank'].item(), .02*2/3, places=6)
        self.assertFalse(terms['relation_support'].requires_grad)

    def test_masks_apply_to_both_endpoints_without_half_weight(self):
        teacher = self.depth([.1, .9])
        flat = self.depth([.5, .5])
        invalid = torch.zeros_like(teacher, dtype=torch.bool)
        terms = self.loss((flat,), (flat,), teacher, teacher, mi=invalid)
        self.assertAlmostEqual(terms['depth_rank_vis'].item(), .02, places=6)
        self.assertEqual(terms['depth_rank_ir'].item(), 0.)
        # The aggregate averages two task losses; the valid own task itself
        # retains full weight and never uses the other teacher's validity.
        self.assertAlmostEqual(terms['depth_rank'].item(), .01, places=6)
        half_mask = torch.tensor([[[[True, False]]]])
        isolated = self.loss((flat,), (flat,), teacher, teacher, half_mask, half_mask)
        self.assertEqual(isolated['depth_rank'].item(), 0.)
        self.assertEqual(isolated['relation_support'].item(), 0.)

    def test_each_stage_is_supervised_and_losses_are_stage_averages(self):
        vis, ir = self.depth([.1, .4, .9], True), self.depth([.9, .5, .1], True)
        pv = tuple(self.depth([.5, .5, .5], True) for _ in range(3))
        pi = tuple(self.depth([.5, .5, .5], True) for _ in range(2))
        terms = self.loss(pv, pi, vis, ir)
        single = self.loss(pv[:1], pi[:1], vis, ir)
        self.assertTrue(torch.equal(terms['depth_rank'], single['depth_rank']))
        (terms['depth_rank']+terms['depth_interval']).backward()
        for prediction in pv+pi:
            self.assertTrue(torch.isfinite(prediction.grad).all())
            self.assertGreater(prediction.grad.abs().max().item(), 0.)
        self.assertIsNone(vis.grad)
        self.assertIsNone(ir.grad)

    def test_offset_four_and_diagonal_relations(self):
        teacher = torch.zeros(1, 1, 5, 5)
        teacher[0, 0, 4, 4] = 1.
        mask = torch.zeros_like(teacher, dtype=torch.bool)
        mask[0, 0, 0, 0] = mask[0, 0, 4, 4] = True
        flat = torch.full_like(teacher, .5, requires_grad=True)
        terms = self.loss((flat,), (flat,), teacher, teacher, mask, mask)
        self.assertAlmostEqual(terms['depth_rank'].item(), .02, places=6)
        self.assertEqual(terms['relation_support'].item(), 1.)
        terms['depth_rank'].backward()
        self.assertGreater(flat.grad[0, 0, 0, 0].item(), 0.)
        self.assertLess(flat.grad[0, 0, 4, 4].item(), 0.)

    def test_single_pixel_nonfinite_values_and_input_validation(self):
        teacher, pred = self.depth([.2]), self.depth([.21], True)
        terms = self.loss((pred,), (pred,), teacher, teacher)
        self.assertEqual(terms['depth_rank'].item(), 0.)
        self.assertEqual(terms['depth_interval'].item(), 0.)
        for settings in ({'order_epsilon': -1.}, {'order_margin': float('nan')},
                         {'anchor_tolerance': float('inf')}, {'supervision': 'mean_l1'}):
            with self.assertRaises(ValueError):
                self.loss((pred,), (pred,), teacher, teacher, **settings)
        with self.assertRaises(ValueError):
            self.loss((), (pred,), teacher, teacher)
        with self.assertRaises(ValueError):
            self.loss((self.depth([.2, .3]),), (pred,), teacher, teacher)


if __name__ == '__main__':
    unittest.main()
