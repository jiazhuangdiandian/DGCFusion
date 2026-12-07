import unittest
import torch
from model.system import DualStreamCoupledFusionDepth


class CouplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model(self, **kwargs):
        settings = dict(dim=8, branch_dim=4, num_blocks=(2, 1), heads=(2, 2),
            refine_blocks=1, window=3, coupling_blocks=2, attention_grid=3,
            cross_window=4)
        settings.update(kwargs)
        return DualStreamCoupledFusionDepth(**settings)

    def inputs(self):
        torch.manual_seed(72)
        vis, ir = torch.rand(2, 3, 9, 11), torch.rand(2, 1, 9, 11)
        dv, di = torch.rand_like(ir), torch.rand_like(ir)
        valid = torch.ones_like(ir, dtype=torch.bool)
        return vis, ir, dv, di, valid, valid

    def has_grad(self, module):
        return any(p.grad is not None and p.grad.abs().max().item() > 0
                   for p in module.parameters())

    def test_image_objective_reaches_both_depth_tasks_and_heads(self):
        torch.manual_seed(51)
        model = self.model()
        output, _, aux = model(*self.inputs(), return_aux=True)
        for name in ('vis', 'ir'):
            aux['depth_pred_'+name].retain_grad()
        output.square().mean().backward()
        for name, encoder in [('vis', model.vis_encoder), ('ir', model.ir_encoder)]:
            self.assertTrue(self.has_grad(encoder.depth_stem), name)
            self.assertTrue(self.has_grad(encoder.depth_head), name)
            self.assertGreater(aux['depth_pred_'+name].grad.abs().max().item(), 0)

    def test_depth_task_reaches_own_and_other_image_encoder_after_exchange(self):
        for name in ('vis', 'ir'):
            torch.manual_seed(52)
            model = self.model()
            _, _, aux = model(*self.inputs(), return_aux=True)
            aux['depth_pred_'+name].square().mean().backward()
            self.assertTrue(self.has_grad(model.vis_encoder.image_stem), name)
            self.assertTrue(self.has_grad(model.ir_encoder.image_stem), name)
            self.assertTrue(self.has_grad(model.cross_exchange[0]), name)

    def test_disabling_exchange_cuts_cross_modal_depth_gradient(self):
        model = self.model(cross_modal_mode='none')
        _, _, aux = model(*self.inputs(), return_aux=True)
        aux['depth_pred_vis'].square().mean().backward()
        self.assertTrue(self.has_grad(model.vis_encoder.image_stem))
        self.assertFalse(self.has_grad(model.ir_encoder))

    def test_first_stage_is_modality_specific_before_cross_exchange(self):
        model = self.model().eval()
        vis, ir, dv, di, mv, mi = self.inputs()
        with torch.no_grad():
            _, _, first = model(vis, ir, dv, di, mv, mi, True)
            _, _, changed = model(vis, 1-ir, dv, 1-di, mv, mi, True)
        self.assertTrue(torch.equal(first['depth_predictions_vis'][0], changed['depth_predictions_vis'][0]))
        self.assertGreater((first['depth_pred_vis']-changed['depth_pred_vis']).abs().max().item(), 1e-7)

    def test_disabling_depth_to_image_cuts_all_depth_task_image_paths(self):
        for mode in ('fusion_to_depth', 'none'):
            model = self.model(coupling_mode=mode)
            output, _, aux = model(*self.inputs(), return_aux=True)
            output.mean().backward()
            for encoder in (model.vis_encoder, model.ir_encoder):
                self.assertFalse(self.has_grad(encoder.depth_stem), mode)
                self.assertFalse(self.has_grad(encoder.depth_head), mode)
            self.assertTrue(self.has_grad(model.vis_encoder.image_stem), mode)

    def test_disabling_image_to_depth_cuts_image_encoder_task_gradient(self):
        for mode in ('depth_to_fusion', 'none'):
            model = self.model(coupling_mode=mode)
            _, _, aux = model(*self.inputs(), return_aux=True)
            (aux['depth_pred_vis'].mean()+aux['depth_pred_ir'].mean()).backward()
            self.assertFalse(self.has_grad(model.vis_encoder.image_stem), mode)
            self.assertFalse(self.has_grad(model.ir_encoder.image_stem), mode)
            self.assertTrue(self.has_grad(model.vis_encoder.depth_stem), mode)

    def test_depth_task_stems_receive_only_own_images(self):
        model = self.model(coupling_mode='none', cross_modal_mode='none').eval()
        self.assertEqual(model.vis_encoder.depth_stem[0].in_channels, 3)
        self.assertEqual(model.ir_encoder.depth_stem[0].in_channels, 1)
        vis, ir, dv, di, mv, mi = self.inputs()
        with torch.no_grad():
            _, _, original = model(vis, ir, dv, di, mv, mi, True)
            _, _, changed = model(vis, ir, 1-dv, 1-di, mv, mi, True)
        for name in ('vis', 'ir'):
            self.assertTrue(torch.equal(original['depth_pred_'+name], changed['depth_pred_'+name]))
        self.assertNotIn('depth_fused', original)
        self.assertNotIn('depth_weights', original)

    def test_decoder_has_no_depth_task_gradient_path(self):
        model = self.model()
        _, _, aux = model(*self.inputs(), return_aux=True)
        (aux['depth_pred_vis'].mean()+aux['depth_pred_ir'].mean()).backward()
        self.assertFalse(self.has_grad(model.DIDF_Decoder))


if __name__ == '__main__':
    unittest.main()
