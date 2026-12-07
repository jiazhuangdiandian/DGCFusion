import unittest
import torch
from model.window_exchange import WindowCrossAttention, WindowCrossModalExchange


class WindowExchangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_partition_restore_odd_grid_and_tiny_images(self):
        module = WindowCrossAttention(4, 2, heads=2, window_size=4)
        for size in ((2, 3), (7, 9), (8, 8)):
            feature = torch.rand(2, 4, *size)
            tokens, meta = module._partition(feature)
            self.assertTrue(torch.equal(feature, module._restore(tokens, meta)))
            query = torch.rand(2, 6, *size)
            output = module(query, query, feature)
            self.assertEqual(output.shape, feature.shape)
            self.assertTrue(torch.isfinite(output).all())

    def test_padding_keys_are_masked(self):
        torch.manual_seed(43)
        module = WindowCrossAttention(4, 2, heads=2, window_size=2)
        query, keys = torch.rand(1, 4, 6), torch.rand(1, 4, 6)
        values = torch.rand(1, 4, 4)
        valid = torch.tensor([[True, True, False, False]])
        first = module._attend(query, keys, values, valid)
        changed_keys, changed_values = keys.clone(), values.clone()
        changed_keys[:, 2:] = torch.randn_like(changed_keys[:, 2:])*1e4
        changed_values[:, 2:] = torch.randn_like(changed_values[:, 2:])*1e4
        changed = module._attend(query, changed_keys, changed_values, valid)
        self.assertTrue(torch.equal(first, changed))

    def test_values_are_only_other_image_and_updates_are_parallel(self):
        module = WindowCrossModalExchange(4, 2, heads=2, window_size=4)
        fv, fi = torch.rand(1, 4, 5, 7), torch.rand(1, 4, 5, 7)
        gv, gi = torch.rand(1, 2, 5, 7), torch.rand(1, 2, 5, 7)
        vdesc, idesc = torch.cat((fv, gv), 1), torch.cat((fi, gi), 1)
        expected_v = fv+module.to_vis(vdesc, idesc, fi)
        expected_i = fi+module.to_ir(idesc, vdesc, fv)
        actual_v, actual_i = module(fv, fi, gv, gi)
        self.assertTrue(torch.equal(actual_v, expected_v))
        self.assertTrue(torch.equal(actual_i, expected_i))
        no_value_update = module.to_vis(vdesc, idesc, torch.zeros_like(fi))
        self.assertEqual(no_value_update.abs().max().item(), 0)

    def test_geometry_mode_uses_depth_for_correspondence_only(self):
        torch.manual_seed(44)
        module = WindowCrossModalExchange(4, 2, heads=2, window_size=4)
        fv, fi = torch.rand(1, 4, 5, 7), torch.rand(1, 4, 5, 7)
        gv = torch.rand(1, 2, 5, 7, requires_grad=True)
        gi = torch.rand(1, 2, 5, 7, requires_grad=True)
        v, i = module(fv, fi, gv, gi)
        (v.square().mean()+i.square().mean()).backward()
        self.assertGreater(gv.grad.abs().max().item(), 0)
        self.assertGreater(gi.grad.abs().max().item(), 0)
        ordinary_v, ordinary_i = module(fv, fi, gv, gi, mode='image_only')
        changed_v, changed_i = module(fv, fi, 1-gv, 1-gi, mode='image_only')
        self.assertTrue(torch.equal(ordinary_v, changed_v))
        self.assertTrue(torch.equal(ordinary_i, changed_i))
        same_v, same_i = module(fv, fi, gv, gi, mode='none')
        self.assertIs(same_v, fv)
        self.assertIs(same_i, fi)


if __name__ == '__main__':
    unittest.main()
