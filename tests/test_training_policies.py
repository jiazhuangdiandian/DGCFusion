import tempfile
from pathlib import Path
import unittest
from train import train, parser
from common import load_checkpoint
from tests.fixtures import create_fixture


class TrainingPolicyTests(unittest.TestCase):
    def test_four_loss_and_gradient_combinations_train_and_record_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = create_fixture(temp)
            base = ['--vis-dir', str(root/'train/vi'), '--ir-dir', str(root/'train/ir'),
                '--cache-dir', str(root/'cache'), '--epochs', '1', '--batch-size', '2',
                '--crop-size', '16', '--dim', '8', '--branch-dim', '4', '--window', '3',
                '--blocks', '1', '1', '--heads', '2', '2', '--device', 'cpu', '--cpu-threads', '2',
                '--no-auto-depth', '--save-every', '0']
            for supervision in ('relation_interval', 'own_l1'):
                for policy in ('joint', 'fusion_priority'):
                    with self.subTest(supervision=supervision, policy=policy):
                        out = root/(supervision+'_'+policy)
                        train(parser().parse_args(base+['--run-dir', str(out),
                            '--pseudo-supervision', supervision, '--gradient-policy', policy]))
                        saved = load_checkpoint(out/'final_model.pth')
                        self.assertEqual(saved['train_config']['pseudo_supervision'], supervision)
                        self.assertEqual(saved['train_config']['gradient_policy'], policy)
                        metrics = saved['train_metrics']
                        if supervision == 'own_l1':
                            self.assertGreater(metrics['depth_value'], 0)
                            self.assertEqual(metrics['depth_rank'], 0)
                        else:
                            self.assertEqual(metrics['depth_value'], 0)
                            self.assertGreater(metrics['relation_support'], 0)
                        self.assertEqual('gradient_cos_after' in metrics, policy == 'fusion_priority')
                        if policy == 'fusion_priority':
                            self.assertGreaterEqual(metrics['gradient_cos_after'], -1e-5)


if __name__ == '__main__':
    unittest.main()
