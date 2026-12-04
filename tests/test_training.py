"""Exercise actual notebook QAT settings with tiny synthetic datasets."""
import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from vit_quantization import training
from vit_quantization.quant_modules import I_ViT_layernorm, I_ViT_softmax_unsigned, I_ViT_gelu


class TrainingTests(unittest.TestCase):
    def test_integer_forwards_do_not_retain_diagnostics_or_build_graphs(self):
        for layer, shape, diagnostic in (
                (I_ViT_layernorm(torch.nn.LayerNorm(4)), (2, 4), 'x_int'),
                (I_ViT_softmax_unsigned(), (2, 4), 'exp_i'),
                (I_ViT_gelu(), (2, 4), 'i_exp')):
            with self.subTest(module=type(layer).__name__):
                x = torch.randn(*shape, requires_grad=True)
                layer.retain_intermediates = False
                with torch.no_grad():
                    expected = layer(x).clone()
                original = layer.forward
                def checked_forward(x, original=original):
                    self.assertFalse(torch.is_grad_enabled())
                    return original(x)
                layer.forward = checked_forward
                handles = training.install_training_surrogates(layer)
                result = layer(x)
                self.assertTrue(torch.equal(expected, result))
                self.assertFalse(hasattr(layer, diagnostic))
                (result * torch.arange(4)).sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(x.grad.abs().sum().item(), 0)
                for handle in handles:
                    handle.remove()

    def test_surrogate_preserves_forward_and_backpropagates(self):
        layer = I_ViT_layernorm(torch.nn.LayerNorm(4))
        x = torch.randn(2, 4, requires_grad=True)
        expected = layer(x).detach().clone()
        handles = training.install_training_surrogates(layer)
        result = layer(x)
        self.assertTrue(torch.equal(expected, result))
        (result * torch.arange(4)).sum().backward()
        self.assertGreater(x.grad.abs().sum().item(), 0)
        self.assertGreater(layer.layernorm.weight.grad.abs().sum().item(), 0)
        for handle in handles:
            handle.remove()

    def test_training_validation_and_save_modes(self):
        import sys
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / 'colab_quantized_inference.ipynb').read_text())
        tree = ast.parse(''.join(notebook['cells'][3]['source']))
        scope = dict(sys=sys, RUN_QUANTIZATION=root / 'run_quantization.py',
                     DEVICE='cpu', IMAGENET_ROOT=root, NUM_WORKERS=0)
        exec(compile(ast.Module(body=tree.body[:2], type_ignores=[]), '<cell4>', 'exec'), scope)
        argv = scope['command'][3:]
        argv.remove('--pretrained')
        argv += ['--num-classes', '2', '--eval-batch-size', '1']
        original_load, original_freeze = training.load_vit_model, training.freeze_observers
        snapshots = {}

        def load(*args, **kwargs):
            model = original_load(*args, **kwargs)
            snapshots['weight'] = model.patch_embed.proj.weight.detach().clone()
            return model

        def freeze(model):
            snapshots['observers'] = {n: b.clone() for n, b in model.named_buffers()
                                      if n.endswith('runtime_calibration_steps')}
            original_freeze(model)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for split in ('train', 'val'):
                for label, color in [('n00000001', (120, 80, 60)), ('n00000002', (30, 170, 90))]:
                    (p / split / label).mkdir(parents=True)
                    Image.new('RGB', (224, 224), color).save(p / split / label / 'a.jpg')
            for saving in (False, True):
                with patch.object(training, 'load_vit_model', side_effect=load), patch.object(
                        training, 'freeze_observers', side_effect=freeze):
                    model, config, metrics = training.train_from_validation_options(
                        argv, train_dir=p / 'train', validation_dir=p / 'val',
                        output_dir=p / 'outputs', epochs=3 if saving else 2, save_outputs=saving,
                        train_batch_size=1,
                        training_early_stop_batch=1 if saving else None,
                        training_early_stop_epoch=2 if saving else None)
                self.assertEqual(metrics['validation_images'], 2)
                self.assertEqual(len(metrics['training']), 2)
                for epoch in metrics['training']:
                    self.assertEqual(epoch['batches'], 1 if saving else 2)
                    self.assertEqual(epoch['images'], 1 if saving else 2)
                    self.assertEqual(epoch['validation_images'], 2)
                    self.assertGreaterEqual(epoch['validation_loss'], 0)
                    self.assertTrue(0 <= epoch['validation_top1_accuracy_percent'] <= 100)
                    self.assertEqual(epoch['validation_top5_accuracy_percent'], 100)
                self.assertEqual((p / 'outputs').exists(), saving)
                if saving:
                    self.assertFalse((p / 'outputs' / 'qat_checkpoint.pt').exists())
                    self.assertFalse((p / 'outputs' / 'qat_metrics.json').exists())
                    summary = (p / 'outputs' / 'Training_statistics.txt').read_text()
                    self.assertTrue(summary.startswith('Training parameters\nEpochs: 1\n'))
                    self.assertIn('Batches per epoch: 1\n', summary)
                    self.assertIn('Training samples per epoch: 1\n', summary)
                    self.assertIn('Learning rate: 1e-06\n', summary)
                    self.assertTrue(summary.endswith(training.format_training_statistics(
                        metrics['training'], {
                            'Epochs': 1,
                            'Batches per epoch': 1,
                            'Available training batches': 2,
                            'Training samples per epoch': 1,
                            'Validation samples per epoch': 2,
                            'Training batch size': 1,
                            'Validation batch size': 1,
                            'Learning rate': '1e-06',
                        }) + '\n'))
                    self.assertEqual(metrics['validation_loss'], metrics['training'][-1]['validation_loss'])
                    table = (p / 'outputs' / 'quantization_parameters.txt').read_text()
                    self.assertNotIn('training_early_stop_batch', table)
                    self.assertIn('input_bitwidth', table)
                    self.assertNotIn('AdamW', table)
                    self.assertNotIn('\x1b[', table)
                    self.assertFalse((p / 'outputs' / 'training_statistics.png').exists())
                    self.assertTrue((p / 'outputs' / 'accuracy_plot.png').exists())
                    self.assertFalse((p / 'outputs' / 'training_accuracy.png').exists())
                buffers = dict(model.named_buffers())
                self.assertTrue(snapshots['observers'])
                for name, before in snapshots['observers'].items():
                    self.assertTrue(torch.equal(before, buffers[name]), name)
                weights = [v for v in model.patch_embed.proj.parameters()
                           if v.shape == snapshots['weight'].shape]
                self.assertTrue(weights)
                self.assertFalse(torch.equal(weights[0].detach(), snapshots['weight']))
                self.assertEqual(config['model_input']['input_bitwidth'], 12)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
