import json
from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn
from vit_quantization.layernorm_progress import LayerNormProgress
from vit_quantization.quant_modules import LayerNormOutputRequantWrapper


class LayerNormProgressTests(unittest.TestCase):
    def model(self):
        model=nn.Module()
        model.blocks=nn.ModuleList([nn.Module(),nn.Module()])
        for block in model.blocks:
            for norm in ('norm1','norm2'):
                layer=LayerNormOutputRequantWrapper(nn.Identity(),dict(quantization_scheme='shared-scale-power-of-two',
                    exponent_bitwidth=4,layernorm_output_bitwidth=4,scaling_mode='trainable'))
                setattr(block,norm,layer)
                layer(torch.arange(1.,13.).reshape(1,1,12))
        return model

    def test_every_batch_updates_both_plots_and_scalar_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            model=self.model()
            tracker=LayerNormProgress(model,root/'Results')
            try:
                tracker.update(1,1)
                first=(root/'layernorm_channel_10_exponents.png').read_bytes()
                with torch.no_grad():
                    for block in model.blocks:
                        for module in (block.norm1,block.norm2):
                            module.channel_exponents[9].fill_(5)
                            module.learned_scales['shared_scaling_factor'].value.mul_(2)
                tracker.update(1,2)
                tracker.update(2,1)
                self.assertEqual(list(tracker.steps),[1.,2.,3.])
                self.assertEqual(len(tracker.figures),2)
                self.assertEqual(len(tracker.modules),4)
                self.assertEqual(len(tracker.figures[1][1]),4)
                self.assertTrue(all(len(ax.lines) == 2 for ax in tracker.figures[1][1]))
                for figure,_,lines,_ in tracker.figures:
                    self.assertEqual(len(lines),8 if 'exponents' in _ else 4)
                    for line in lines:self.assertEqual(len(line.get_xdata()),3)
                self.assertNotEqual(first,(root/'layernorm_channel_10_exponents.png').read_bytes())
                for name in ('layernorm_common_scaling_factors.png','layernorm_channel_10_exponents.png'):
                    self.assertTrue((root/name).read_bytes().startswith(b'\x89PNG'))
                    self.assertFalse((root/'Results'/name).exists())
                tracker.flush()
                rows=[json.loads(line) for line in (root/'Results/layernorm_quantization_history.jsonl').read_text().splitlines()]
                self.assertEqual(rows[0]['channel_index'],9)
                self.assertEqual(len(rows[0]['modules']),4)
                self.assertEqual(len(rows),4)
                self.assertEqual(rows[2]['channel_exponents'],[5]*4)
                self.assertEqual(rows[3]['epoch'],2)
                self.assertEqual(rows[3]['global_batch'],3)
            finally:tracker.close()
            self.assertIsNone(tracker.stream)
            self.assertFalse(tracker.figures)

    def test_activation_scales_and_unrounded_theta_are_saved_and_replottable(self):
        from vit_quantization.quant_modules import SoftmaxOutputRequantizer, GeluOutputRequantWrapper
        from vit_quantization.layernorm_progress import replot_history
        with tempfile.TemporaryDirectory() as directory:
            model = self.model()
            block = model.blocks[0]
            block.softmax = SoftmaxOutputRequantizer(dict(granularity='per_head', softmax_output_scaling_mode='trainable'))
            block.gelu = GeluOutputRequantWrapper(nn.GELU(), dict(scaling_mode='trainable'))
            block.softmax(torch.rand(1,3,4,4))
            block.gelu(torch.randn(1,4,12))
            tracker = LayerNormProgress(model, Path(directory)/'Results')
            with torch.no_grad():
                block.norm1.channel_exponents[9].fill_(2.25)
            tracker.update(1,1)
            softmax_figure = next(entry for entry in tracker.figures if entry[3] == 'softmax_common_scaling_factors.png')
            self.assertEqual(len(softmax_figure[1]), 3)
            for index, ax in enumerate(softmax_figure[1]):
                self.assertEqual(len(ax.lines), 1)
                self.assertEqual(ax.get_subplotspec().rowspan.start, 0)
                self.assertEqual(ax.get_subplotspec().colspan.start, index)
            tracker.close()
            path = Path(directory)/'Results/layernorm_quantization_history.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[1]['channel_thetas'][0], 2.25)
            self.assertEqual(rows[1]['channel_exponents'][0], 2)
            self.assertEqual(len(rows[1]['activation_scales']['blocks.0.softmax']), 3)
            self.assertEqual(len(rows[1]['activation_scales']['blocks.0.gelu']), 1)
            raw = path.read_bytes()
            replot_history(path)
            self.assertEqual(raw, path.read_bytes())
            for name in ('softmax_common_scaling_factors.png','gelu_common_scaling_factors.png'):
                self.assertTrue((Path(directory)/name).read_bytes().startswith(b'\x89PNG'))

    def test_future_layer_scales_remain_missing_until_initialized(self):
        from vit_quantization.quant_modules import SoftmaxOutputRequantizer
        from vit_quantization.layernorm_progress import replot_history
        with tempfile.TemporaryDirectory() as directory:
            model = nn.Module()
            model.blocks = nn.ModuleList([nn.Module()])
            model.blocks[0].softmax = SoftmaxOutputRequantizer(dict(granularity='per_head', softmax_output_scaling_mode='trainable'))
            tracker = LayerNormProgress(model, Path(directory)/'Results', allow_uninitialized=True)
            tracker.update(1,1,stage='earlier block')
            model.blocks[0].softmax(torch.rand(1,3,4,4))
            tracker.update(1,2,stage='current block')
            self.assertEqual(len(tracker.activation_histories['blocks.0.softmax']),3)
            tracker.close()
            path = Path(directory)/'Results/layernorm_quantization_history.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertIsNone(rows[1]['activation_scales']['blocks.0.softmax'])
            replot_history(path)

    def test_frozen_layer_stops_recording_and_trace_ends(self):
        with tempfile.TemporaryDirectory() as directory:
            model = self.model()
            tracker = LayerNormProgress(model,Path(directory)/'Results',allow_uninitialized=True)
            try:
                tracker.update(1,1,stage='block_01')
                for parameter in model.blocks[0].parameters():parameter.requires_grad_(False)
                tracker.update(1,2,stage='block_02')
                self.assertEqual(list(tracker.figures[0][2][0].get_xdata()),[1.])
                self.assertEqual(list(tracker.figures[0][2][2].get_xdata()),[1.,2.])
                path = Path(directory)/'Results/layernorm_quantization_history.jsonl'
                tracker.flush()
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                self.assertIsNone(rows[-1]['common_scales'][0])
            finally:tracker.close()

    def test_batch_capture_can_defer_plot_refresh_to_epoch_end(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            tracker=LayerNormProgress(self.model(),Path(directory)/'Results')
            try:
                with patch.object(tracker,'_render') as draw:
                    tracker.update(1,1,render=False)
                    tracker.update(1,2,render=False)
                    draw.assert_not_called()
                    self.assertEqual(len(tracker.steps),2)
                    tracker.render()
                    draw.assert_called_once()
            finally:tracker.close()

    def test_layernorm_figures_use_local_iteration_ranges_for_each_layer(self):
        with tempfile.TemporaryDirectory() as directory:
            model=self.model()
            tracker=LayerNormProgress(model,Path(directory)/'Results',allow_uninitialized=True)
            try:
                tracker.update(1,1,stage='block_01',render=False)
                for parameter in model.blocks[0].parameters():parameter.requires_grad_(False)
                tracker.update(1,2,stage='block_02',render=False)
                tracker.update(1,3,stage='block_02',render=False)
                tracker.render()
                for _, axes, lines, filename in tracker.figures:
                    if filename.startswith('layernorm_'):
                        self.assertEqual([ax.get_xlim() for ax in axes],[(0.,1.),(0.,1.),(0.,3.),(0.,3.)])
                        self.assertFalse(axes[0].get_shared_x_axes().joined(axes[0],axes[-1]))
                self.assertEqual(list(tracker.figures[0][2][0].get_xdata()),[1.])
            finally:tracker.close()

    def test_history_buffer_flushes_100_records_and_pending_values_on_close(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            tracker=LayerNormProgress(self.model(),root/'Results')
            path=root/'Results/layernorm_quantization_history.jsonl'
            try:
                with patch.object(tracker,'_create_figures'),patch.object(tracker,'_render'):
                    for batch in range(1,100):tracker.update(1,batch)
                    self.assertEqual(len(path.read_text().splitlines()),1)
                    tracker.update(1,100)
                    self.assertEqual(len(path.read_text().splitlines()),101)
                    tracker.update(1,101)
                    tracker.flush()  # Explicit epoch boundary.
                    self.assertEqual(len(path.read_text().splitlines()),102)
                    tracker.update(2,1)
            finally:tracker.close()
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows),103)
            self.assertEqual([row['global_batch'] for row in rows[1:]],list(range(1,103)))

    def test_independent_tight_y_limits_and_replot_preserves_data(self):
        from vit_quantization.layernorm_progress import replot_history
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            model=self.model()
            tracker=LayerNormProgress(model,root/'Results')
            try:
                tracker.update(1,1)
                with torch.no_grad():
                    for _,_,_,module in tracker.modules:
                        module.learned_scales['shared_scaling_factor'].value.mul_(1.0001)
                tracker.update(1,2)
                _, axes, lines, _ = tracker.figures[0]
                self.assertEqual(len(axes),4)
                for ax, history in zip(axes,tracker.scales):
                    self.assertEqual(len(ax.lines),1)
                    low,high=ax.get_ylim()
                    span=max(history)-min(history)
                    self.assertLess(low,min(history))
                    self.assertGreater(high,max(history))
                    self.assertAlmostEqual(high-low,1.2*span)
            finally:tracker.close()
            path=root/'Results/layernorm_quantization_history.jsonl'
            raw=path.read_bytes()
            replot_history(path)
            self.assertEqual(raw,path.read_bytes())
            self.assertTrue((root/'layernorm_common_scaling_factors.png').exists())

    def test_no_shared_quantizers_creates_no_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker=LayerNormProgress(nn.Linear(2,2),Path(directory)/'Results')
            tracker.update(1,1);tracker.close()
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_training_loop_records_every_completed_batch(self):
        from PIL import Image
        from vit_quantization.training import train_from_validation_options
        torch.set_num_threads(2)
        argv=['--model-name','deit_tiny','--num-classes','2','--device','cpu',
              '--first-layernorm-default-function','original','--second-layernorm-default-function','original',
              '--softmax-default-function','original','--gelu-default-function','original',
              '--apply-quantization-wrappers','--eval-num-workers','0','--eval-batch-size','2',
              '--hide-parameter-table']
        for prefix in ('first','second'):
            argv += ['--'+prefix+'-layernorm-output-quantization-scheme','shared-scale-power-of-two',
                     '--'+prefix+'-layernorm-output-scaling-mode','trainable']
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for split in ('train','val'):
                for category in ('a','b'):
                    path=root/split/category;path.mkdir(parents=True)
                    Image.new('RGB',(224,224),(120,80,50)).save(path/'image.png')
            train_from_validation_options(argv,train_dir=root/'train',validation_dir=root/'val',
                output_dir=root/'run/Results',epochs=1,learning_rate=1e-6,train_batch_size=1,save_outputs=True)
            rows=[json.loads(line) for line in (root/'run/Results/layernorm_quantization_history.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),3)
            self.assertEqual(len(rows[0]['modules']),24)
            self.assertEqual(rows[-1]['global_batch'],2)
            for row in rows[1:]:
                self.assertEqual(len(row['common_scales']),24)
                self.assertEqual(len(row['channel_exponents']),24)
            self.assertIn('Theta learning rate: 0.001', (root/'run/Results/Training_statistics.txt').read_text())
            self.assertTrue((root/'run/layernorm_common_scaling_factors.png').exists())
            self.assertTrue((root/'run/layernorm_channel_10_exponents.png').exists())

    def test_residual_wrapped_block_names(self):
        model=self.model()
        for index,block in enumerate(list(model.blocks)):
            container=nn.Module();container.block=block;model.blocks[index]=container
        with tempfile.TemporaryDirectory() as directory:
            tracker=LayerNormProgress(model,Path(directory)/'Results')
            self.assertEqual(len(tracker.modules),4)
            tracker.close()
