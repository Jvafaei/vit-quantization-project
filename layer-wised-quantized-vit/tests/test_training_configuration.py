"""Complete file-based QAT configuration and notebook independence."""
import copy
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from vit_quantization.cli import _build_parser
from vit_quantization.training_configuration import load_training_configuration
from vit_quantization.configuration_snapshot import parse_configuration


ROOT = Path(__file__).resolve().parents[1]


class TrainingConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root / 'quantization-configurations'
        self.config = parse_configuration((ROOT / 'quantization-configurations').read_text())
        self.environment = {'VIT_NUM_WORKERS': '0', 'IMAGENET_ROOT': str(self.root / 'dataset'),
                            'VIT_OUTPUT_DIR': str(self.root / 'output'), 'VIT_PROJECT_DIR': str(self.root)}

    def load(self, config=None, **kwargs):
        self.path.write_text(json.dumps(self.config if config is None else config))
        with patch.dict(os.environ, self.environment, clear=True):
            return load_training_configuration(self.path, **kwargs)

    def test_theta_multiplier_passed_to_training(self):
        for value in (12.5, None):
            self.config['training']['theta_learning_rate_multiplier'] = value
            result = self.load()
            self.assertEqual(result['training']['theta_learning_rate_multiplier'], value)

    def test_scaling_multiplier_passed_to_training(self):
        for value in (20.0, None):
            self.config['training']['scaling_factor_learning_rate_multiplier'] = value
            result = self.load()
            self.assertEqual(result['training']['scaling_factor_learning_rate_multiplier'], value)

    def test_layerwise_batch_cap_default_and_override(self):
        self.config['layerwise']['enabled'] = True
        self.config['training'].pop('training_early_stop_batch',None)
        self.assertEqual(self.load()['training']['training_early_stop_batch'],1000)
        for cap in (25,None):
            self.config['training']['training_early_stop_batch'] = cap
            self.assertEqual(self.load()['training']['training_early_stop_batch'],cap)

    def test_finetune_epoch_configuration(self):
        self.config['layerwise'].pop('finetune_epochs',None)
        self.assertEqual(self.load()['training']['layerwise']['finetune_epochs'],5)
        self.config['layerwise']['finetune_epochs']=2
        self.assertEqual(self.load()['training']['layerwise']['finetune_epochs'],2)
        self.config['layerwise']['finetune_epochs']=0
        with self.assertRaises(ValueError):self.load()

    def test_layerwise_skip_flags(self):
        for key in ('skip_embedding_optimization','skip_output_layer_optimization'):
            self.config['layerwise'].pop(key,None)
            self.assertTrue(self.load()['training']['layerwise'][key])
            self.config['layerwise'][key]=True
            self.assertTrue(self.load()['training']['layerwise'][key])
            self.config['layerwise'][key]='true'
            with self.assertRaises(ValueError):self.load()
            self.config['layerwise'][key]=False

    def test_layerwise_training_modes(self):
        self.config['layerwise'].pop('training_mode',None)
        self.assertEqual(self.load()['training']['layerwise']['training_mode'],'layer_wise_train_freeze')
        self.config['layerwise']['training_mode']='layer_train_no_freeze'
        self.assertEqual(self.load()['training']['layerwise']['training_mode'],'layer_train_no_freeze')
        self.config['layerwise']['training_mode']='invalid'
        with self.assertRaises(ValueError):self.load()

    def test_complete_settings_and_runtime_resolution(self):
        result = self.load(cuda_available=True)
        args = _build_parser().parse_args(result['argv'])
        self.assertEqual(args.model_name, 'deit_tiny')
        self.assertNotIn('apply-quantization-wrappers', self.config['model'])
        self.assertTrue(args.apply_quantization_wrappers)
        self.assertEqual(args.device, 'cuda')
        self.assertEqual(args.eval_num_workers, 0)
        self.assertEqual(args.eval_batch_size, 32)
        self.assertEqual(result['training']['epochs'], self.config['training']['epochs'])
        self.assertEqual(result['training']['train_batch_size'], 128)
        self.assertEqual(result['training']['learning_rate'], 5e-7)
        self.assertEqual(result['training']['train_dir'], self.root / 'dataset/ILSVRC/Data/CLS-LOC/train')
        modes = [value for key, value in vars(args).items() if key.endswith('scaling_mode')]
        self.assertEqual(len(modes), 24)
        self.assertEqual(set(modes), {'trainable'})

    def test_independent_modes_and_relative_paths(self):
        self.config['quantization']['input-scaling-mode'] = 'calibration'
        self.config['runtime'].update(device='cpu', num_workers=3, output_directory='results')
        self.config['data']['dataset_root'] = 'data'
        result = self.load(cuda_available=True)
        args = _build_parser().parse_args(result['argv'])
        self.assertEqual(args.input_scaling_mode, 'calibration')
        self.assertEqual(args.q_scaling_mode, 'trainable')
        self.assertEqual(args.device, 'cpu')
        self.assertEqual(args.eval_num_workers, 3)
        self.assertEqual(result['dataset_root'], self.root / 'data')
        self.assertEqual(result['training']['output_dir'].parent, self.root / 'results')
        self.assertEqual(result['training']['output_dir'].name, 'Results')

    def test_run_folder_labels_and_metadata_only_granularity(self):
        self.config['global_quantization']['scaling-granuality-level'] = 'coarse graine'
        first = self.load()
        self.assertEqual(first['training']['output_dir'].parent, self.root / 'output')
        self.assertEqual(first['training']['output_dir'].name, 'Results')
        self.config['global_quantization']['scaling-granuality-level'] = 'fine grain'
        second = self.load()
        self.assertEqual(second['training']['output_dir'].name, 'Results')
        self.assertEqual(first['argv'], second['argv'])
        self.config['global_quantization']['scaling-granuality-level'] = 'invalid'
        with self.assertRaises(ValueError):
            self.load()

    def test_global_quantization_overrides(self):
        self.config['global_quantization'].update(scaling_mode='calibration', weight_bitwidth=4)
        args = _build_parser().parse_args(self.load()['argv'])
        modes = [value for key, value in vars(args).items() if key.endswith('scaling_mode')]
        weights = [value for key, value in vars(args).items() if key.endswith('_weight_bitwidth')]
        self.assertEqual(set(modes), {'calibration'})
        self.assertEqual(len(weights), 8)
        self.assertEqual(set(weights), {4})
        self.assertEqual(args.input_bitwidth, 4)

    def test_explicit_input_width_overrides_global(self):
        self.config['global_quantization']['weight_bitwidth'] = 4
        self.config['quantization']['input-bitwidth'] = 8
        args = _build_parser().parse_args(self.load()['argv'])
        self.assertEqual(args.input_bitwidth, 8)
        self.assertEqual(args.wq_weight_bitwidth, 4)

    def test_null_input_and_global_width_use_parser_default(self):
        self.config['global_quantization']['weight_bitwidth'] = None
        args = _build_parser().parse_args(self.load()['argv'])
        self.assertEqual(args.input_bitwidth, _build_parser().get_default('input_bitwidth'))

    def test_null_weight_override_preserves_individual_widths(self):
        self.config['global_quantization']['weight_bitwidth'] = None
        self.config['quantization']['wq-weight-bitwidth'] = 4
        args = _build_parser().parse_args(self.load()['argv'])
        self.assertEqual(args.wq_weight_bitwidth, 4)
        self.assertEqual(args.wk_weight_bitwidth, _build_parser().get_default('wk_weight_bitwidth'))

    def test_explicit_weight_width_overrides_global(self):
        self.config['global_quantization']['weight_bitwidth'] = 4
        self.config['quantization']['wq-weight-bitwidth'] = 8
        args = _build_parser().parse_args(self.load()['argv'])
        self.assertEqual(args.wq_weight_bitwidth, 8)
        self.assertEqual(args.wk_weight_bitwidth, 4)

    def test_explicit_trainable_overrides_global_calibration(self):
        self.config['global_quantization']['scaling_mode'] = 'calibration'
        self.config['quantization']['wq-weight-scaling-mode'] = 'trainable'
        args = _build_parser().parse_args(self.load()['argv'])
        self.assertEqual(args.wq_weight_scaling_mode, 'trainable')
        self.assertEqual(args.wk_weight_scaling_mode, 'calibration')

    def test_null_global_and_individual_use_parser_default(self):
        self.config['global_quantization']['scaling_mode'] = None
        args = _build_parser().parse_args(self.load()['argv'])
        self.assertEqual(args.input_scaling_mode, _build_parser().get_default('input_scaling_mode'))

    def test_invalid_global_overrides_are_rejected(self):
        for key, value in [('scaling_mode', 'invalid'), ('weight_bitwidth', True),
                           ('weight_bitwidth', 1), ('weight_bitwidth', 4.5)]:
            config = copy.deepcopy(self.config)
            config['global_quantization'][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.load(config)

    def test_no_save_launcher_override(self):
        self.environment['VIT_NO_SAVE'] = '1'
        self.config['runtime']['save_outputs'] = True
        self.assertFalse(self.load()['training']['save_outputs'])

    def test_fc2_requires_second_layernorm_input_requant(self):
        self.config['quantization']['second-layernorm-input-requant'] = 'disable'
        self.config['quantization']['mlp-fc2-output-requant'] = 'enable'
        with self.assertRaisesRegex(ValueError, 'mlp-fc2-output-requant.*requires.*second-layernorm-input-requant'):
            self.load()

    def test_missing_unknown_and_invalid_settings_are_rejected(self):
        for mutation in ('missing', 'unknown', 'invalid_boolean', 'invalid_workers'):
            config = copy.deepcopy(self.config)
            if mutation == 'missing':
                del config['quantization']['input-bitwidth']
            elif mutation == 'unknown':
                config['training']['typo'] = 1
            elif mutation == 'invalid_boolean':
                config['model']['pretrained'] = 'false'
            else:
                config['runtime']['num_workers'] = -1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.load(config)

    def test_last_cell_runs_without_previous_cell_variables(self):
        self.load()
        (self.root / 'quantization-configurations-ivit-similar').write_text(self.path.read_text())
        (self.root / 'dataset/val').mkdir(parents=True)
        notebook = json.loads((ROOT / 'colab_quantized_inference.ipynb').read_text())
        calls = []
        def train(argv, **kwargs):
            calls.append((argv, kwargs))
            return 'model', 'config', 'statistics'
        torch_stub = types.ModuleType('torch')
        torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
        training_stub = types.ModuleType('vit_quantization.training')
        training_stub.train_from_validation_options = train
        scope = {}
        with patch.dict(os.environ, self.environment, clear=True), patch.dict(
                'sys.modules', {'torch': torch_stub, 'vit_quantization.training': training_stub}), patch(
                'importlib.util.find_spec', return_value=object()):
            exec(compile(''.join(notebook['cells'][-1]['source']), '<last-cell>', 'exec'), scope)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]['epochs'], self.config['training']['epochs'])
        self.assertEqual(scope['trained_model'], 'model')
        self.assertNotIn('command', scope)


if __name__ == '__main__':
    unittest.main()
