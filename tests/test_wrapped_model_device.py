"""Regression checks for device placement after wrapper installation."""
import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from vit_quantization import cli


class WrappedModelDeviceTests(unittest.TestCase):
    def test_final_wrapped_model_moves_before_evaluation(self):
        for device in ('cpu', 'cuda:1'):
            with self.subTest(device=device):
                original = Mock(name='original_model')
                wrapped = Mock(name='wrapped_model')
                wrapped.to.return_value = wrapped

                def evaluate(model, *args, **kwargs):
                    self.assertIs(model, wrapped)
                    wrapped.to.assert_called_once_with(device)
                    return None

                with patch.object(cli, 'load_vit_model', return_value=original), \
                     patch.object(cli, 'apply_quantization_wrappers', return_value=wrapped) as apply, \
                     patch.object(cli, 'evaluate_imagefolder_validation', side_effect=evaluate), \
                     contextlib.redirect_stdout(io.StringIO()):
                    _, model = cli.main([
                        '--model-name', 'deit_tiny',
                        '--first-layernorm-default-function', 'original',
                        '--second-layernorm-default-function', 'original',
                        '--softmax-default-function', 'original',
                        '--gelu-default-function', 'original',
                        '--apply-quantization-wrappers',
                        '--activate-all-quantization', 'enable',
                        '--device', device,
                        '--evaluate-validation', '--validation-dir', 'unused',
                        '--hide-parameter-table',
                    ])
                self.assertIs(model, wrapped)
                self.assertIs(apply.call_args.args[0], original)


if __name__ == '__main__':
    unittest.main()
