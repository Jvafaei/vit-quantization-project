import unittest
from vit_quantization.cli import _build_parser

class SecondLayerNormInputOptionsTests(unittest.TestCase):
    def test_options(self):
        actions = {a.dest: a for a in _build_parser()._actions}
        self.assertEqual(actions['second_layernorm_input_bitwidth'].default, 16)
        self.assertEqual(tuple(actions['second_layernorm_input_requant_enable'].choices), ('enable', 'disable'))
        self.assertEqual(tuple(actions['second_layernorm_input_scaling_granularity'].choices), ('per_tensor', 'per_row'))
        self.assertEqual(tuple(actions['second_layernorm_input_scaling_mode'].choices), ('calibration', 'trainable'))
        self.assertNotIn('second_layernorm_input_clip_enable', actions)
