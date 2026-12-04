"""Persistent integer snapshots must not chain autograd graphs across batches."""
import unittest
import torch
from vit_quantization.quant_modules import ViTQuantWeightWrapper, ViTQuantQKVWeightWrapper


class BufferGraphTests(unittest.TestCase):
    def test_repeated_backward_keeps_buffers_graph_free(self):
        config = {'weight_bitwidth': 12, 'weight_scaling_mode': 'calibration'}
        modules = [ViTQuantWeightWrapper(torch.nn.Linear(4, 4), config),
                   ViTQuantQKVWeightWrapper(torch.nn.Linear(4, 12), config, config, config)]
        for module in modules:
            with self.subTest(wrapper=type(module).__name__):
                optimizer = torch.optim.AdamW(module.parameters(), lr=1e-4)
                before = module.weight.detach().clone()
                for _ in range(40):
                    optimizer.zero_grad(set_to_none=True)
                    module(torch.randn(2, 4)).square().mean().backward()
                    self.assertGreater(module.weight.grad.abs().sum().item(), 0)
                    optimizer.step()
                    for name, buffer in module.named_buffers():
                        self.assertIsNone(buffer.grad_fn, name)
                        self.assertFalse(buffer.requires_grad, name)
                self.assertFalse(torch.equal(before, module.weight.detach()))


if __name__ == '__main__':
    unittest.main()
