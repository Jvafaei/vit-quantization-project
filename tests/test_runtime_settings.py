import os
import unittest
from unittest.mock import patch

from vit_quantization.runtime_settings import resolve_data_workers


class WorkerSettingsTests(unittest.TestCase):
    def resolve(self, env, affinity):
        with patch.dict(os.environ, env, clear=True), \
             patch.object(os, 'sched_getaffinity', return_value=set(range(affinity)), create=True):
            return resolve_data_workers()

    def test_allocation_budget(self):
        self.assertEqual(self.resolve({'SLURM_CPUS_PER_TASK': '12'}, 64), 11)
        self.assertEqual(self.resolve({'SLURM_CPUS_PER_TASK': '6'}, 64), 5)
        self.assertEqual(self.resolve({'SLURM_CPUS_PER_TASK': '1'}, 64), 0)

    def test_affinity_bounds_auto(self):
        self.assertEqual(self.resolve({'SLURM_CPUS_PER_TASK': '12'}, 4), 3)
        self.assertEqual(self.resolve({}, 4), 3)

    def test_explicit_overrides(self):
        self.assertEqual(self.resolve({'VIT_NUM_WORKERS': '8'}, 12), 8)
        self.assertEqual(self.resolve({'VIT_NUM_WORKERS': '0'}, 12), 0)

    def test_invalid_override(self):
        for value in ('-1', '1.5', 'many', ''):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.resolve({'VIT_NUM_WORKERS': value}, 12)
