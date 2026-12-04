import json
import tempfile
import unittest
from pathlib import Path
from vit_quantization.training import save_training_statistics
from vit_quantization.training_plot import save_best_validation_accuracy

class IncrementalStatisticsTests(unittest.TestCase):
    def test_setup_partial_completed_and_best_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'Training_statistics.txt'
            parameters = {'Epochs': 3}
            save_training_statistics(path, [], parameters)
            self.assertIn('Epochs: 3', path.read_text())
            partial = dict(epoch=1, loss=1.5, training_accuracy_percent=65)
            save_training_statistics(path, [partial], parameters)
            self.assertIn('pending', path.read_text())
            partial.update(validation_loss=1.2, validation_top1_accuracy_percent=70,
                           validation_top5_accuracy_percent=90)
            save_training_statistics(path, [partial], parameters)
            self.assertNotIn('pending', path.read_text())
            save_best_validation_accuracy([partial], root)
            worse = dict(partial, epoch=2, validation_top1_accuracy_percent=69)
            save_best_validation_accuracy([partial, worse], root)
            best = json.loads((root / 'best_validation_accuracy.json').read_text())
            self.assertEqual(best['epoch'], 1)
            self.assertEqual(best['validation_top1_accuracy_percent'], 70)
            self.assertEqual(list(root.glob('*.tmp')), [])
