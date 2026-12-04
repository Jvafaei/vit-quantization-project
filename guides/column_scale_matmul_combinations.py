"""Compare all quantizer pairs using the same synthetic matrices."""
import json
from pathlib import Path
import numpy as np
from column_scale_matmul_experiment import matrix, quantize


def run():
    methods = ('tensor', 'column', 'power2')
    results = []
    for bits in (4, 3):
        errors = {(a, b): [] for a in methods for b in methods}
        for seed in range(20):
            rng = np.random.default_rng(seed)
            a, b = matrix(rng, 256, 128), matrix(rng, 128, 64)
            reference = a @ b
            norm = np.linalg.norm(reference)
            aq = {mode: quantize(a, bits, mode) for mode in methods}
            bq = {mode: quantize(b, bits, mode) for mode in methods}
            for (am, bm), values in errors.items():
                qa, sa = aq[am]
                qb, sb = bq[bm]
                product = (qa * sa) @ (qb * sb)
                values.append(100 * np.linalg.norm(product-reference) / norm)
        for (am, bm), values in errors.items():
            results.append(dict(bits=bits, a_method=am, b_method=bm,
                                relative_error_percent_mean=float(np.mean(values)),
                                relative_error_percent_std=float(np.std(values, ddof=1))))
    return dict(trials=20, seeds=list(range(20)), a_shape=[256, 128],
                b_shape=[128, 64], output_quantization=False, results=results)


if __name__ == '__main__':
    results = run()
    Path(__file__).with_name('column_scale_matmul_combinations.json').write_text(
        json.dumps(results, indent=2)+'\n')
    for row in results['results']:
        print(row['bits'], row['a_method'], row['b_method'],
              round(row['relative_error_percent_mean'], 2))
