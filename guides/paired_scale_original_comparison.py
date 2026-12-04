"""Paired-scale comparison on the original experiment's exact inputs."""
import json
from pathlib import Path
import numpy as np
from column_scale_matmul_experiment import matrix, quantize
from paired_scale_integer_matmul import paired


def run():
    methods = ('tensor', 'column', 'power2', 'paired_column_row')
    results = []
    for bits in (4, 3):
        measurements = {method: [] for method in methods}
        for seed in range(20):
            rng = np.random.default_rng(seed)
            a = matrix(rng, 256, 128)
            b = matrix(rng, 128, 64)
            reference = a @ b
            qb, sb = quantize(b, bits, 'column')
            for method in methods:
                if method == 'paired_column_row':
                    product = paired(a, b, bits)
                else:
                    qa, sa = quantize(a, bits, method)
                    product = (qa * sa) @ (qb * sb)
                error = 100*np.linalg.norm(product-reference)/np.linalg.norm(reference)
                cosine = np.sum(product*reference)/(np.linalg.norm(product)*np.linalg.norm(reference))
                measurements[method].append((error, cosine))
        for method, observations in measurements.items():
            values = np.array(observations)
            results.append(dict(bits=bits, method=method,
                relative_error_percent_mean=float(values[:,0].mean()),
                relative_error_percent_std=float(values[:,0].std(ddof=1)),
                cosine_similarity_mean=float(values[:,1].mean())))
    return dict(trials=20,seeds=list(range(20)),a_shape=[256,128],b_shape=[128,64],
                inputs='identical to column_scale_matmul_experiment.py; both matrices have heterogeneous normal columns',
                baseline_b_quantization='per_column',paired_b_quantization='paired per_row',
                results=results)


if __name__ == '__main__':
    result=run()
    Path(__file__).with_name('paired_scale_original_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    original=json.loads(Path(__file__).with_name('column_scale_matmul_results.json').read_text())
    for row in result['results']:
        if row['method'] != 'paired_column_row':
            before=next(r for r in original['results'] if r['bits']==row['bits'] and r['method']==row['method'])
            np.testing.assert_allclose(row['relative_error_percent_mean'],before['relative_error_percent_mean'],rtol=1e-12)
        print(row['bits'],row['method'],round(row['relative_error_percent_mean'],3),
              round(row['relative_error_percent_std'],3),round(row['cosine_similarity_mean'],5))
