"""Reproducible synthetic comparison; run with Python and NumPy."""
import json
from pathlib import Path
import numpy as np


def matrix(rng, rows, cols):
    # Each column is normal with its own mean and standard deviation.
    std = np.geomspace(0.05, 5.0, cols)
    rng.shuffle(std)
    mean = rng.uniform(-2, 2, cols) * std
    return rng.normal(size=(rows, cols)) * std + mean


def quantize(x, bits, mode):
    qmax = 2**(bits - 1) - 1
    column = np.maximum(np.max(np.abs(x), axis=0), 1e-12) / qmax
    if mode == 'tensor':
        scale = np.array(np.max(column))
    elif mode == 'column':
        scale = column
    elif mode == 'power2':
        common = np.max(column)
        # Smallest common * 2**k scale covering each column's observed range.
        scale = common * 2.0**np.ceil(np.log2(column / common))
    else:
        raise ValueError(mode)
    code = np.clip(np.round(x / scale), -2**(bits-1), qmax)
    return code, scale


def run():
    results = []
    for bits in (4, 3):
        metrics = {mode: [] for mode in ('tensor', 'column', 'power2')}
        for seed in range(20):
            rng = np.random.default_rng(seed)
            a = matrix(rng, 256, 128)
            b = matrix(rng, 128, 64)
            reference = a @ b
            qb, sb = quantize(b, bits, 'column')
            for mode in metrics:
                qa, sa = quantize(a, bits, mode)
                reconstructed = (qa * sa) @ (qb * sb)
                # Explicit scaled accumulation verifies the contracted-axis scales.
                if seed == 0:
                    explicit = ((qa * sa) @ qb) * sb
                    np.testing.assert_allclose(explicit, reconstructed, rtol=1e-12, atol=1e-10)
                error = np.linalg.norm(reconstructed-reference) / np.linalg.norm(reference)
                cosine = np.sum(reconstructed*reference) / (np.linalg.norm(reconstructed)*np.linalg.norm(reference))
                metrics[mode].append((error, cosine))
        for mode, values in metrics.items():
            values = np.asarray(values)
            results.append(dict(bits=bits, method=mode,
                relative_error_percent_mean=float(100*values[:,0].mean()),
                relative_error_percent_std=float(100*values[:,0].std(ddof=1)),
                cosine_similarity_mean=float(values[:,1].mean())))
    return dict(trials=20, seeds=list(range(20)), a_shape=[256,128], b_shape=[128,64],
                column_std_range=[0.05,5.0], column_mean='uniform(-2,2) * column_std',
                quantization='signed symmetric; round to nearest; observed absolute maxima',
                power2='s_common=max(column_scales); s_j=s_common*2**ceil(log2(s_j_ideal/s_common))',
                results=results)


if __name__ == '__main__':
    result = run()
    destination = Path(__file__).with_name('column_scale_matmul_results.json')
    destination.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
