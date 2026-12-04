"""Compare synthetic matrix products, verifying integer-only accumulation."""
import json
from pathlib import Path
import numpy as np
from column_scale_matmul_experiment import matrix, quantize


def paired(a, b, bits):
    limit = 2**(bits-1)-1
    ar = np.maximum(np.max(np.abs(a), axis=0), 1e-12)
    br = np.maximum(np.max(np.abs(b), axis=1), 1e-12)
    output_scale = np.max(ar*br)/(limit*limit)
    sa = np.sqrt(output_scale*ar/br)
    sb = output_scale/sa
    qa = np.clip(np.round(a/sa), -2**(bits-1), limit).astype(np.int64)
    qb = np.clip(np.round(b/sb[:, None]), -2**(bits-1), limit).astype(np.int64)
    accumulator = qa @ qb
    assert np.issubdtype(accumulator.dtype, np.integer)
    product = accumulator*output_scale  # Decode for error measurement only.
    np.testing.assert_allclose(product, (qa*sa)@(qb*sb[:, None]), rtol=1e-12, atol=1e-10)
    return product


def run():
    methods = ('tensor_both', 'column_both', 'power2_column_both', 'paired_column_row')
    results = []
    for bits in (8,4,3):
        values = {m: [] for m in methods}
        for seed in range(30):
            rng = np.random.default_rng(seed)
            a = matrix(rng,256,128)
            b = rng.normal(size=(128,64))
            ref = a@b
            for method in methods:
                if method == 'paired_column_row':
                    product = paired(a,b,bits)
                else:
                    mode = {'tensor_both':'tensor','column_both':'column',
                            'power2_column_both':'power2'}[method]
                    qa,sa=quantize(a,bits,mode)
                    qb,sb=quantize(b,bits,mode)
                    if mode == 'tensor':
                        # This baseline also uses an ordinary integer MAC.
                        product = (qa.astype(np.int64)@qb.astype(np.int64))*(sa*sb)
                    else:
                        # Mathematical reference for independently scaled products.
                        # These baselines require scale alignment for integer deployment.
                        product = (qa*sa)@(qb*sb)
                error=np.linalg.norm(product-ref)/np.linalg.norm(ref)
                cosine=np.sum(product*ref)/(np.linalg.norm(product)*np.linalg.norm(ref))
                values[method].append((100*error,cosine))
        for method, observations in values.items():
            observations=np.array(observations)
            results.append(dict(bits=bits,method=method,
                relative_error_percent_mean=float(observations[:,0].mean()),
                relative_error_percent_std=float(observations[:,0].std(ddof=1)),
                cosine_similarity_mean=float(observations[:,1].mean())))
    return dict(trials=30,seeds=list(range(30)),a_shape=[256,128],b_shape=[128,64],
        a_distribution='column std geometrically spaced 0.05 to 5; mean uniform(-2,2)*std',
        b_distribution='all entries independent standard normal',
        quantization='signed symmetric, nearest rounding, observed absolute maxima, no output requantization',
        accumulator='int64 verification; int32 sufficient here: K*max_integer_magnitude**2 <= 2097152 at 8 bits',
        paired_runtime='integer codes multiplied and accumulated; one output scale used only to decode for error measurement',
        results=results)


if __name__=='__main__':
    result=run()
    Path(__file__).with_name('paired_scale_integer_matmul_results.json').write_text(json.dumps(result,indent=2)+'\n')
    for r in result['results']:
        print(r['bits'],r['method'],round(r['relative_error_percent_mean'],3),
              round(r['relative_error_percent_std'],3),round(r['cosine_similarity_mean'],5))
