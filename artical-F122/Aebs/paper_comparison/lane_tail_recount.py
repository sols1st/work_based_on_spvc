"""Recount registered lane-tail metrics from paired per-trajectory records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    a = p.parse_args()
    arms = ('old','ours','hybrid','spvt_bound','spvt_safety')
    data, rows = {}, {}
    for k in arms:
        folder = a.root / k
        trace = folder / 'test.npz'
        with np.load(trace) as z:
            data[k] = {n:z[n] for n in z.files}
        rows[k] = json.loads((folder/'summary.json').read_text())
        rows[k]['test_sha256'] = hashlib.sha256(trace.read_bytes()).hexdigest()
    reference = data['hybrid']['states'][:,0]
    cert = json.loads((a.root/'sbc'/'certificate.json').read_text())
    assert cert['passed'] and all(d['actual_witnesses']==d['unresolved']==0 for d in cert['checks'])
    n = len(reference)
    indices = np.random.default_rng(20261207017).integers(0,n,(6000,n))
    comparisons = {}
    for k in arms:
        d = data[k]
        np.testing.assert_array_equal(d['states'][:,0],reference)
        e = abs(d['states'][:,:,0])
        tail = e[:,120:161].max(1)
        end = e[:,160]
        r = rows[k]
        assert abs(np.quantile(end,.95) - r['end_p95_cm']) < 1e-6
        assert abs(np.quantile(tail,.95) - r['peak_after6_p95_through8_cm']) < 1e-6
        for metric, values in [('e_8s',end),('peak_6_to_8s',tail)]:
            h = abs(data['hybrid']['states'][:,:,0])
            h = h[:,160] if metric=='e_8s' else h[:,120:161].max(1)
            difference = np.quantile(h[indices],.95,axis=1) - np.quantile(values[indices],.95,axis=1)
            comparisons.setdefault(k,{})[metric] = dict(
                p95_diff_cm=float(np.quantile(h,.95)-np.quantile(values,.95)),
                pair_bootstrap_ci95_cm=np.quantile(difference,[.025,.975]).tolist())
        if k in ('ours','hybrid'):
            with np.load(a.root/k/'calibration.npz') as cal:
                score = np.max(abs(cal['observation_residual']),axis=(1,2))
            q = float(np.sort(score)[189])
            c = json.loads((a.root/k/'contract.json').read_text())
            assert len(score)==c['n']==199 and c['rank']==190 and q==c['q']
            obs = np.max(abs(d['observation_residual']),axis=(1,2))
            assert int((obs<=q).sum())==r['in_tube']
            r['q_cp']=q
            assert q <= cert['verification']['radius'] and c['source']['actor.pt']==cert['actor_sha256']
            r['certified_support_radius']=cert['verification']['radius']
            r['in_certified_support']=int((obs<=r['certified_support_radius']).sum())
    (a.root/'recount.json').write_text(json.dumps(dict(rows=rows,hybrid_minus=comparisons),indent=2)+'\n')


if __name__ == '__main__':
    main()
