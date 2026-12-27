"""Corrected resampled t-test (Nadeau and Bengio) for the paired comparisons of Table 6.

Reads results/insdn/rev2_runs.csv and prints mean difference, 95% interval and p for raw and calibrated Macro-F1.
The variance factor 1/n is replaced by 1/n + n_test/n_train, here 1/n + 0.20/0.64.
rev2_tests.csv holds the ordinary paired t-tests written by the notebook; the paper reports the values below.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

RHO = 0.20 / 0.64
HERE = os.path.dirname(os.path.abspath(__file__))
D = pd.read_csv(os.path.join(HERE, 'results', 'insdn', 'rev2_runs.csv'))
D = D[(D.dataset == 'InSDN') & (D.split_type == 'flow') & (D['mode'] == 'std') & (D['drop'] == 'none')
      & (D.shufsub == 0) & (D.remap == 0)]


def series(variant, key, calib, loss='ce'):
    q = D[(D.variant == variant) & (D.key == key) & (D.calib == calib) & (D.loss == loss)]
    s = q.set_index('seed').macro_f1.sort_index()
    assert s.index.is_unique, (variant, key, calib, loss)
    return s


def corrected(a, b):
    d = (b - a).dropna(); n = len(d)
    se = d.std() * np.sqrt(1 / n + RHO); h = stats.t.ppf(0.975, n - 1) * se
    return n, d.mean(), d.mean() - h, d.mean() + h, 2 * stats.t.sf(abs(d.mean() / se), n - 1)


ROWS = [('Node key: IP+Proto+Port -> IP', ('V5', 'paper'), ('V5', 'ip')),
        ('  same, without SubnetAgg', ('V6', 'paper'), ('V6', 'ip')),
        ('LightGBM -> D-Hier., IP', ('LGBM', 'edge'), ('V5', 'ip')),
        ('LightGBM -> D-Hier., IP+Proto+Port', ('LGBM', 'edge'), ('V5', 'paper')),
        ('Random Forest -> D-Hier., IP', ('RF', 'edge'), ('V5', 'ip')),
        ('Adding SubnetAgg, IP', ('V6', 'ip'), ('V5', 'ip')),
        ('Adding SubnetAgg, IP+Proto+Port', ('V6', 'paper'), ('V5', 'paper'))]
for name, x, y in [('V1 -> V2 (adds ResNorm)', 'V1', 'V2'), ('V2 -> V4 (adds SubnetAgg)', 'V2', 'V4'),
                   ('V5 -> V2', 'V5', 'V2'), ('V5 -> V7', 'V5', 'V7'), ('E-GraphSAGE -> D-Hier.', 'EGS', 'V5')]:
    ROWS += [(f'{name}, IP', (x, 'ip'), (y, 'ip')), (f'{name}, IP+Proto+Port', (x, 'paper'), (y, 'paper'))]
ROWS += [('CE -> sqrt sampling, IP', ('V5', 'ip'), ('V5', 'ip', 'ce+sqrt')),
         ('CE -> sqrt sampling, IP+Proto+Port', ('V5', 'paper'), ('V5', 'paper', 'ce+sqrt')),
         ('Node key: IP -> IP-free', ('V5', 'ip'), ('V5', 'noip'))]

for name, A, B in ROWS:
    out = []
    for c in ('raw', 'cal'):
        a, b = series(*A[:2], c, *A[2:]), series(*B[:2], c, *B[2:])
        n, m, lo, hi, p = corrected(a, b)
        out.append(f'{c} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.3f}')
    print(f'{name:<44} n={n:<3}' + ' | '.join(out))

# ---- additional run: Table S9 and the trees with IP-key node features (Table 5, Section 3.1)
X = pd.read_csv(os.path.join(HERE, 'results', 'insdn_extra', 'rev2_runs.csv'))


def extra(variant, key, calib):
    s = X[(X.variant == variant) & (X.key == key) & (X.calib == calib)].set_index('seed').macro_f1.sort_index()
    assert s.index.is_unique and len(s), (variant, key, calib)
    return s


print('\nAdditional run (V2r: residual connections only, V2n: Layer Normalisation only)')
NODE = 'edge+node[ip]'
EX = [(f'{x} -> {y}, {k}', lambda c, x=x, k=k: extra(x, k, c), lambda c, y=y, k=k: extra(y, k, c))
      for k in ('paper', 'ip') for x, y in (('V1', 'V2r'), ('V1', 'V2n'), ('V1', 'V2'), ('V2n', 'V2'), ('V2r', 'V2'))]
for m in ('RF', 'LGBM'):
    EX += [(f'{m}: edge -> edge + IP-key nodes', lambda c, m=m: series(m, 'edge', c), lambda c, m=m: extra(m, NODE, c)),
           (f'{m} + IP-key nodes -> D-Hier., IP', lambda c, m=m: extra(m, NODE, c), lambda c: series('V5', 'ip', c))]
for name, A, B in EX:
    out = []
    for c in ('raw', 'cal'):
        n, m, lo, hi, p = corrected(A(c), B(c))
        out.append(f'{c} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.3f}')
    print(f'{name:<44} n={n:<3}' + ' | '.join(out))
