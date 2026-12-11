"""Statistical validation: bootstrap CIs, paired bootstrap, exact McNemar."""
import numpy as np
from scipy.stats import binomtest

def bootstrap_ci(x, B=10000, seed=0, alpha=0.05):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    m = r.choice(x, size=(B, len(x))).mean(axis=1)
    return float(x.mean()), [float(v) for v in np.percentile(m, [100 * alpha / 2, 100 * (1 - alpha / 2)])]

def paired_diff(a, b, B=10000, seed=0):
    d = np.asarray(b, float) - np.asarray(a, float); return bootstrap_ci(d, B, seed)

def mcnemar_exact(a, b):
    """a,b: 0/1 pass vectors on the same problems. Returns (only_a, only_b, two-sided exact p)."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    return n10, n01, (1.0 if n == 0 else float(binomtest(min(n10, n01), n, 0.5).pvalue))
