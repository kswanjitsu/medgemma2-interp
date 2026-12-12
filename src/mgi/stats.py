import numpy as np


def paired_gap(a, b, clusters, level=0.975, n_boot=10000, seed=0):
    """Accuracy of b minus a, in points, resampling whole clusters (calculators) because
    questions that share a formula are not independent."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    names, idx = np.unique(np.asarray(clusters), return_inverse=True)
    total = np.bincount(idx, weights=b - a)
    size = np.bincount(idx)
    draw = np.random.default_rng(seed).integers(0, len(names), (n_boot, len(names)))
    boots = 100 * total[draw].sum(1) / size[draw].sum(1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, (1 + level) / 2])
    return 100 * (b - a).mean(), lo, hi
