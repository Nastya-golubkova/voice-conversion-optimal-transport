"""K=2 correlation pairs within windows of neighboring source std ranks.

Use the returned groups for BOTH source and reference in mkl.apply. The window
constrains std ranks, not the numerical ratio of standard deviations.
"""

import numpy as np


def groups(corr, std, window_size=16):
    """Sort by decreasing std, then greedily pair by |corr| inside each window.

    Each coordinate occurs exactly once. Ties are resolved by source std rank,
    using the upper triangle of the correlation matrix and a stable sort.
    An even final window shorter than window_size is supported.
    """
    corr = np.asarray(corr, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    if std.ndim != 1 or len(std) < 2 or len(std) % 2:
        raise ValueError("std must contain an even number of coordinates >= 2")
    if corr.shape != (len(std), len(std)):
        raise ValueError("corr shape must agree with std")
    if not np.isfinite(std).all() or not np.isfinite(corr).all() or np.any(std < 0):
        raise ValueError("Expected finite correlations and nonnegative std")
    if not isinstance(window_size, int) or window_size < 2 or window_size % 2:
        raise ValueError("window_size must be an even integer >= 2")

    order = np.argsort(-std, kind="stable")
    result = []
    for start in range(0, len(order), window_size):
        window = order[start:start + window_size]
        rows, cols = np.triu_indices(len(window), k=1)
        scores = np.abs(corr[window[rows], window[cols]])
        used = np.zeros(len(window), dtype=bool)
        for edge in np.argsort(-scores, kind="stable"):
            i, j = rows[edge], cols[edge]
            if not used[i] and not used[j]:
                result.append([int(window[i]), int(window[j])])
                used[[i, j]] = True
                if used.all():
                    break
    return result
