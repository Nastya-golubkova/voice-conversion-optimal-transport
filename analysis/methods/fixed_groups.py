import numpy as np


def _partner(corr, group, remaining):
    g = np.fromiter(group, dtype=np.int64)
    best_j, best_s = None, -1.0
    for j in remaining:
        s = float(np.abs(corr[j, g]).mean())
        if best_j is None or s > best_s or (s == best_s and j < best_j):
            best_s, best_j = s, j
    return best_j


def groups(corr, std, k):
    remaining = set(range(corr.shape[0]))
    out = []
    while remaining:
        seed = min(remaining, key=lambda i: (-std[i], i))
        group = [seed]
        remaining.remove(seed)
        while len(group) < k and remaining:
            j = _partner(corr, group, remaining)
            group.append(j)
            remaining.remove(j)
        out.append(group)
    return out
