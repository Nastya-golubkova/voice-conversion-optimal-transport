import numpy as np


def groups(corr):
    strength = np.abs(np.asarray(corr, dtype=np.float64)).copy()
    np.fill_diagonal(strength, -1.0)
    order = np.argsort(strength.ravel())[::-1]
    dim = strength.shape[0]
    used = np.zeros(dim, dtype=bool)
    pairs = []
    for idx in order:
        i, j = divmod(int(idx), dim)
        if i == j or used[i] or used[j]:
            continue
        used[i] = used[j] = True
        pairs.append([i, j])
        if len(pairs) == dim // 2:
            break
    return pairs
