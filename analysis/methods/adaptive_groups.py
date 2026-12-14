import numpy as np

from methods.fixed_groups import _partner


def _grow(corr, std, kmax, tau):
    remaining = set(range(corr.shape[0]))
    groups, singles = [], []
    while remaining:
        seed = min(remaining, key=lambda i: (-std[i], i))
        group = [seed]
        remaining.remove(seed)
        while len(group) < kmax and remaining:
            j = _partner(corr, group, remaining)
            score = float(np.abs(corr[j, np.asarray(group)]).mean())
            if score < tau:
                break
            group.append(j)
            remaining.remove(j)
        if len(group) == 1:
            singles.append(seed)
        else:
            groups.append(group)
    return groups, singles


def _pair_rest(std, indices):
    if not indices:
        return []
    order = sorted(indices, key=lambda i: (-std[i], i))
    out = [[order[i], order[i + 1]] for i in range(0, len(order) - 1, 2)]
    if len(order) % 2:
        out.append([order[-1]])
    return out


def groups(corr, std, kmax=8, tau=0.2, tau_single=None):
    grown, singles = _grow(corr, std, kmax, tau)
    if tau_single is None:
        return grown + _pair_rest(std, singles)
    weak, rest = [], []
    for i in singles:
        row = np.abs(corr[i]).copy()
        row[i] = 0.0
        if float(row.max()) < tau_single:
            weak.append([i])
        else:
            rest.append(i)
    return grown + weak + _pair_rest(std, rest)
