import numpy as np


def pairwise_sq(x, y):
    x2 = np.sum(x * x, axis=1, keepdims=True)
    y2 = np.sum(y * y, axis=1, keepdims=True)
    return np.maximum(x2 + y2.T - 2.0 * (x @ y.T), 0.0)


def log_sinkhorn(cost, eps, n_iter=80):
    n, m = cost.shape
    log_a = -np.log(n)
    log_b = -np.log(m)
    log_k = -cost / eps
    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)
    for _ in range(n_iter):
        f = log_a - np.logaddexp.reduce(log_k + g[None, :], axis=1)
        g = log_b - np.logaddexp.reduce(log_k + f[:, None], axis=0)
    return f[:, None] + log_k + g[None, :]


def row_weights(log_pi):
    shifted = log_pi - log_pi.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights


def barycentric(ref, weights):
    return (weights @ ref).astype(np.float32)


def sample_neighbors(ref, weights, rng):
    cdf = np.cumsum(weights, axis=1)
    cdf[:, -1] = 1.0
    draw = rng.random(weights.shape[0])
    idx = (cdf < draw[:, None]).sum(axis=1)
    idx = np.clip(idx, 0, ref.shape[0] - 1)
    return ref[idx].astype(np.float32)


def map_frames(src, ref, eps_div, rng, n_iter=80):
    cost = pairwise_sq(src.astype(np.float64), ref.astype(np.float64))
    med = float(np.median(cost))
    eps = max(med / eps_div, 1e-8)
    log_pi = log_sinkhorn(cost, eps, n_iter=n_iter)
    weights = row_weights(log_pi)
    return {
        "eps": eps,
        "median_cost": med,
        "bary": barycentric(ref.astype(np.float64), weights),
        "sample": sample_neighbors(ref.astype(np.float64), weights, rng),
    }
