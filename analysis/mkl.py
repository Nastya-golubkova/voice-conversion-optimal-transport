import numpy as np


def cov_corr(x):
    xc = x - x.mean(0, keepdims=True)
    cov = (xc.T @ xc) / (x.shape[0] - 1)
    cov = 0.5 * (cov + cov.T)
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    std_safe = np.maximum(std, 1e-8)
    corr = cov / std_safe[:, None] / std_safe[None, :]
    np.fill_diagonal(corr, 1.0)
    return cov, corr, std


def map_cov(a, b):
    eps = 2.2204e-16
    da2, ua = np.linalg.eig(a)
    da2 = np.diag(np.real(da2))
    da2[da2 < 0] = 0
    da = np.sqrt(da2 + eps)
    c = da @ ua.T @ b @ ua @ da
    dc2, uc = np.linalg.eig(c)
    dc2 = np.diag(np.real(dc2))
    dc2[dc2 < 0] = 0
    dc = np.sqrt(dc2 + eps)
    da_inv = np.diag(1.0 / np.diag(da))
    t = ua @ da_inv @ uc @ dc @ uc.T @ da_inv @ ua.T
    return np.real(t)


def apply(src, ref, groups):
    out = np.empty_like(src, dtype=np.float64)
    for g in groups:
        cols = np.asarray(g, dtype=np.int64)
        x0 = src[:, cols]
        x1 = ref[:, cols]
        if len(g) == 1:
            s0 = max(float(x0.std(ddof=1)), 1e-8)
            s1 = float(x1.std(ddof=1))
            out[:, cols] = (x0 - x0.mean()) * (s1 / s0) + x1.mean()
            continue
        a = np.atleast_2d(np.cov(x0, rowvar=False))
        b = np.atleast_2d(np.cov(x1, rowvar=False))
        out[:, cols] = (x0 - x0.mean(0)) @ map_cov(a, b) + x1.mean(0)
    return out.astype(np.float32)
