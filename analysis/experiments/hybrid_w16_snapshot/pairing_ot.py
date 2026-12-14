"""Compare coordinate pairings while keeping the demo's K=2 Gaussian OT fixed.

No audio or neural-network dependencies: inputs have shape (frames, features).
The same coordinate pairs are ALWAYS used for source and reference.
"""

import numpy as np


def _features(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] < 2:
        raise ValueError("Expected at least 3 frames and 2 coordinates.")
    if x.shape[1] % 2 or not np.isfinite(x).all():
        raise ValueError("Need an even number of finite-valued coordinates.")
    return x


def source_statistics(source):
    x = _features(source).astype(np.float64)
    cov = np.cov(x, rowvar=False)
    std = np.sqrt(np.maximum(np.diag(cov), 0))
    scale = np.outer(std, std)
    corr = np.divide(cov, scale, out=np.zeros_like(cov), where=scale > 0)
    return std, cov, np.clip(corr, -1, 1)


def _greedy_pairs(indices, corr):
    """Repeatedly take the largest available |correlation|; break ties by rank."""
    indices = np.asarray(indices)
    rows, cols = np.triu_indices(len(indices), k=1)
    scores = np.abs(corr[indices[rows], indices[cols]])
    order = np.argsort(-scores, kind="stable")
    used = np.zeros(len(indices), dtype=bool)
    pairs = []
    for edge in order:
        i, j = rows[edge], cols[edge]
        if not used[i] and not used[j]:
            pairs.append((indices[i], indices[j]))
            used[[i, j]] = True
            if used.all():
                break
    return np.asarray(pairs, dtype=np.int64)


def make_pairings(source, window_size=16):
    """variance; unconstrained corr_source; correlation within std-rank windows.

    The window limits std RANK separation, not the numerical std ratio. This
    constraint is intentionally simple; pair_diagnostics reports actual ratios.
    All decisions use source features only, never reference or quality scores.
    """
    source = _features(source)
    if not isinstance(window_size, int) or window_size < 2 or window_size % 2:
        raise ValueError("window_size must be an even integer >= 2.")
    std, _, corr = source_statistics(source)
    ranks = np.argsort(-std, kind="stable")
    hybrid = np.concatenate([
        _greedy_pairs(ranks[start:start + window_size], corr)
        for start in range(0, len(ranks), window_size)
    ])
    return {
        "variance": ranks.reshape(-1, 2),
        "corr_source": _greedy_pairs(ranks, corr),
        f"hybrid_w{window_size}": hybrid,
    }


def validate_pairs(pairs, dim):
    pairs = np.asarray(pairs)
    if (pairs.shape != (dim // 2, 2) or pairs.dtype.kind not in "iu"
            or not np.array_equal(np.sort(pairs.ravel()), np.arange(dim))):
        raise ValueError("Pairs must contain each coordinate exactly once.")
    return pairs


def MKL(A, B):
    """Original Gaussian OT formula from mkl_vc_demo.ipynb, unchanged."""
    EPS = 2.2204e-16
    Da2, Ua = np.linalg.eig(A)
    Da2 = np.diag(Da2)
    Da2[Da2 < 0] = 0
    Da = np.sqrt(Da2 + EPS)
    C = Da @ np.transpose(Ua) @ B @ Ua @ Da
    Dc2, Uc = np.linalg.eig(C)
    Dc2 = np.diag(Dc2)
    Dc2[Dc2 < 0] = 0
    Dc = np.sqrt(Dc2 + EPS)
    Da_inv = np.diag(1 / np.diag(Da))
    return Ua @ Da_inv @ Uc @ Dc @ np.transpose(Uc) @ Da_inv @ np.transpose(Ua)


def apply_mkl(X0, X1):
    """Original demo transformation, unchanged; row vectors in / row vectors out."""
    A = np.cov(X0, rowvar=False)
    B = np.cov(X1, rowvar=False)
    T = MKL(A, B)
    mX0 = np.mean(X0, axis=0)
    mX1 = np.mean(X1, axis=0)
    return np.real((X0 - mX0) @ T + mX1)


def convert_features(source, reference, pairs):
    """K=2 OT with a shared permutation, returned in the ORIGINAL feature order."""
    source, reference = _features(source), _features(reference)
    if source.shape[1] != reference.shape[1]:
        raise ValueError("Source and reference must have equal feature dimensions.")
    pairs = validate_pairs(pairs, source.shape[1])
    converted = np.empty_like(source, dtype=np.result_type(source.dtype, np.float32))
    for pair in pairs:
        converted[:, pair] = apply_mkl(source[:, pair], reference[:, pair])
    if not np.isfinite(converted).all():
        raise FloatingPointError("Non-finite OT result: inspect degenerate covariance blocks.")
    return converted


def pair_diagnostics(source, pairs):
    std, cov, corr = source_statistics(source)
    pairs = validate_pairs(pairs, len(std))
    i, j = pairs.T
    total = np.sum(cov ** 2) - np.sum(np.diag(cov) ** 2)
    retained = 2 * np.sum(cov[i, j] ** 2)
    low, high = np.minimum(std[i], std[j]), np.maximum(std[i], std[j])
    ratio = np.divide(high, low, out=np.full_like(high, np.inf), where=low > 0)
    ratio[high == 0] = 1
    median_ratio, max_ratio = np.median(ratio), np.max(ratio)
    return {
        "within_abs_corr": float(np.mean(np.abs(corr[i, j]))),
        "retained_offdiag_energy": float(retained / total) if total > 0 else 0.0,
        "std_ratio_median": float(median_ratio) if np.isfinite(median_ratio) else None,
        "std_ratio_max": float(max_ratio) if np.isfinite(max_ratio) else None,
        "zero_variance_dimensions": int(np.count_nonzero(std == 0)),
    }


def paired_comparison(rows, method, baseline="variance", n_boot=2000, seed=42):
    """Paired changes with a cluster bootstrap over SOURCE SPEAKERS.

    Rows are dicts containing pair_id, method, source_speaker, wer and speaker_sim.
    Negative delta WER is good; positive delta speaker similarity is good.
    Resampling speakers partially addresses dependence; reused target speakers
    remain a limitation, so the intervals are exploratory rather than a proof.
    """
    base = {r["pair_id"]: r for r in rows if r["method"] == baseline}
    test = {r["pair_id"]: r for r in rows if r["method"] == method}
    if len(base) != sum(r["method"] == baseline for r in rows) or len(test) != sum(
            r["method"] == method for r in rows):
        raise ValueError("Duplicate pair/method observations.")
    if not base or base.keys() != test.keys():
        raise ValueError("Compare exactly the same nonempty set of pairs.")
    ids = sorted(base)
    groups = np.array([str(base[p]["source_speaker"]) for p in ids])
    speakers = np.unique(groups)
    if len(speakers) < 2:
        raise ValueError("Need at least two source speakers for cluster bootstrap.")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(speakers), size=(n_boot, len(speakers)))
    result = {"method": method, "baseline": baseline, "n_pairs": len(ids),
              "n_source_speakers": len(speakers)}
    for metric in ("wer", "speaker_sim"):
        delta = np.array([float(test[p][metric]) - float(base[p][metric]) for p in ids])
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite metric.")
        sums = np.array([delta[groups == s].sum() for s in speakers])
        counts = np.array([(groups == s).sum() for s in speakers])
        boot = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
        result[f"delta_{metric}_mean"] = float(delta.mean())
        result[f"delta_{metric}_median"] = float(np.median(delta))
        result[f"delta_{metric}_ci_low"], result[f"delta_{metric}_ci_high"] = (
            float(v) for v in np.quantile(boot, [0.025, 0.975]))
        better = delta < -1e-10 if metric == "wer" else delta > 1e-10
        ties = np.abs(delta) <= 1e-10
        result[f"{metric}_wins"] = int(better.sum())
        result[f"{metric}_ties"] = int(ties.sum())
        result[f"{metric}_losses"] = int((~better & ~ties).sum())
    return result
