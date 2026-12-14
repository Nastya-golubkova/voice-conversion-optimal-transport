"""Diagnostic checks for two MKL-VC assumptions.

Does not modify the conversion method. Feature extraction matches
mkl_vc_demo.ipynb / matcher.py:
  - WavLM-Large, output_layer=6 (0-based encoder layer 5)
  - no VAD (run_inference calls get_features with the default trigger 0)
  - dimensions sorted by source-frame std, descending
  - the same permutation is applied to the reference
  - blocks of width K; 1024 is divisible by every K used here
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
MKL = ROOT / "mkl-vc"
sys.path.insert(0, str(MKL))

from wavlm.WavLM import WavLM, WavLMConfig  # noqa: E402

WAVLM_CKPT = Path(
    "/home/jovyan/.cache/s3prl/download/"
    "f2d5200177fd6a33b278b7b76b454f25cd8ee866d55c122e69fccf6c7467d37d.wavlm_large.pt"
)
TSV = ROOT / "data" / "poetry_vs_analytics_100.tsv"
OUT = ROOT / "analysis" / "results"
UTTS_PER_SPEAKER = 5
LAYER = 6
SR = 16000
DIM = 1024
KS_COV = (2, 4, 8, 16, 32, 64)
KS_GMM = (2, 4, 8, 16)
GMM_COMPONENTS = (1, 2, 4, 8)
GMM_MAX_FRAMES = 900
GMM_REG = 1e-4
SEED = 0
CORR_THRESHOLDS = (0.1, 0.3, 0.5)


def select_rows():
    rows = list(csv.DictReader(TSV.open(), delimiter="\t"))
    kept = []
    counts = {}
    for i, row in enumerate(rows):
        spk = row["clonned_voice_hash"]
        counts[spk] = counts.get(spk, 0) + 1
        if counts[spk] <= UTTS_PER_SPEAKER:
            row = dict(row)
            row["row_index"] = i
            kept.append(row)
    return kept


def load_wav(path: str) -> torch.Tensor:
    wav, sr = torchaudio.load(path, normalize=True)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav


def extract_all(rows, device):
    cache = OUT / "features"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = []
    pending = []
    for row in rows:
        tag = f"r{row['row_index']:03d}"
        src_p = cache / f"{tag}_src.npy"
        ref_p = cache / f"{tag}_ref.npy"
        manifest.append({**{k: row[k] for k in ("row_index", "orig_voice_hash", "clonned_voice_hash", "wav1", "clonned_wav")}, "tag": tag})
        if not (src_p.exists() and ref_p.exists()):
            pending.append((row, src_p, ref_p))
    if not pending:
        return manifest

    ckpt = torch.load(WAVLM_CKPT, map_location="cpu", weights_only=False)
    model = WavLM(WavLMConfig(ckpt["cfg"]))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    @torch.inference_mode()
    def feats(path):
        wav = load_wav(path).to(device)
        rep, _ = model.extract_features(wav, output_layer=LAYER, ret_layer_results=False)
        return rep.squeeze(0).float().cpu().numpy()

    for n, (row, src_p, ref_p) in enumerate(pending, 1):
        print(f"extract {n}/{len(pending)} row {row['row_index']}", flush=True)
        np.save(src_p, feats(row["wav1"]))
        np.save(ref_p, feats(row["clonned_wav"]))
    del model
    torch.cuda.empty_cache()
    return manifest


def block_ids(dim: int, k: int) -> np.ndarray:
    ids = np.empty(dim, dtype=np.int32)
    start = 0
    b = 0
    while start < dim:
        if start + k < dim:
            ids[start : start + k] = b
            start += k
        elif start < dim - 1:
            ids[start:] = b
            break
        else:
            ids[start] = b
            break
        b += 1
    return ids


def corr_from_centered(z: np.ndarray) -> np.ndarray:
    n = z.shape[0]
    return (z.T @ z) / (n - 1)


def cross_stats(corr: np.ndarray, ids: np.ndarray) -> dict:
    dim = corr.shape[0]
    iu = np.triu_indices(dim, k=1)
    same = ids[iu[0]] == ids[iu[1]]
    cross = np.abs(corr[iu][~same])
    within = np.abs(corr[iu][same])
    out = {
        "n_cross_pairs": int(cross.size),
        "n_within_pairs": int(within.size),
        "cross_mean_abs": float(cross.mean()) if cross.size else 0.0,
        "cross_p95_abs": float(np.quantile(cross, 0.95)) if cross.size else 0.0,
        "cross_max_abs": float(cross.max()) if cross.size else 0.0,
        "within_mean_abs": float(within.mean()) if within.size else 0.0,
        "within_p95_abs": float(np.quantile(within, 0.95)) if within.size else 0.0,
    }
    for t in CORR_THRESHOLDS:
        key = str(t).replace(".", "p")
        out[f"cross_frac_gt_{key}"] = float((cross > t).mean()) if cross.size else 0.0
        out[f"within_frac_gt_{key}"] = float((within > t).mean()) if within.size else 0.0
    return out


def cov_block_metrics(x: np.ndarray, k: int) -> dict:
    """x is (frames, dim), already permuted."""
    n, dim = x.shape
    mu = x.mean(0)
    xc = x - mu
    std = xc.std(0, ddof=1)
    std_safe = np.maximum(std, 1e-8)
    z = xc / std_safe
    cov = (xc.T @ xc) / (n - 1)
    corr = (z.T @ z) / (n - 1)
    np.fill_diagonal(corr, 1.0)
    ids = block_ids(dim, k)
    same = ids[:, None] == ids[None, :]
    diff = cov.copy()
    diff[same] = 0.0
    fro = np.linalg.norm(cov, ord="fro")
    fro_out = np.linalg.norm(diff, ord="fro")
    off = ~np.eye(dim, dtype=bool)
    off_energy = np.sum(cov[off] ** 2)
    off_out = np.sum(diff[off] ** 2)
    stats = cross_stats(corr, ids)
    stats.update(
        {
            "n_frames": int(n),
            "frobenius_ratio": float(fro_out / fro),
            "squared_cov_outside_frac": float((fro_out ** 2) / (fro ** 2)),
            "offdiag_squared_outside_frac": float(off_out / off_energy) if off_energy > 0 else 0.0,
            "within_var_share": float(np.sum(cov[same] ** 2) / np.sum(cov ** 2)),
        }
    )
    return stats, z


def null_cross(z: np.ndarray, k: int, rng: np.random.Generator) -> dict:
    n, dim = z.shape
    perm = rng.random((n, dim)).argsort(axis=0)
    zp = np.take_along_axis(z, perm, axis=0)
    corr = corr_from_centered(zp)
    np.fill_diagonal(corr, 1.0)
    # rebuild cov of standardized features so the null matches correlation energy
    ids = block_ids(dim, k)
    return cross_stats(corr, ids)


def logpdf(x, mean, cov, reg):
    d = mean.shape[0]
    cov = cov + reg * np.eye(d)
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        cov = cov + 1e-3 * np.eye(d)
        sign, logdet = np.linalg.slogdet(cov)
    diff = x - mean
    sol = np.linalg.solve(cov, diff.T).T
    quad = np.sum(diff * sol, axis=1)
    return -0.5 * (d * np.log(2 * np.pi) + logdet + quad)


def n_params(d, n_comp):
    return (n_comp - 1) + n_comp * d + n_comp * d * (d + 1) / 2


def fit_predict_gmm(train, test, n_comp, rng):
    n, d = train.shape
    means = train[rng.choice(n, size=n_comp, replace=False)].astype(np.float64).copy()
    for _ in range(6):
        dist = ((train[:, None, :] - means[None, :, :]) ** 2).sum(-1)
        lab = dist.argmin(1)
        for c in range(n_comp):
            sel = train[lab == c]
            if len(sel):
                means[c] = sel.mean(0)
    weights = np.full(n_comp, 1.0 / n_comp)
    base = np.cov(train, rowvar=False)
    if d == 1:
        base = np.array([[float(base)]])
    covs = np.stack([base + GMM_REG * np.eye(d) for _ in range(n_comp)])
    prev = -1e300
    ll = prev
    for _ in range(30):
        logs = []
        for c in range(n_comp):
            logs.append(np.log(weights[c] + 1e-16) + logpdf(train, means[c], covs[c], GMM_REG))
        logprob = np.stack(logs, axis=1)
        m = logprob.max(1, keepdims=True)
        exp = np.exp(logprob - m)
        resp = exp / exp.sum(1, keepdims=True)
        ll = float((np.log(exp.sum(1)) + m.ravel()).sum())
        nk = resp.sum(0) + 1e-8
        weights = nk / nk.sum()
        means = (resp.T @ train) / nk[:, None]
        for c in range(n_comp):
            diff = train - means[c]
            cov = (resp[:, c][:, None] * diff).T @ diff / nk[c]
            covs[c] = 0.5 * (cov + cov.T) + GMM_REG * np.eye(d)
        if abs(ll - prev) < 1e-3 * max(1.0, abs(ll)):
            break
        prev = ll

    def total_ll(data):
        logs = []
        for c in range(n_comp):
            logs.append(np.log(weights[c] + 1e-16) + logpdf(data, means[c], covs[c], GMM_REG))
        logprob = np.stack(logs, axis=1)
        m = logprob.max(1, keepdims=True)
        return float((np.log(np.exp(logprob - m).sum(1)) + m.ravel()).sum())

    train_ll = total_ll(train)
    test_ll = total_ll(test)
    kpar = n_params(d, n_comp)
    return {
        "train_nll": -train_ll / len(train),
        "test_nll": -test_ll / len(test),
        "test_nll_per_dim": (-test_ll / len(test)) / d,
        "bic": -2 * train_ll + kpar * np.log(len(train)),
        "aic": -2 * train_ll + 2 * kpar,
        "n_params": kpar,
    }


def gaussian_closed(train, test):
    d = train.shape[1]
    mean = train.mean(0)
    cov = np.cov(train, rowvar=False)
    if d == 1:
        cov = np.array([[float(cov)]])
    cov = 0.5 * (cov + cov.T)
    train_ll = float(logpdf(train, mean, cov, GMM_REG).sum())
    test_ll = float(logpdf(test, mean, cov, GMM_REG).sum())
    kpar = n_params(d, 1)
    return {
        "train_nll": -train_ll / len(train),
        "test_nll": -test_ll / len(test),
        "test_nll_per_dim": (-test_ll / len(test)) / d,
        "bic": -2 * train_ll + kpar * np.log(len(train)),
        "aic": -2 * train_ll + 2 * kpar,
        "n_params": kpar,
    }


def gmm_for_matrix(x, k, rng):
    n, dim = x.shape
    if n > GMM_MAX_FRAMES:
        take = rng.choice(n, size=GMM_MAX_FRAMES, replace=False)
        x = x[np.sort(take)]
    n = x.shape[0]
    perm = rng.permutation(n)
    n_train = int(0.7 * n)
    train_idx, test_idx = perm[:n_train], perm[n_train:]
    ids = block_ids(dim, k)
    blocks = sorted(set(ids.tolist()))
    rows = []
    for b in blocks:
        cols = np.where(ids == b)[0]
        if cols.size < 2:
            continue
        tr = x[train_idx][:, cols].astype(np.float64)
        te = x[test_idx][:, cols].astype(np.float64)
        # drop near-constant coordinates inside the block
        scale = tr.std(0)
        if np.any(scale < 1e-6):
            scale = np.maximum(scale, 1e-6)
        tr = tr / scale
        te = te / scale
        base = gaussian_closed(tr, te)
        base.update({"block": int(b), "components": 1, "model": "gaussian"})
        rows.append(base)
        for c in GMM_COMPONENTS:
            if c == 1:
                continue
            if len(tr) < c * (cols.size + 5):
                continue
            fit = fit_predict_gmm(tr, te, c, rng)
            fit.update({"block": int(b), "components": c, "model": "gmm"})
            rows.append(fit)
    return rows


def aggregate(records, keys):
    arr = {k: np.array([r[k] for r in records], dtype=float) for k in keys}
    out = {}
    for k, v in arr.items():
        out[k] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(v)),
            "p10": float(np.quantile(v, 0.1)),
            "p90": float(np.quantile(v, 0.9)),
        }
    out["n"] = len(records)
    return out


def svg_lines(path, series, title, xlabel, ylabel):
    """series: list of (name, xs, ys)."""
    w, h = 760, 420
    l, r, t, b = 70, 20, 40, 50
    xs = [x for _, xx, _ in series for x in xx]
    ys = [y for _, _, yy in series for y in yy]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(0.0, min(ys)), max(ys) * 1.05 + 1e-9
    def X(x):
        return l + (x - xmin) / (xmax - xmin + 1e-12) * (w - l - r)
    def Y(y):
        return t + (ymax - y) / (ymax - ymin) * (h - t - b)
    colors = ["#1b4f72", "#b03a2e", "#1e8449", "#b9770e", "#6c3483", "#1a5276"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
             f'<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{w/2}" y="22" text-anchor="middle" font-family="sans-serif" font-size="15">{title}</text>']
    for tick in np.linspace(ymin, ymax, 5):
        y = Y(tick)
        parts.append(f'<line x1="{l}" y1="{y:.1f}" x2="{w-r}" y2="{y:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{l-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" font-family="sans-serif">{tick:.3f}</text>')
    parts.append(f'<line x1="{l}" y1="{t}" x2="{l}" y2="{h-b}" stroke="#333"/>')
    parts.append(f'<line x1="{l}" y1="{h-b}" x2="{w-r}" y2="{h-b}" stroke="#333"/>')
    for i, (name, xx, yy) in enumerate(series):
        col = colors[i % len(colors)]
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xx, yy))
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{pts}"/>')
        parts.append(f'<text x="{l+10}" y="{t+16+16*i}" font-size="12" font-family="sans-serif" fill="{col}">{name}</text>')
    for x in xs:
        parts.append(f'<text x="{X(x):.1f}" y="{h-b+16}" text-anchor="middle" font-size="11" font-family="sans-serif">{x}</text>')
    parts.append(f'<text x="{w/2}" y="{h-8}" text-anchor="middle" font-size="12" font-family="sans-serif">{xlabel}</text>')
    parts.append(f'<text transform="translate(16 {h/2}) rotate(-90)" text-anchor="middle" font-size="12" font-family="sans-serif">{ylabel}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = select_rows()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = extract_all(rows, device)
    rng = np.random.default_rng(SEED)

    cov_records = []
    gmm_records = []
    frame_meta = []

    for item in manifest:
        tag = item["tag"]
        src = np.load(OUT / "features" / f"{tag}_src.npy")
        ref = np.load(OUT / "features" / f"{tag}_ref.npy")
        order = np.argsort(src.std(0))[::-1].astype(np.int64)
        src_s = src[:, order]
        ref_s = ref[:, order]
        frame_meta.append({
            "tag": tag,
            "speaker": item["clonned_voice_hash"],
            "src_frames": int(src.shape[0]),
            "ref_frames": int(ref.shape[0]),
            "src_sec": src.shape[0] * 0.02,
            "ref_sec": ref.shape[0] * 0.02,
        })
        print(f"analyze {tag} frames src={src.shape[0]} ref={ref.shape[0]}", flush=True)
        z_cache = {}
        for side, mat in (("source", src_s), ("target", ref_s)):
            for k in KS_COV:
                stats, z = cov_block_metrics(mat, k)
                if k == 2:
                    z_cache[side] = z
                null = null_cross(z, k, rng)
                rec = {
                    "tag": tag,
                    "speaker": item["clonned_voice_hash"],
                    "side": side,
                    "K": k,
                    **stats,
                    "null_cross_mean_abs": null["cross_mean_abs"],
                    "null_cross_max_abs": null["cross_max_abs"],
                    "null_cross_frac_gt_0p1": null["cross_frac_gt_0p1"],
                    "null_cross_frac_gt_0p3": null["cross_frac_gt_0p3"],
                    "null_cross_frac_gt_0p5": null["cross_frac_gt_0p5"],
                    "null_within_mean_abs": null["within_mean_abs"],
                }
                cov_records.append(rec)
            for k in KS_GMM:
                print(f"  gmm {side} K={k}", flush=True)
                fits = gmm_for_matrix(mat, k, rng)
                for fit in fits:
                    gmm_records.append({
                        "tag": tag,
                        "speaker": item["clonned_voice_hash"],
                        "side": side,
                        "K": k,
                        "n_frames_used": int(min(mat.shape[0], GMM_MAX_FRAMES)),
                        "ref_sec": frame_meta[-1]["ref_sec"] if side == "target" else frame_meta[-1]["src_sec"],
                        **fit,
                    })

    def dump(name, obj):
        path = OUT / name
        with path.open("w") as f:
            json.dump(obj, f)
        print("wrote", path, flush=True)

    # summaries
    cov_summary = []
    metric_keys = [
        "frobenius_ratio",
        "squared_cov_outside_frac",
        "offdiag_squared_outside_frac",
        "cross_mean_abs",
        "cross_p95_abs",
        "cross_max_abs",
        "within_mean_abs",
        "cross_frac_gt_0p1",
        "cross_frac_gt_0p3",
        "cross_frac_gt_0p5",
        "within_frac_gt_0p3",
        "null_cross_mean_abs",
        "null_cross_max_abs",
        "null_cross_frac_gt_0p1",
        "null_cross_frac_gt_0p3",
        "null_cross_frac_gt_0p5",
    ]
    speakers = sorted({r["speaker"] for r in cov_records})
    for side in ("source", "target"):
        for k in KS_COV:
            subset = [r for r in cov_records if r["side"] == side and r["K"] == k]
            agg = aggregate(subset, metric_keys)
            agg.update({"side": side, "K": k, "scope": "all"})
            cov_summary.append(agg)
            for spk in speakers:
                sub = [r for r in subset if r["speaker"] == spk]
                if not sub:
                    continue
                agg_s = aggregate(sub, metric_keys)
                agg_s.update({"side": side, "K": k, "scope": spk})
                cov_summary.append(agg_s)

    gmm_summary = []
    for side in ("source", "target"):
        for k in KS_GMM:
            base = [r for r in gmm_records if r["side"] == side and r["K"] == k and r["components"] == 1 and r["model"] == "gaussian"]
            for comp in GMM_COMPONENTS:
                model = "gaussian" if comp == 1 else "gmm"
                cur = [r for r in gmm_records if r["side"] == side and r["K"] == k and r["components"] == comp and r["model"] == model]
                if not cur:
                    continue
                # align blocks with gaussian by (tag, block)
                base_map = {(r["tag"], r["block"]): r for r in base}
                deltas_nll = []
                deltas_bic = []
                held = []
                train = []
                per_dim = []
                win_held = 0
                win_bic = 0
                overfit = 0
                for r in cur:
                    b = base_map[(r["tag"], r["block"])]
                    dn = b["test_nll"] - r["test_nll"]
                    deltas_nll.append(dn)
                    deltas_bic.append(b["bic"] - r["bic"])
                    held.append(r["test_nll_per_dim"])
                    train.append(r["train_nll"])
                    per_dim.append(dn / k)
                    if dn > 0:
                        win_held += 1
                    if r["bic"] < b["bic"]:
                        win_bic += 1
                    if (b["train_nll"] - r["train_nll"]) > 0 and dn <= 0:
                        overfit += 1
                gmm_summary.append({
                    "side": side,
                    "K": k,
                    "components": comp,
                    "n_blocks": len(cur),
                    "test_nll_per_dim_mean": float(np.mean(held)),
                    "test_nll_per_dim_std": float(np.std(held, ddof=1)),
                    "delta_test_nll_vs_gaussian_mean": float(np.mean(deltas_nll)),
                    "delta_test_nll_per_dim_mean": float(np.mean(per_dim)),
                    "delta_test_nll_per_dim_median": float(np.median(per_dim)),
                    "frac_blocks_heldout_better": win_held / len(cur),
                    "frac_blocks_bic_better": win_bic / len(cur),
                    "frac_blocks_train_better_heldout_worse": overfit / len(cur),
                    "median_delta_bic": float(np.median(deltas_bic)),
                })

    # duration consistency: tertiles of duration for target, K=2, gmm2 vs gauss
    duration_rows = []
    for side in ("source", "target"):
        secs = np.array([m["src_sec"] if side == "source" else m["ref_sec"] for m in frame_meta])
        # per tag
        tag_sec = {m["tag"]: (m["src_sec"] if side == "source" else m["ref_sec"]) for m in frame_meta}
        for k in (2, 16):
            for comp in (2, 8):
                cur = [r for r in gmm_records if r["side"] == side and r["K"] == k and r["components"] == comp and r["model"] == "gmm"]
                base = {(r["tag"], r["block"]): r for r in gmm_records if r["side"] == side and r["K"] == k and r["model"] == "gaussian"}
                by_tag = {}
                for r in cur:
                    by_tag.setdefault(r["tag"], []).append(base[(r["tag"], r["block"])]["test_nll"] - r["test_nll"])
                vals = [(tag_sec[t], float(np.mean(v))) for t, v in by_tag.items()]
                vals.sort()
                if len(vals) >= 3:
                    cuts = np.quantile([v[0] for v in vals], [0.33, 0.66])
                    bins = {"short": [], "mid": [], "long": []}
                    for sec, delta in vals:
                        key = "short" if sec <= cuts[0] else ("mid" if sec <= cuts[1] else "long")
                        bins[key].append(delta)
                    duration_rows.append({
                        "side": side, "K": k, "components": comp,
                        **{f"{name}_mean_delta_nll": float(np.mean(v)) if v else None for name, v in bins.items()},
                        **{f"{name}_n": len(v) for name, v in bins.items()},
                        "cuts_sec": [float(cuts[0]), float(cuts[1])],
                    })

    dump("cov_records.json", cov_records)
    dump("gmm_records.json", gmm_records)
    dump("cov_summary.json", cov_summary)
    dump("gmm_summary.json", gmm_summary)
    dump("frame_meta.json", frame_meta)
    dump("duration_bins.json", duration_rows)

    # plots from the all-scope summary
    for metric, ylabel, fname in (
        ("frobenius_ratio", "||Sigma - Sigma_bd||_F / ||Sigma||_F", "cov_frobenius.svg"),
        ("offdiag_squared_outside_frac", "off-diagonal energy outside blocks", "cov_offdiag.svg"),
        ("cross_frac_gt_0p3", "fraction of cross-block |corr| > 0.3", "cov_corr03.svg"),
    ):
        series = []
        for side in ("source", "target"):
            xs, ys = [], []
            for k in KS_COV:
                row = next(r for r in cov_summary if r["side"] == side and r["K"] == k and r["scope"] == "all")
                xs.append(k)
                ys.append(row[metric]["mean"])
            series.append((side, xs, ys))
        if metric == "cross_frac_gt_0p3":
            xs, ys = [], []
            for k in KS_COV:
                row = next(r for r in cov_summary if r["side"] == "source" and r["K"] == k and r["scope"] == "all")
                xs.append(k)
                ys.append(row["null_cross_frac_gt_0p3"]["mean"])
            series.append(("source time-shuffle null", xs, ys))
        svg_lines(OUT / fname, series, fname.replace(".svg", ""), "K", ylabel)

    series = []
    for side in ("source", "target"):
        for k in KS_GMM:
            xs, ys = [], []
            for comp in GMM_COMPONENTS:
                row = next(r for r in gmm_summary if r["side"] == side and r["K"] == k and r["components"] == comp)
                xs.append(comp)
                ys.append(row["test_nll_per_dim_mean"])
            series.append((f"{side} K={k}", xs, ys))
    svg_lines(OUT / "gmm_heldout_nll.svg", series, "held-out NLL per dimension", "GMM components (1 = Gaussian)", "nats / dim")

    print("frames", frame_meta)
    print("done")


if __name__ == "__main__":
    main()
