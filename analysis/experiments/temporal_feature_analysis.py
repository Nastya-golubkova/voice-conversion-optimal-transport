"""Temporal statistics of WavLM frames before and after partial MKL.

Source and reference are not time-aligned. Statistics are computed inside
each sequence, then averaged across utterances. Autocorrelation is the mean
over the 32 source dimensions with the largest frame variance. The spectrum
is the rFFT of the frame-norm trajectory, not of the full 1024-d sequence.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
FEAT = ROOT / "analysis/results/features"
PAIRS = ROOT / "analysis/results/eval100_cross/pairs.json"
OT = ROOT / "analysis/results/ot_strength/rows.json"
OUT = ROOT / "analysis/results/temporal"
sys_path = ROOT / "analysis"
import sys
sys.path.insert(0, str(sys_path))
from methods.variance import groups as variance_groups
from mkl import apply, cov_corr

LAMBDAS = (0.25, 0.5, 0.75, 1.0)
LAGS = (1, 2, 4, 8)


def series_stats(x):
    d1 = np.diff(x, axis=0)
    d2 = np.diff(x, axis=0, n=2)
    n1 = np.linalg.norm(d1, axis=1)
    n2 = np.linalg.norm(d2, axis=1)
    a = x[:-1]
    b = x[1:]
    cos = np.sum(a * b, axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-8)
    return {
        "d1_mean": float(n1.mean()),
        "d1_std": float(n1.std()),
        "d1_median": float(np.median(n1)),
        "d1_p90": float(np.quantile(n1, 0.9)),
        "neighbor_cos_mean": float(cos.mean()),
        "d2_mean": float(n2.mean()),
        "d2_median": float(np.median(n2)),
    }


def autocorr(x):
    var = x.var(0)
    keep = np.argsort(-var)[:32]
    z = x[:, keep]
    z = z - z.mean(0)
    denom = np.sqrt((z * z).sum(0) * (z * z).sum(0)).clip(min=1e-8)
    out = {}
    for k in LAGS:
        num = (z[:-k] * z[k:]).sum(0)
        out[f"acf_{k}"] = float(np.mean(num / denom))
    return out


def spectrum(x):
    norm = np.linalg.norm(x, axis=1)
    norm = norm - norm.mean()
    power = np.abs(np.fft.rfft(norm)) ** 2
    if power.size < 4:
        return {"spec_low_frac": None}
    mid = power.size // 2
    total = power[1:].sum()
    low = power[1:mid].sum()
    return {"spec_low_frac": float(low / total) if total else None}


def describe(x):
    row = {}
    row.update(series_stats(x))
    row.update(autocorr(x))
    row.update(spectrum(x))
    return row


def mean_dict(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    arr = np.array(vals, float)
    return {"mean": float(arr.mean()), "median": float(np.median(arr))}


def svg(summary, path):
    keys = ["source", "l0.25", "l0.50", "l0.75", "l1.00", "reference"]
    labels = ["src", "0.25", "0.50", "0.75", "1", "ref"]
    d1 = [summary[k]["d1_mean"]["mean"] for k in keys]
    ac = [summary[k]["acf_1"]["mean"] for k in keys]
    lo, hi = min(d1), max(d1)
    def bars(vals, color, x0, ymin, ymax):
        parts = []
        for i, v in enumerate(vals):
            h = 140 * (v - ymin) / (ymax - ymin + 1e-8)
            parts.append(f'<rect x="{x0 + i * 36}" y="{180 - h:.1f}" width="24" height="{h:.1f}" fill="{color}"/>')
        return parts
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="520" height="220"><rect width="520" height="220" fill="white"/>']
    body += bars(d1, "#1f4e79", 40, lo * 0.95, hi * 1.05)
    body.append('<text x="40" y="16" font-size="13" fill="#1f4e79">mean ||x[t+1]-x[t]||</text>')
    for i, lab in enumerate(labels):
        body.append(f'<text x="{40 + i * 36}" y="198" font-size="11">{lab}</text>')
    body.append(f'<text x="280" y="16" font-size="13" fill="#548235">acf lag 1</text>')
    lo2, hi2 = min(ac), max(ac)
    body += bars(ac, "#548235", 280, lo2 - 0.01, hi2 + 0.01)
    body.append("</svg>")
    path.write_text("\n".join(body))


def main():
    pairs = json.loads(PAIRS.read_text())
    ot = {r["tag"]: r for r in json.loads(OT.read_text())}
    per = []
    for pair in pairs:
        src = np.load(FEAT / f"{pair['tag']}_src.npy").astype(np.float64)
        ref = np.load(FEAT / f"{pair['ref_tag']}_ref.npy").astype(np.float64)
        _, _, std = cov_corr(src)
        mapped = apply(src.astype(np.float32), ref.astype(np.float32), variance_groups(std)).astype(np.float64)
        rec = {"tag": pair["tag"], "speaker": pair["speaker"], "source": describe(src), "reference": describe(ref)}
        for lam in LAMBDAS:
            feats = src + lam * (mapped - src)
            rec[f"l{lam:.2f}"] = describe(feats)
        ut = ot[pair["tag"]]
        rec["utmos_l0"] = ut["l0.00"]["utmos"]
        rec["utmos_l1"] = ut["l1.00"]["utmos"]
        rec["delta_d1"] = rec["l1.00"]["d1_mean"] - rec["source"]["d1_mean"]
        rec["delta_utmos"] = rec["utmos_l1"] - rec["utmos_l0"]
        per.append(rec)
    names = ["source", "reference"] + [f"l{lam:.2f}" for lam in LAMBDAS]
    summary = {}
    keys = [k for k in per[0]["source"] if k != "spec_low_frac"] + ["spec_low_frac"]
    for name in names:
        summary[name] = {k: mean_dict([r[name] for r in per], k) for k in keys}
    d1 = np.array([r["delta_d1"] for r in per])
    du = np.array([r["delta_utmos"] for r in per])
    assoc = {
        "pearson_delta_d1_vs_delta_utmos": float(np.corrcoef(d1, du)[0, 1]),
        "note": "association of full-OT change in frame-step norm with UTMOS change from lambda 0 to 1; not a causal estimate",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows.json").write_text(json.dumps(per))
    (OUT / "summary.json").write_text(json.dumps({"summary": summary, "association": assoc}, indent=2))
    svg(summary, OUT / "temporal.svg")
    print(json.dumps({"d1": {k: summary[k]["d1_mean"] for k in names}, "acf1": {k: summary[k]["acf_1"] for k in names}, "assoc": assoc}, indent=2))


if __name__ == "__main__":
    main()
