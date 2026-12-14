"""Adaptive correlation groups vs variance pairs for MKL-VC.

Gaussian OT inside each group is the original MKL map. Only the partition changes.
Thresholds are chosen on a development split by source factorization metrics,
then voice conversion is scored only on the held-out utterances.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
MKL_ROOT = ROOT / "mkl-vc"
sys.path.insert(0, str(MKL_ROOT))
sys.path.insert(0, "/home/jovyan/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0")

from hifigan.models import Generator as HiFiGAN  # noqa: E402
from hifigan.utils import AttrDict  # noqa: E402
from wavlm.WavLM import WavLM, WavLMConfig  # noqa: E402

WAVLM_CKPT = Path(
    "/home/jovyan/.cache/s3prl/download/"
    "f2d5200177fd6a33b278b7b76b454f25cd8ee866d55c122e69fccf6c7467d37d.wavlm_large.pt"
)
HIFIGAN_CKPT = ROOT / "analysis" / "ckpts" / "prematch_g_02500000.pt"
UTMOS_CKPT = Path("/home/jovyan/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt")
WHISPER = (
    "/home/jovyan/.cache/huggingface/hub/models--Systran--faster-whisper-medium/"
    "snapshots/08e178d48790749d25932bbc082711ddcfdfbc4f"
)
TSV = ROOT / "data" / "poetry_vs_analytics_100.tsv"
FEAT = ROOT / "analysis" / "results" / "features"
OUT = ROOT / "analysis" / "results" / "adaptive"
SR = 16000
DIM = 1024
LAYER = 6
UTTS_PER_SPEAKER = 5
RIDGE = 1e-3


def select_rows():
    rows = list(csv.DictReader(TSV.open(), delimiter="\t"))
    kept, counts = [], {}
    for i, row in enumerate(rows):
        spk = row["clonned_voice_hash"]
        counts[spk] = counts.get(spk, 0) + 1
        if counts[spk] <= UTTS_PER_SPEAKER:
            item = dict(row)
            item["row_index"] = i
            item["tag"] = f"r{i:03d}"
            kept.append(item)
    dev, eval_rows = [], []
    seen = set()
    for row in kept:
        spk = row["clonned_voice_hash"]
        if spk not in seen:
            seen.add(spk)
            row["split"] = "dev"
            dev.append(row)
        else:
            row["split"] = "eval"
            eval_rows.append(row)
    return dev, eval_rows


def cov_corr(x: np.ndarray):
    xc = x - x.mean(0, keepdims=True)
    cov = (xc.T @ xc) / (x.shape[0] - 1)
    cov = 0.5 * (cov + cov.T)
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    std_safe = np.maximum(std, 1e-8)
    corr = cov / std_safe[:, None] / std_safe[None, :]
    np.fill_diagonal(corr, 1.0)
    return cov, corr, std


def variance_pairs(std):
    order = np.argsort(-std, kind="mergesort")
    groups = [[int(order[i]), int(order[i + 1])] for i in range(0, DIM, 2)]
    return groups


def _best_partner(corr, group, remaining):
    g = np.fromiter(group, dtype=np.int64)
    best_j, best_s = None, -1.0
    for j in remaining:
        s = float(np.abs(corr[j, g]).mean())
        if s > best_s or (best_j is not None and s == best_s and j < best_j):
            best_s, best_j = s, j
    return best_j, best_s


def leader_groups(corr, std, kmax, tau=None):
    """Highest-variance seed, then grow by mean |correlation|.

    If tau is None, every group is filled up to kmax (fixed size).
    Otherwise growth stops when the best candidate is below tau.
    Dimensions that stay size 1 are returned separately.
    """
    remaining = set(range(corr.shape[0]))
    groups, singles = [], []
    while remaining:
        seed = min(remaining, key=lambda i: (-std[i], i))
        group = [seed]
        remaining.remove(seed)
        while len(group) < kmax and remaining:
            j, score = _best_partner(corr, group, remaining)
            if tau is not None and score < tau:
                break
            group.append(j)
            remaining.remove(j)
        if len(group) == 1:
            singles.append(seed)
        else:
            groups.append(group)
    return groups, singles


def pair_by_variance(std, indices):
    indices = sorted(indices, key=lambda i: (-std[i], i))
    groups = []
    for i in range(0, len(indices) - 1, 2):
        groups.append([indices[i], indices[i + 1]])
    leftover = [indices[-1]] if len(indices) % 2 else []
    return groups, leftover


def strategy_groups(corr, std, kind, kmax, tau, tau_single):
    if kind == "variance":
        return variance_pairs(std)
    if kind == "fixed":
        groups, singles = leader_groups(corr, std, kmax, tau=None)
        groups.extend([[i] for i in singles])
        return groups
    if kind == "adaptive":
        groups, singles = leader_groups(corr, std, kmax, tau=tau)
        paired, rest = pair_by_variance(std, singles)
        groups.extend(paired)
        groups.extend([[i] for i in rest])
        return groups
    if kind == "singleton":
        groups, singles = leader_groups(corr, std, kmax, tau=tau)
        weak, rest = [], []
        for i in singles:
            row = np.abs(corr[i]).copy()
            row[i] = 0.0
            if float(row.max()) < tau_single:
                weak.append(i)
            else:
                rest.append(i)
        groups.extend([[i] for i in weak])
        paired, odd = pair_by_variance(std, rest)
        groups.extend(paired)
        groups.extend([[i] for i in odd])
        return groups
    raise ValueError(kind)


def mkl_map(a, b):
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


def apply_groups(src, ref, groups, ridge=0.0):
    out = np.empty_like(src, dtype=np.float64)
    for g in groups:
        cols = np.array(g, dtype=np.int64)
        x0 = src[:, cols]
        x1 = ref[:, cols]
        if len(g) == 1:
            s0 = float(x0.std(ddof=1))
            s1 = float(x1.std(ddof=1))
            s0 = max(s0, 1e-8)
            scale = s1 / s0
            out[:, cols] = (x0 - x0.mean()) * scale + x1.mean()
            continue
        a = np.atleast_2d(np.cov(x0, rowvar=False))
        b = np.atleast_2d(np.cov(x1, rowvar=False))
        if ridge:
            eye = np.eye(len(g))
            a = a + ridge * np.trace(a) / len(g) * eye
            b = b + ridge * np.trace(b) / len(g) * eye
        t = mkl_map(a, b)
        out[:, cols] = (x0 - x0.mean(0)) @ t + x1.mean(0)
    return out.astype(np.float32)


def factorization(cov, corr, groups):
    gid = np.empty(DIM, dtype=np.int32)
    for i, g in enumerate(groups):
        gid[np.array(g, dtype=np.int64)] = i
    iu = np.triu_indices(DIM, 1)
    same = gid[iu[0]] == gid[iu[1]]
    abs_c = np.abs(corr[iu])
    energy = cov[iu] ** 2
    total = float(energy.sum())
    sizes = [len(g) for g in groups]
    return {
        "within_mean_abs": float(abs_c[same].mean()) if same.any() else 0.0,
        "cross_mean_abs": float(abs_c[~same].mean()) if (~same).any() else 0.0,
        "within_p95_abs": float(np.quantile(abs_c[same], 0.95)) if same.any() else 0.0,
        "cross_p95_abs": float(np.quantile(abs_c[~same], 0.95)) if (~same).any() else 0.0,
        "offdiag_energy_outside": float(energy[~same].sum() / total) if total else 0.0,
        "n_groups": len(groups),
        "mean_size": float(np.mean(sizes)),
        "size_hist": {str(k): int(v) for k, v in sorted(Counter(sizes).items())},
    }


def stability(x, groups):
    conds, mins, conds_r = [], [], []
    near = 0
    n_multi = 0
    for g in groups:
        if len(g) < 2:
            continue
        n_multi += 1
        cols = np.array(g, dtype=np.int64)
        c = np.atleast_2d(np.cov(x[:, cols], rowvar=False))
        c = 0.5 * (c + c.T)
        w = np.linalg.eigvalsh(c)
        wmin = float(w[0])
        cond = float(w[-1] / max(wmin, 1e-15))
        conds.append(cond)
        mins.append(wmin)
        if wmin < 1e-6 or cond > 1e6:
            near += 1
        eye = np.eye(len(g))
        cr = c + RIDGE * np.trace(c) / len(g) * eye
        wr = np.linalg.eigvalsh(cr)
        conds_r.append(float(wr[-1] / max(float(wr[0]), 1e-15)))
    if not conds:
        return {"n_multi": 0}
    conds = np.array(conds)
    mins = np.array(mins)
    return {
        "n_multi": n_multi,
        "cond_median": float(np.median(conds)),
        "cond_p95": float(np.quantile(conds, 0.95)),
        "min_eig_median": float(np.median(mins)),
        "min_eig_p05": float(np.quantile(mins, 0.05)),
        "frac_near_singular": near / n_multi,
        "cond_median_ridge": float(np.median(conds_r)),
        "cond_p95_ridge": float(np.quantile(conds_r, 0.95)),
    }


def ridge_sensitivity(src, ref, groups):
    plain = apply_groups(src, ref, groups, ridge=0.0)
    ridged = apply_groups(src, ref, groups, ridge=RIDGE)
    num = np.linalg.norm(plain - ridged)
    den = np.linalg.norm(plain) + 1e-8
    return float(num / den)


def mean_metric(records, key):
    return float(np.mean([r[key] for r in records]))


def choose(grid_rows, family):
    subset = [r for r in grid_rows if r["family"] == family]
    subset.sort(key=lambda r: (r["dev_outside"], -r["dev_within"]))
    return subset[0]


def load_audio(path):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev, eval_rows = select_rows()
    cache = {}
    for row in dev + eval_rows:
        src = np.load(FEAT / f"{row['tag']}_src.npy")
        ref = np.load(FEAT / f"{row['tag']}_ref.npy")
        cov_s, corr_s, std_s = cov_corr(src)
        cov_t, corr_t, std_t = cov_corr(ref)
        cache[row["tag"]] = {
            "src": src, "ref": ref,
            "cov_s": cov_s, "corr_s": corr_s, "std_s": std_s,
            "cov_t": cov_t, "corr_t": corr_t, "std_t": std_t,
        }

    configs = [{"family": "variance", "kind": "variance", "kmax": 2, "tau": None, "tau_single": None, "name": "variance"}]
    for k in (4, 8):
        configs.append({"family": "fixed", "kind": "fixed", "kmax": k, "tau": None, "tau_single": None, "name": f"fixed_k{k}"})
    for k in (4, 8):
        for tau in (0.2, 0.3, 0.4):
            configs.append({
                "family": "adaptive", "kind": "adaptive", "kmax": k, "tau": tau, "tau_single": None,
                "name": f"adaptive_k{k}_t{tau}",
            })
    for k in (4, 8):
        for tau in (0.2, 0.3, 0.4):
            for ts in (0.1, 0.15):
                configs.append({
                    "family": "singleton", "kind": "singleton", "kmax": k, "tau": tau, "tau_single": ts,
                    "name": f"single_k{k}_t{tau}_s{ts}",
                })

    grid = []
    for cfg in configs:
        dev_rows = []
        for row in dev:
            item = cache[row["tag"]]
            groups = strategy_groups(item["corr_s"], item["std_s"], cfg["kind"], cfg["kmax"], cfg["tau"], cfg["tau_single"])
            met = factorization(item["cov_s"], item["corr_s"], groups)
            dev_rows.append(met)
        rec = {
            **{k: cfg[k] for k in ("family", "kind", "kmax", "tau", "tau_single", "name")},
            "dev_outside": mean_metric(dev_rows, "offdiag_energy_outside"),
            "dev_within": mean_metric(dev_rows, "within_mean_abs"),
            "dev_cross": mean_metric(dev_rows, "cross_mean_abs"),
            "dev_mean_size": mean_metric(dev_rows, "mean_size"),
        }
        grid.append(rec)
        print(f"dev {rec['name']}: outside={rec['dev_outside']:.4f} within={rec['dev_within']:.3f} cross={rec['dev_cross']:.3f}", flush=True)

    selected = {
        "variance": choose(grid, "variance"),
        "fixed": choose(grid, "fixed"),
        "adaptive": choose(grid, "adaptive"),
        "singleton": choose(grid, "singleton"),
    }
    print("SELECTED", {k: v["name"] for k, v in selected.items()}, flush=True)

    # Held-out factorization, source-derived groups. Target-derived uses the chosen adaptive/singleton hyperparameters.
    eval_factor = []
    partitions = {}
    chosen_cfgs = list(selected.values())
    # target ablation of the chosen adaptive config
    tgt_cfg = dict(selected["adaptive"])
    tgt_cfg["name"] = selected["adaptive"]["name"] + "_from_target"
    tgt_cfg["from_target"] = True
    run_cfgs = [{**c, "from_target": False} for c in chosen_cfgs] + [tgt_cfg]

    for cfg in run_cfgs:
        for row in eval_rows:
            item = cache[row["tag"]]
            if cfg.get("from_target"):
                groups = strategy_groups(item["corr_t"], item["std_t"], cfg["kind"], cfg["kmax"], cfg["tau"], cfg["tau_single"])
            else:
                groups = strategy_groups(item["corr_s"], item["std_s"], cfg["kind"], cfg["kmax"], cfg["tau"], cfg["tau_single"])
            partitions[(row["tag"], cfg["name"])] = groups
            for side, cov, corr, feats in (
                ("source", item["cov_s"], item["corr_s"], item["src"]),
                ("target", item["cov_t"], item["corr_t"], item["ref"]),
            ):
                met = factorization(cov, corr, groups)
                stab = stability(feats, groups)
                eval_factor.append({
                    "tag": row["tag"], "speaker": row["clonned_voice_hash"],
                    "scheme": cfg["name"], "side": side, **met, **{f"stab_{k}": v for k, v in stab.items()},
                })

    def agg_factor(scheme, side):
        sub = [r for r in eval_factor if r["scheme"] == scheme and r["side"] == side]
        keys = ["within_mean_abs", "cross_mean_abs", "within_p95_abs", "cross_p95_abs", "offdiag_energy_outside", "mean_size",
                "stab_cond_median", "stab_cond_p95", "stab_min_eig_median", "stab_frac_near_singular", "stab_cond_median_ridge"]
        out = {"scheme": scheme, "side": side, "n": len(sub)}
        for k in keys:
            vals = [r[k] for r in sub if k in r and isinstance(r[k], (int, float))]
            if not vals:
                continue
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}
        # average size histogram
        hist = Counter()
        for r in sub:
            for k, v in r["size_hist"].items():
                hist[k] += v
        out["size_hist_total"] = dict(hist)
        return out

    factor_summary = [agg_factor(cfg["name"], side) for cfg in run_cfgs for side in ("source", "target")]

    # ridge sensitivity on eval, source features, source-derived selected schemes
    sens = []
    for cfg in chosen_cfgs:
        vals = []
        for row in eval_rows:
            item = cache[row["tag"]]
            groups = partitions[(row["tag"], cfg["name"])]
            vals.append(ridge_sensitivity(item["src"], item["ref"], groups))
        sens.append({"scheme": cfg["name"], "rel_rms_mean": float(np.mean(vals)), "rel_rms_std": float(np.std(vals, ddof=1))})
        print("sensitivity", cfg["name"], sens[-1], flush=True)

    (OUT / "grid.json").write_text(json.dumps({"dev_tags": [r["tag"] for r in dev], "grid": grid, "selected": selected}, indent=2))
    (OUT / "factor_eval.json").write_text(json.dumps({"summary": factor_summary, "rows": eval_factor}, indent=2))
    (OUT / "sensitivity.json").write_text(json.dumps(sens, indent=2))

    # Voice conversion on eval only.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(WAVLM_CKPT, map_location="cpu", weights_only=False)
    wavlm = WavLM(WavLMConfig(ckpt["cfg"]))
    wavlm.load_state_dict(ckpt["model"])
    wavlm = wavlm.to(device).eval()
    with open(MKL_ROOT / "hifigan" / "config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    gen.load_state_dict(torch.load(HIFIGAN_CKPT, map_location=device, weights_only=False)["generator"])
    gen.eval()
    gen.remove_weight_norm()

    wav_dir = OUT / "wavs"
    wav_dir.mkdir(exist_ok=True)
    texts = {f"r{i:03d}": row["orig_text"] for i, row in enumerate(csv.DictReader(TSV.open(), delimiter="\t"))}

    from speechmos.utmos22.strong.model import UTMOS22Strong
    from faster_whisper import WhisperModel
    import re

    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(UTMOS_CKPT, map_location="cpu", weights_only=False))
    utmos = utmos.to(device).eval()
    asr = WhisperModel(WHISPER, device=device, compute_type="float16")

    def norm(text):
        text = text.lower().replace("ё", "е")
        text = re.sub(r"[^0-9a-zа-я\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def levenshtein(a, b):
        if not a:
            return len(b)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

    def cer(hyp, ref):
        return levenshtein(list(hyp), list(ref)) / max(len(ref), 1)

    def wer(hyp, ref):
        rh, rr = hyp.split(), ref.split()
        return levenshtein(rh, rr) / max(len(rr), 1)

    vc_rows = []
    for row in eval_rows:
        item = cache[row["tag"]]
        text = norm(texts[row["tag"]])
        for cfg in run_cfgs:
            groups = partitions[(row["tag"], cfg["name"])]
            mapped = apply_groups(item["src"], item["ref"], groups, ridge=0.0)
            with torch.inference_mode():
                audio = gen(torch.from_numpy(mapped)[None].to(device)).squeeze().float().cpu()
            peak = audio.abs().max().clamp_min(1e-8)
            audio = audio / peak * 0.95
            path = wav_dir / f"{row['tag']}_{cfg['name']}.wav"
            torchaudio.save(str(path), audio[None], SR)
            with torch.inference_mode():
                mos = float(utmos(audio[None].to(device), SR)[0])
            segments, _ = asr.transcribe(audio.numpy().astype("float32"), language="ru", vad_filter=False)
            hyp = norm(" ".join(s.text for s in segments))
            vc_rows.append({
                "tag": row["tag"], "speaker": row["clonned_voice_hash"], "scheme": cfg["name"],
                "utmos": mos, "cer": cer(hyp, text), "wer": wer(hyp, text),
            })
            print(row["tag"], cfg["name"], f"wer={vc_rows[-1]['wer']:.3f}", f"utmos={mos:.3f}", flush=True)

    base_name = selected["variance"]["name"]
    vc_summary = []
    for cfg in run_cfgs:
        sub = [r for r in vc_rows if r["scheme"] == cfg["name"]]
        base = {r["tag"]: r for r in vc_rows if r["scheme"] == base_name}
        item = {"scheme": cfg["name"], "n": len(sub)}
        for k in ("wer", "cer", "utmos"):
            vals = np.array([r[k] for r in sub])
            item[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}
            if cfg["name"] != base_name:
                deltas = np.array([r[k] - base[r["tag"]][k] for r in sub])
                better = int(np.sum(deltas < 0)) if k in ("wer", "cer") else int(np.sum(deltas > 0))
                item[f"delta_{k}"] = {
                    "mean": float(deltas.mean()),
                    "median": float(np.median(deltas)),
                    "std": float(deltas.std(ddof=1)),
                    "n_better": better,
                    "n_tie": int(np.sum(np.abs(deltas) < 1e-8)),
                }
        vc_summary.append(item)

    (OUT / "vc.json").write_text(json.dumps({"summary": vc_summary, "rows": vc_rows}, ensure_ascii=False, indent=2))
    print(json.dumps({"selected": {k: v["name"] for k, v in selected.items()}, "vc": vc_summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
