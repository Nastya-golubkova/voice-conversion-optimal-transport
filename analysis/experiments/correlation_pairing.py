"""K=2 variance pairing vs greedy correlation pairing.

Gaussian OT inside each pair is unchanged. Only the partition changes.
Source-correlation pairing is the main condition. Target-correlation pairing
is an ablation. Optimal matching is not run here.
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
sys.path.insert(0, "/home/jovyan/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0")

from hifigan.models import Generator as HiFiGAN  # noqa: E402
from hifigan.utils import AttrDict  # noqa: E402
from wavlm.WavLM import WavLM, WavLMConfig  # noqa: E402

WAVLM_CKPT = Path(
    "/home/jovyan/.cache/s3prl/download/"
    "f2d5200177fd6a33b278b7b76b454f25cd8ee866d55c122e69fccf6c7467d37d.wavlm_large.pt"
)
HIFIGAN_CKPT = ROOT / "analysis" / "ckpts" / "prematch_g_02500000.pt"
UTMOS_CKPT = Path("/home/jovyan/shares/SR008.fs2/emlagutin/Amphion/utmos22_strong_step7459_v1.pt")
TSV = ROOT / "data" / "poetry_vs_analytics_100.tsv"
FEAT = ROOT / "analysis" / "results" / "features"
OUT = ROOT / "analysis" / "results" / "pairing"
SR = 16000
LAYER = 6
DIM = 1024
UTTS_PER_SPEAKER = 5


def select_rows():
    rows = list(csv.DictReader(TSV.open(), delimiter="\t"))
    kept, counts = [], {}
    for i, row in enumerate(rows):
        spk = row["clonned_voice_hash"]
        counts[spk] = counts.get(spk, 0) + 1
        if counts[spk] <= UTTS_PER_SPEAKER:
            row = dict(row)
            row["row_index"] = i
            row["tag"] = f"r{i:03d}"
            kept.append(row)
    return kept


def cov_corr(x: np.ndarray):
    xc = x - x.mean(0, keepdims=True)
    cov = (xc.T @ xc) / (x.shape[0] - 1)
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    std = np.maximum(std, 1e-8)
    corr = cov / std[:, None] / std[None, :]
    np.fill_diagonal(corr, 1.0)
    return cov, corr


def greedy_pairs(corr: np.ndarray):
    strength = np.abs(corr)
    np.fill_diagonal(strength, -1.0)
    order = np.argsort(strength.ravel())[::-1]
    used = np.zeros(corr.shape[0], dtype=bool)
    pairs = []
    dim = corr.shape[0]
    for idx in order:
        i, j = divmod(int(idx), dim)
        if i == j or used[i] or used[j]:
            continue
        used[i] = used[j] = True
        pairs.append((i, j))
        if len(pairs) == dim // 2:
            break
    return pairs


def variance_pairs(src: np.ndarray):
    order = np.argsort(src.std(0))[::-1]
    return [(int(order[i]), int(order[i + 1])) for i in range(0, DIM, 2)]


def pairing_metrics(cov, corr, pairs):
    dim = corr.shape[0]
    iu = np.triu_indices(dim, 1)
    abs_c = np.abs(corr[iu])
    chosen = np.array([(abs(corr[i, j])) for i, j in pairs])
    chosen_set = {tuple(sorted(p)) for p in pairs}
    strong = np.flatnonzero(abs_c > 0.3)
    strong_hit = 0
    for t in strong:
        key = tuple(sorted((int(iu[0][t]), int(iu[1][t]))))
        strong_hit += key in chosen_set
    top = np.argpartition(abs_c, -200)[-200:]
    top_hit = 0
    for t in top:
        key = tuple(sorted((int(iu[0][t]), int(iu[1][t]))))
        top_hit += key in chosen_set
    off_energy = np.sum(cov[iu] ** 2)
    inside = np.sum([(cov[i, j] ** 2) for i, j in pairs])
    # block-diagonal Frobenius after placing each pair in a 2x2 block
    perm = np.array([d for pair in pairs for d in pair])
    cov_p = cov[np.ix_(perm, perm)]
    mask = np.zeros_like(cov_p)
    for b in range(dim // 2):
        mask[2 * b : 2 * b + 2, 2 * b : 2 * b + 2] = 1
    diff = cov_p * (1 - mask)
    fro = np.linalg.norm(cov_p, ord="fro")
    return {
        "within_mean_abs_corr": float(chosen.mean()),
        "within_median_abs_corr": float(np.median(chosen)),
        "sum_abs_corr": float(chosen.sum()),
        "strong_gt_0p3_captured_frac": float(strong_hit / max(len(strong), 1)),
        "n_strong_gt_0p3": int(len(strong)),
        "top200_captured_frac": float(top_hit / 200),
        "offdiag_energy_outside_frac": float(1 - inside / off_energy) if off_energy else 0.0,
        "frobenius_ratio": float(np.linalg.norm(diff, ord="fro") / fro),
    }


def mkl_map(a, b):
    eps = 2.2204e-16
    da2, ua = np.linalg.eig(a)
    da2 = np.diag(np.real(da2))
    da2[da2 < 0] = 0
    da = np.sqrt(da2 + eps)
    c = da @ np.transpose(ua) @ b @ ua @ da
    dc2, uc = np.linalg.eig(c)
    dc2 = np.diag(np.real(dc2))
    dc2[dc2 < 0] = 0
    dc = np.sqrt(dc2 + eps)
    da_inv = np.diag(1 / np.diag(da))
    t = ua @ da_inv @ uc @ dc @ np.transpose(uc) @ da_inv @ np.transpose(ua)
    return np.real(t)


def apply_paired_mkl(src, ref, pairs):
    perm = np.array([d for pair in pairs for d in pair])
    x0 = src[:, perm]
    x1 = ref[:, perm]
    xr = np.zeros_like(x0)
    for i in range(0, DIM, 2):
        a = np.cov(x0[:, i : i + 2], rowvar=False)
        b = np.cov(x1[:, i : i + 2], rowvar=False)
        t = mkl_map(a, b)
        xr[:, i : i + 2] = (x0[:, i : i + 2] - x0[:, i : i + 2].mean(0)) @ t + x1[:, i : i + 2].mean(0)
    out = np.zeros_like(xr)
    out[:, perm] = xr
    return out.astype(np.float32)


def load_models(device):
    ckpt = torch.load(WAVLM_CKPT, map_location="cpu", weights_only=False)
    wavlm = WavLM(WavLMConfig(ckpt["cfg"]))
    wavlm.load_state_dict(ckpt["model"])
    wavlm = wavlm.to(device).eval()

    with open(MKL / "hifigan" / "config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    gen.load_state_dict(torch.load(HIFIGAN_CKPT, map_location=device, weights_only=False)["generator"])
    gen.eval()
    gen.remove_weight_norm()

    utmos = None
    try:
        from speechmos.utmos22.strong.model import UTMOS22Strong

        utmos = UTMOS22Strong()
        state = torch.load(UTMOS_CKPT, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        utmos.load_state_dict(state)
        utmos = utmos.to(device).eval()
    except Exception as exc:
        print("UTMOS unavailable:", exc, flush=True)
        utmos = None
    return wavlm, gen, utmos


@torch.inference_mode()
def embed(wavlm, wav: torch.Tensor, device):
    if wav.dim() == 1:
        wav = wav[None]
    rep, _ = wavlm.extract_features(wav.to(device), output_layer=LAYER, ret_layer_results=False)
    vec = rep.squeeze(0).mean(0)
    vec = vec / vec.norm().clamp_min(1e-8)
    return vec


def cosine(a, b):
    return float(torch.dot(a, b))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = select_rows()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    factor_rows = []
    for row in rows:
        src = np.load(FEAT / f"{row['tag']}_src.npy")
        ref = np.load(FEAT / f"{row['tag']}_ref.npy")
        cov_s, corr_s = cov_corr(src)
        cov_t, corr_t = cov_corr(ref)
        schemes = {
            "variance": variance_pairs(src),
            "corr_source": greedy_pairs(corr_s),
            "corr_target": greedy_pairs(corr_t),
        }
        for name, pairs in schemes.items():
            for side, cov, corr in (("source", cov_s, corr_s), ("target", cov_t, corr_t)):
                met = pairing_metrics(cov, corr, pairs)
                factor_rows.append({
                    "tag": row["tag"],
                    "speaker": row["clonned_voice_hash"],
                    "scheme": name,
                    "evaluated_on": side,
                    **met,
                })
        print("paired", row["tag"], flush=True)

    def agg(scheme, side):
        sub = [r for r in factor_rows if r["scheme"] == scheme and r["evaluated_on"] == side]
        keys = [k for k in sub[0] if k not in ("tag", "speaker", "scheme", "evaluated_on", "n_strong_gt_0p3")]
        out = {"scheme": scheme, "evaluated_on": side, "n": len(sub)}
        for k in keys:
            v = np.array([r[k] for r in sub], float)
            out[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
        return out

    summary = [agg(s, side) for s in ("variance", "corr_source", "corr_target") for side in ("source", "target")]
    (OUT / "factorization.json").write_text(json.dumps({"summary": summary, "rows": factor_rows}))
    print("factorization summary", flush=True)
    for row in summary:
        print(row["scheme"], row["evaluated_on"],
              f"within={row['within_mean_abs_corr']['mean']:.3f}",
              f"top200={row['top200_captured_frac']['mean']:.3f}",
              f"strong={row['strong_gt_0p3_captured_frac']['mean']:.3f}",
              f"off={row['offdiag_energy_outside_frac']['mean']:.3f}",
              f"fro={row['frobenius_ratio']['mean']:.3f}", flush=True)

    wavlm, gen, utmos = load_models(device)
    vc_rows = []
    wav_dir = OUT / "wavs"
    wav_dir.mkdir(exist_ok=True)
    for row in rows:
        src = np.load(FEAT / f"{row['tag']}_src.npy")
        ref = np.load(FEAT / f"{row['tag']}_ref.npy")
        _, corr_s = cov_corr(src)
        _, corr_t = cov_corr(ref)
        schemes = {
            "variance": variance_pairs(src),
            "corr_source": greedy_pairs(corr_s),
            "corr_target": greedy_pairs(corr_t),
        }
        src_wav, sr = torchaudio.load(row["wav1"])
        ref_wav, sr_r = torchaudio.load(row["clonned_wav"])
        if src_wav.shape[0] > 1:
            src_wav = src_wav.mean(0, keepdim=True)
        if ref_wav.shape[0] > 1:
            ref_wav = ref_wav.mean(0, keepdim=True)
        if sr != SR:
            src_wav = torchaudio.functional.resample(src_wav, sr, SR)
        if sr_r != SR:
            ref_wav = torchaudio.functional.resample(ref_wav, sr_r, SR)
        src_emb = embed(wavlm, src_wav, device)
        ref_emb = embed(wavlm, ref_wav, device)
        for name, pairs in schemes.items():
            mapped = apply_paired_mkl(src, ref, pairs)
            with torch.inference_mode():
                audio = gen(torch.from_numpy(mapped)[None].to(device)).squeeze().cpu()
            peak = audio.abs().max().clamp_min(1e-8)
            audio = audio / peak * 0.95
            path = wav_dir / f"{row['tag']}_{name}.wav"
            torchaudio.save(str(path), audio[None], SR)
            conv_emb = embed(wavlm, audio, device)
            rec = {
                "tag": row["tag"],
                "speaker": row["clonned_voice_hash"],
                "scheme": name,
                "sim_to_ref": cosine(conv_emb, ref_emb),
                "sim_to_src": cosine(conv_emb, src_emb),
                "src_ref_sim": cosine(src_emb, ref_emb),
                "seconds": float(audio.shape[0] / SR),
            }
            if utmos is not None:
                with torch.inference_mode():
                    rec["utmos"] = float(utmos(audio[None].to(device), SR)[0])
            vc_rows.append(rec)
            print(row["tag"], name, f"sim_ref={rec['sim_to_ref']:.3f}", flush=True)

    vc_summary = []
    for name in ("variance", "corr_source", "corr_target"):
        sub = [r for r in vc_rows if r["scheme"] == name]
        item = {"scheme": name, "n": len(sub)}
        for k in ("sim_to_ref", "sim_to_src"):
            v = np.array([r[k] for r in sub])
            item[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
        if "utmos" in sub[0]:
            v = np.array([r["utmos"] for r in sub])
            item["utmos"] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
        vc_summary.append(item)
    (OUT / "vc.json").write_text(json.dumps({"summary": vc_summary, "rows": vc_rows}, indent=2))
    print("VC", vc_summary, flush=True)


if __name__ == "__main__":
    main()
