"""Reconstruction through prematch and ordinary HiFiGAN, raw WavLM vs MKL.

Training features of either vocoder are not in the repo. Distribution
comparisons are only among source WavLM frames, reference frames, and the
MKL map of the source. Same 100 cross-text pairs as eval_100_cross.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
sys.path.insert(0, str(ROOT / "mkl-vc"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, "/home/jovyan/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0")

from faster_whisper import WhisperModel
from hifigan.models import Generator as HiFiGAN
from hifigan.utils import AttrDict
from methods.variance import groups as variance_groups
from mkl import apply, cov_corr
from speechmos.utmos22.strong.model import UTMOS22Strong

FEAT = ROOT / "analysis/results/features"
PAIRS = ROOT / "analysis/results/eval100_cross/pairs.json"
TSV = ROOT / "data/poetry_vs_analytics_100.tsv"
OUT = ROOT / "analysis/results/vocoder_mismatch"
CKPT = {
    "prematch": ROOT / "analysis/ckpts/prematch_g_02500000.pt",
    "ordinary": ROOT / "analysis/ckpts/g_02500000.pt",
}
UTMOS_CKPT = Path("/home/jovyan/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt")
WHISPER = (
    "/home/jovyan/.cache/huggingface/hub/models--Systran--faster-whisper-medium/"
    "snapshots/08e178d48790749d25932bbc082711ddcfdfbc4f"
)
SR = 16000
LISTEN = ("r000", "r001", "r004")
RNG = np.random.default_rng(0)


def norm(text: str) -> str:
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
    return None if not ref else levenshtein(list(hyp), list(ref)) / len(ref)


def wer(hyp, ref):
    rh, rr = hyp.split(), ref.split()
    return None if not rr else levenshtein(rh, rr) / len(rr)


def load_hifi(path, device):
    with open(ROOT / "mkl-vc/hifigan/config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    gen.load_state_dict(torch.load(path, map_location=device, weights_only=False)["generator"])
    gen.eval()
    gen.remove_weight_norm()
    return gen


def vocode(gen, feats, device):
    with torch.inference_mode():
        wav = gen(torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)).squeeze().float().cpu()
    return wav / wav.abs().max().clamp_min(1e-8) * 0.95


def score_audio(wav, text, utmos, asr, device):
    with torch.inference_mode():
        mos = float(utmos(wav[None].to(device), SR)[0])
    segments, _ = asr.transcribe(wav.numpy().astype("float32"), language="ru", vad_filter=False)
    hyp = norm(" ".join(s.text for s in segments))
    return {"utmos": mos, "wer": wer(hyp, text), "cer": cer(hyp, text)}


def load_original(path):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    wav = wav.squeeze(0)
    return wav / wav.abs().max().clamp_min(1e-8) * 0.95


def nn_stats(query, bank, n=200):
    take = min(n, query.shape[0])
    idx = RNG.choice(query.shape[0], size=take, replace=False)
    q = query[idx].astype(np.float64)
    b = bank.astype(np.float64)
    q2 = np.sum(q * q, axis=1, keepdims=True)
    b2 = np.sum(b * b, axis=1, keepdims=True)
    dist = np.sqrt(np.maximum(q2 + b2.T - 2 * q @ b.T, 0))
    nearest = dist.min(axis=1)
    return float(nearest.mean()), float(np.median(nearest))


def feature_row(src, ref, mapped):
    src64, ref64, map64 = src.astype(np.float64), ref.astype(np.float64), mapped.astype(np.float64)
    rel = float(np.linalg.norm(map64 - src64) / np.linalg.norm(src64))
    nn_ref_mean, nn_ref_med = nn_stats(map64, ref64)
    nn_src_mean, nn_src_med = nn_stats(map64, src64)
    return {
        "rel_l2": rel,
        "src_frame_norm_mean": float(np.linalg.norm(src64, axis=1).mean()),
        "mkl_frame_norm_mean": float(np.linalg.norm(map64, axis=1).mean()),
        "ref_frame_norm_mean": float(np.linalg.norm(ref64, axis=1).mean()),
        "src_dim_std_mean": float(src64.std(0).mean()),
        "mkl_dim_std_mean": float(map64.std(0).mean()),
        "ref_dim_std_mean": float(ref64.std(0).mean()),
        "mean_abs_shift": float(np.abs(map64.mean(0) - src64.mean(0)).mean()),
        "nn_mkl_to_ref_mean": nn_ref_mean,
        "nn_mkl_to_ref_median": nn_ref_med,
        "nn_mkl_to_src_mean": nn_src_mean,
        "nn_mkl_to_src_median": nn_src_med,
    }


def pca_svg(clouds, path):
    names = list(clouds)
    blocks = [clouds[n].astype(np.float64) for n in names]
    cat = np.concatenate(blocks, axis=0)
    cat = cat - cat.mean(0)
    _, _, vt = np.linalg.svd(cat, full_matrices=False)
    proj = [b @ vt[:2].T for b in blocks]
    pts = np.concatenate(proj, axis=0)
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1e-8)
    colors = ("#1f4e79", "#c45911", "#548235")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480" viewBox="0 0 640 480">',
        '<rect width="640" height="480" fill="white"/>',
    ]
    for color, xy, name in zip(colors, proj, names):
        for x, y in xy[:: max(1, len(xy) // 400)]:
            px = 40 + 520 * (x - lo[0]) / span[0]
            py = 440 - 400 * (y - lo[1]) / span[1]
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.6" fill="{color}" opacity="0.45"/>')
        parts.append(f'<text x="40" y="{20 + 16 * names.index(name)}" fill="{color}" font-size="14">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def agg(rows, key):
    v = np.array([r[key] for r in rows], float)
    return {"mean": float(v.mean()), "median": float(np.median(v))}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = json.loads(PAIRS.read_text())
    texts = {}
    wavs = {}
    for i, row in enumerate(csv.DictReader(TSV.open(), delimiter="\t")):
        tag = f"r{i:03d}"
        texts[tag] = norm(row["orig_text"])
        wavs[tag] = row["wav1"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "wavs").mkdir(exist_ok=True)
    gens = {name: load_hifi(path, device) for name, path in CKPT.items()}
    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(UTMOS_CKPT, map_location="cpu", weights_only=False))
    utmos = utmos.to(device).eval()
    asr = WhisperModel(WHISPER, device=device, compute_type="float16")

    rows = []
    feat_rows = []
    clouds = {"source": [], "mkl": [], "reference": []}
    for n, pair in enumerate(pairs, 1):
        tag, ref_tag = pair["tag"], pair["ref_tag"]
        src = np.load(FEAT / f"{tag}_src.npy")
        ref = np.load(FEAT / f"{ref_tag}_ref.npy")
        _, _, std = cov_corr(src)
        mapped = apply(src, ref, variance_groups(std))
        feat = feature_row(src, ref, mapped)
        feat["tag"] = tag
        feat_rows.append(feat)
        if len(clouds["source"]) < 8:
            take = min(150, src.shape[0])
            sel = RNG.choice(src.shape[0], size=take, replace=False)
            clouds["source"].append(src[sel])
            clouds["mkl"].append(mapped[sel])
            clouds["reference"].append(ref[RNG.choice(ref.shape[0], size=min(150, ref.shape[0]), replace=False)])
        text = texts[tag]
        conditions = {
            "original": load_original(wavs[tag]),
            "raw_prematch": vocode(gens["prematch"], src, device),
            "raw_ordinary": vocode(gens["ordinary"], src, device),
            "mkl_prematch": vocode(gens["prematch"], mapped, device),
            "mkl_ordinary": vocode(gens["ordinary"], mapped, device),
        }
        rec = {"tag": tag, "speaker": pair["speaker"], "ref_tag": ref_tag}
        for name, wav in conditions.items():
            scored = score_audio(wav, text, utmos, asr, device)
            rec[name] = scored
            if tag in LISTEN:
                path = OUT / "wavs" / f"{tag}_{name}.wav"
                torchaudio.save(str(path), wav[None], SR)
                rec[name]["wav"] = str(path.relative_to(ROOT))
        rows.append(rec)
        print(
            f"{n}/100 {tag} "
            f"raw_pre={rec['raw_prematch']['utmos']:.2f} raw_ord={rec['raw_ordinary']['utmos']:.2f} "
            f"mkl_pre={rec['mkl_prematch']['utmos']:.2f} mkl_ord={rec['mkl_ordinary']['utmos']:.2f} "
            f"wer_mkl_pre={rec['mkl_prematch']['wer']:.3f}",
            flush=True,
        )
        if n % 10 == 0:
            (OUT / "rows.json").write_text(json.dumps(rows))

    pca_svg({k: np.concatenate(v, 0) for k, v in clouds.items()}, OUT / "pca.svg")
    names = ("original", "raw_prematch", "raw_ordinary", "mkl_prematch", "mkl_ordinary")
    summary = {}
    for name in names:
        summary[name] = {k: agg([r[name] for r in rows], k) for k in ("utmos", "wer", "cer")}
    feat_summary = {}
    for key in feat_rows[0]:
        if key == "tag":
            continue
        vals = np.array([r[key] for r in feat_rows], float)
        feat_summary[key] = {"mean": float(vals.mean()), "median": float(np.median(vals))}
    payload = {
        "n": len(rows),
        "vocoder_input": "both checkpoints use config_v1_wavlm.json: (batch, frames, 1024), linear to 512, hop 320, 16 kHz, tanh output, no extra feature normalization",
        "training_features": "not available for either checkpoint",
        "summary": summary,
        "features": feat_summary,
    }
    (OUT / "rows.json").write_text(json.dumps(rows))
    (OUT / "features.json").write_text(json.dumps(feat_rows))
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
