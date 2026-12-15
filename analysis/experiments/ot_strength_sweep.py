"""Partial MKL: X_lambda = X + lambda * (T(X) - X), lambda in {0, 0.25, 0.5, 0.75, 1}.

The map T is the variance K=2 Gaussian OT and is not refit per lambda.
Vocoder is the ordinary HiFiGAN, fixed before looking at this sweep:
the prematch checkpoint was trained on kNN-mixed features.
Same 100 cross-text pairs as eval_100_cross.
Speaker-verification weights in the cache do not load without the upstream class,
so speaker similarity is not reported.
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
OUT = ROOT / "analysis/results/ot_strength"
CKPT = ROOT / "analysis/ckpts/g_02500000.pt"
UTMOS_CKPT = Path("/home/jovyan/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt")
WHISPER = (
    "/home/jovyan/.cache/huggingface/hub/models--Systran--faster-whisper-medium/"
    "snapshots/08e178d48790749d25932bbc082711ddcfdfbc4f"
)
SR = 16000
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
LISTEN = ("r000", "r001", "r004")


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


def cluster_bootstrap(rows, key, speakers, baseline_key, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    by = {}
    for row, spk in zip(rows, speakers):
        by.setdefault(spk, []).append(row[key] - row[baseline_key])
    groups = list(by.values())
    means = []
    for _ in range(n):
        draw = rng.integers(0, len(groups), size=len(groups))
        vals = np.concatenate([groups[i] for i in draw])
        means.append(vals.mean())
    means = np.sort(means)
    return {
        "mean": float(np.mean([row[key] - row[baseline_key] for row in rows])),
        "ci_low": float(means[int(0.025 * n)]),
        "ci_high": float(means[int(0.975 * n) - 1]),
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = json.loads(PAIRS.read_text())
    texts = {}
    for i, row in enumerate(csv.DictReader(TSV.open(), delimiter="\t")):
        texts[f"r{i:03d}"] = norm(row["orig_text"])
    with open(ROOT / "mkl-vc/hifigan/config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    gen.load_state_dict(torch.load(CKPT, map_location=device, weights_only=False)["generator"])
    gen.eval()
    gen.remove_weight_norm()
    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(UTMOS_CKPT, map_location="cpu", weights_only=False))
    utmos = utmos.to(device).eval()
    asr = WhisperModel(WHISPER, device=device, compute_type="float16")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "wavs").mkdir(exist_ok=True)
    rows = []
    for n, pair in enumerate(pairs, 1):
        tag = pair["tag"]
        src = np.load(FEAT / f"{tag}_src.npy").astype(np.float64)
        ref = np.load(FEAT / f"{pair['ref_tag']}_ref.npy")
        _, _, std = cov_corr(src)
        mapped = apply(src.astype(np.float32), ref, variance_groups(std)).astype(np.float64)
        rec = {"tag": tag, "speaker": pair["speaker"]}
        for lam in LAMBDAS:
            feats = (src + lam * (mapped - src)).astype(np.float32)
            with torch.inference_mode():
                wav = gen(torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)).squeeze().float().cpu()
            wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
            key = f"l{lam:.2f}"
            with torch.inference_mode():
                mos = float(utmos(wav[None].to(device), SR)[0])
            segments, _ = asr.transcribe(wav.numpy().astype("float32"), language="ru", vad_filter=False)
            hyp = norm(" ".join(s.text for s in segments))
            text = texts[tag]
            rec[key] = {"utmos": mos, "wer": wer(hyp, text), "cer": cer(hyp, text), "lambda": lam}
            if tag in LISTEN:
                path = OUT / "wavs" / f"{tag}_{key}.wav"
                torchaudio.save(str(path), wav[None], SR)
                rec[key]["wav"] = str(path.relative_to(ROOT))
        rows.append(rec)
        print(f"{n}/100 {tag} " + " ".join(f"{k}={rec[k]['utmos']:.2f}/{rec[k]['wer']:.3f}" for k in rec if k.startswith("l")), flush=True)
        if n % 10 == 0:
            (OUT / "rows.json").write_text(json.dumps(rows))

    flat = []
    speakers = []
    for rec in rows:
        item = {"tag": rec["tag"], "speaker": rec["speaker"]}
        for lam in LAMBDAS:
            key = f"l{lam:.2f}"
            for metric in ("utmos", "wer", "cer"):
                item[f"{key}_{metric}"] = rec[key][metric]
        flat.append(item)
        speakers.append(rec["speaker"])
    summary = []
    for lam in LAMBDAS:
        key = f"l{lam:.2f}"
        item = {"lambda": lam, "n": len(flat)}
        for metric in ("utmos", "wer", "cer"):
            vals = np.array([r[f"{key}_{metric}"] for r in flat], float)
            item[metric] = {"mean": float(vals.mean()), "median": float(np.median(vals))}
            if lam not in (0.0, 1.0):
                item[f"delta_{metric}_vs_0"] = cluster_bootstrap(flat, f"{key}_{metric}", speakers, "l0.00_" + metric)
                item[f"delta_{metric}_vs_1"] = cluster_bootstrap(flat, f"{key}_{metric}", speakers, "l1.00_" + metric)
        summary.append(item)
    (OUT / "rows.json").write_text(json.dumps(rows))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
