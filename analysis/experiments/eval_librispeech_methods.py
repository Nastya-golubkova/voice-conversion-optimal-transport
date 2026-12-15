"""Our grouping methods on the same 1000 LibriSpeech pairs as eval_librispeech_1k.

variance K=2 is already in analysis/results/librispeech_1k and is not rerun.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
sys.path.insert(0, str(ROOT / "mkl-vc"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis/experiments"))

from faster_whisper import WhisperModel
from methods.adaptive_groups import groups as adaptive_groups
from methods.fixed_groups import groups as fixed_groups
from methods.greedy_pairs import groups as greedy_groups
from methods.hybrid_w16 import groups as hybrid_groups
from mkl import apply, cov_corr
from eval_librispeech_1k import cer, load_hifi, load_wav, transcribe, wer, whisper_dir
from speaker_similarity_xvector import embed, load_xvector

BASE = ROOT / "analysis/results/librispeech_1k"
FEAT = BASE / "features"
OUT = ROOT / "analysis/results/librispeech_1k_methods"
SCHEMES = (
    "corr_source",
    "corr_target",
    "fixed_k8",
    "adaptive_k8",
    "adaptive_k8_target",
    "hybrid_w16",
)


def mapped(src, ref, scheme):
    cov_s, corr_s, std_s = cov_corr(src.astype(np.float64))
    _, corr_t, std_t = cov_corr(ref.astype(np.float64))
    del cov_s
    if scheme == "corr_source":
        g = greedy_groups(corr_s)
    elif scheme == "corr_target":
        g = greedy_groups(corr_t)
    elif scheme == "fixed_k8":
        g = fixed_groups(corr_s, std_s, 8)
    elif scheme == "adaptive_k8":
        g = adaptive_groups(corr_s, std_s, kmax=8, tau=0.2)
    elif scheme == "adaptive_k8_target":
        g = adaptive_groups(corr_t, std_t, kmax=8, tau=0.2)
    elif scheme == "hybrid_w16":
        g = hybrid_groups(corr_s, std_s, window_size=16)
    else:
        raise KeyError(scheme)
    return apply(src.astype(np.float32), ref, g)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = json.loads((BASE / "pairs.json").read_text())
    base_rows = json.loads((BASE / "rows.json").read_text())
    base = {r["src"] + "->" + r["ref_speaker"]: r for r in base_rows}
    OUT.mkdir(parents=True, exist_ok=True)
    gen = load_hifi(device)
    xvec, fbank, xnorm = load_xvector(device)
    asr = WhisperModel(whisper_dir(), device="cuda", compute_type="float16")
    emb = {}

    def cached_emb(utt, path):
        if utt not in emb:
            wav = load_wav(path, device)
            wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
            emb[utt] = embed(xvec, fbank, xnorm, wav)
        return emb[utt]

    rows_path = OUT / "rows.json"
    rows = json.loads(rows_path.read_text()) if rows_path.exists() else []
    done = {(r["scheme"], r["src"], r["ref_speaker"]) for r in rows}
    print(f"resume {len(rows)}", flush=True)
    for n, pair in enumerate(pairs, 1):
        src = np.load(FEAT / f"{pair['src']}.npy")
        ref = np.load(FEAT / f"{pair['ref']}.npy")
        e_ref = cached_emb(pair["ref"], pair["ref_path"])
        for scheme in SCHEMES:
            key = (scheme, pair["src"], pair["tgt_speaker"])
            if key in done:
                continue
            feats = mapped(src, ref, scheme)
            with torch.inference_mode():
                wav = gen(torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)).squeeze().float().cpu()
            wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
            hyp = transcribe(asr, wav)
            e = embed(xvec, fbank, xnorm, wav.to(device))
            rows.append({
                "scheme": scheme,
                "src": pair["src"],
                "ref_speaker": pair["tgt_speaker"],
                "wer": wer(hyp, pair["text"]),
                "cer": cer(hyp, pair["text"]),
                "sim": float((e * e_ref).sum()),
            })
            done.add(key)
        if n % 10 == 0:
            rows_path.write_text(json.dumps(rows))
            print(f"{n}/{len(pairs)}", flush=True)
    rows_path.write_text(json.dumps(rows))

    summary = []
    for scheme in ("variance",) + SCHEMES:
        if scheme == "variance":
            sub = list(base.values())
        else:
            sub = [r for r in rows if r["scheme"] == scheme]
        item = {
            "scheme": scheme,
            "n": len(sub),
            "wer": float(np.mean([r["wer"] for r in sub])),
            "cer": float(np.mean([r["cer"] for r in sub])),
            "sim": float(np.mean([r["sim"] for r in sub])),
        }
        if scheme != "variance":
            d_wer, d_sim, better = [], [], 0
            for r in sub:
                b = base[r["src"] + "->" + r["ref_speaker"]]
                d_wer.append(r["wer"] - b["wer"])
                d_sim.append(r["sim"] - b["sim"])
                better += int(r["wer"] < b["wer"])
            item["delta_wer_vs_variance"] = float(np.mean(d_wer))
            item["delta_sim_vs_variance"] = float(np.mean(d_sim))
            item["wer_wins_vs_variance"] = better
            item["wer_losses_vs_variance"] = int(np.sum(np.array(d_wer) > 0))
        summary.append(item)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
