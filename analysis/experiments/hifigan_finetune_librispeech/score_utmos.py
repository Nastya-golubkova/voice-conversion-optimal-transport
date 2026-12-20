#!/usr/bin/env python3
"""UTMOS strong on raw WavLM reconstruction and the same 1000 MKL pairs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/jovyan/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0")

from common import (  # noqa: E402
    EXP_DIR,
    HOP,
    ROOT,
    extract_wavlm,
    load_generator,
    load_waveform,
    load_wavlm,
)
from mkl import apply, cov_corr  # noqa: E402
from methods.variance import groups as variance_groups  # noqa: E402
from speechmos.utmos22.strong.model import UTMOS22Strong  # noqa: E402

PAIRS = ROOT / "analysis/results/librispeech_1k/pairs.json"
FEAT = ROOT / "analysis/results/librispeech_1k/features"
UTMOS_CKPT = Path("/home/jovyan/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt")
OLD = "/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion"


def fix(path: str) -> str:
    if not Path(path).exists() and path.startswith(OLD):
        return str(ROOT / path[len(OLD) + 1:])
    return path


def peak(wav: torch.Tensor) -> torch.Tensor:
    return wav / wav.abs().max().clamp_min(1e-8) * 0.95


def mos(model, wav: torch.Tensor, device) -> float:
    with torch.inference_mode():
        return float(model(peak(wav)[None].to(device), 16000)[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned", type=Path, default=EXP_DIR / "run/g_0004501.pt")
    parser.add_argument("--out", type=Path, default=EXP_DIR / "evaluation")
    args = parser.parse_args()
    finetuned_path = args.finetuned
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "utmos.json"
    partial_path = out_dir / "utmos_mkl.jsonl"

    device = torch.device("cuda")
    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(UTMOS_CKPT, map_location="cpu", weights_only=False))
    utmos = utmos.to(device).eval()
    baseline = load_generator(ROOT / "analysis/ckpts/g_02500000.pt", device, remove_weight_norm=True)
    finetuned = load_generator(finetuned_path, device, remove_weight_norm=True)
    wavlm = load_wavlm(device)

    recon = []
    files = sorted((ROOT / "data/librispeech/LibriSpeech/test-clean").glob("*/*/*.flac"))
    step = max(len(files) // 32, 1)
    for path in files[::step][:32]:
        wav = load_waveform(path).to(device)
        feat = extract_wavlm(wavlm, wav)
        target = wav[:, : feat.shape[0] * HOP].squeeze(0).float()
        with torch.inference_mode():
            base = baseline(feat[None].to(device)).squeeze().float().cpu()
            fine = finetuned(feat[None].to(device)).squeeze().float().cpu()
        recon.append({
            "utt": path.stem,
            "original": mos(utmos, target.cpu(), device),
            "baseline": mos(utmos, base, device),
            "finetuned": mos(utmos, fine, device),
        })
        print("recon", recon[-1], flush=True)
    del wavlm
    torch.cuda.empty_cache()

    done = {}
    if partial_path.exists():
        for line in partial_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["key"]] = row
    mkl_rows = []
    pairs = json.loads(PAIRS.read_text())
    partial_f = partial_path.open("a")
    for i, pair in enumerate(pairs, 1):
        key = pair["src"] + "->" + pair["ref"]
        if key in done:
            mkl_rows.append(done[key])
            continue
        src = np.load(FEAT / f"{pair['src']}.npy")
        ref = np.load(FEAT / f"{pair['ref']}.npy")
        _, _, std = cov_corr(src.astype(np.float64))
        mapped = apply(src.astype(np.float32), ref, variance_groups(std))
        feat = torch.from_numpy(np.ascontiguousarray(mapped))[None].to(device)
        with torch.inference_mode():
            base = baseline(feat).squeeze().float().cpu()
            fine = finetuned(feat).squeeze().float().cpu()
        row = {"key": key, "src": pair["src"], "ref": pair["ref"], "baseline": mos(utmos, base, device), "finetuned": mos(utmos, fine, device)}
        mkl_rows.append(row)
        partial_f.write(json.dumps(row) + "\n")
        partial_f.flush()
        if i % 50 == 0 or i == 1:
            print(f"mkl {i}/{len(pairs)} {row['baseline']:.3f} {row['finetuned']:.3f}", flush=True)
    partial_f.close()

    def mean(rows, key):
        return float(np.mean([r[key] for r in rows]))

    summary = {
        "checkpoint": str(finetuned_path),
        "utmos": "UTMOS22 strong, step7459",
        "raw_reconstruction": {
            "n": len(recon),
            "original": mean(recon, "original"),
            "baseline": mean(recon, "baseline"),
            "finetuned": mean(recon, "finetuned"),
            "rows": recon,
        },
        "mkl": {
            "n": len(mkl_rows),
            "baseline": mean(mkl_rows, "baseline"),
            "finetuned": mean(mkl_rows, "finetuned"),
        },
    }
    result_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] if k != "raw_reconstruction" else {kk: summary[k][kk] for kk in ("n", "original", "baseline", "finetuned")} for k in summary}, indent=2))


if __name__ == "__main__":
    main()
