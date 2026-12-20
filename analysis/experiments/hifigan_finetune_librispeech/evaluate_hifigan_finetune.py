#!/usr/bin/env python3
"""Compare the original ordinary HiFi-GAN with a fine-tuned generator.

Raw reconstruction uses test-clean only at this stage. MKL conversion reuses
the existing 1000-pair list, cached WavLM features, and variance-group mapping.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

from common import (
    EXP_DIR,
    HOP,
    ROOT,
    extract_wavlm,
    hifigan_config,
    load_generator,
    load_waveform,
    load_wavlm,
)
from hifigan.meldataset import LogMelSpectrogram

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis/experiments"))

PAIRS = ROOT / "analysis/results/librispeech_1k/pairs.json"
FEAT = ROOT / "analysis/results/librispeech_1k/features"
CLEAN = ROOT / "data/librispeech/LibriSpeech/test-clean"


def mel_l1(melspec, reference: torch.Tensor, prediction: torch.Tensor) -> float:
    n = min(reference.shape[-1], prediction.shape[-1])
    a = melspec(reference[..., :n][None])
    b = melspec(prediction[..., :n][None])
    frames = min(a.shape[-1], b.shape[-1])
    return float(F_l1(a[..., :frames], b[..., :frames]))


def F_l1(a, b):
    return torch.nn.functional.l1_loss(a, b)


def fixed_test_files(n: int) -> list[Path]:
    files = sorted(CLEAN.glob("*/*/*.flac"))
    if n < len(files):
        step = max(len(files) // n, 1)
        files = files[::step][:n]
    return files


def reconstruction(baseline, finetuned, wavlm, melspec, device, n: int, out: Path):
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(fixed_test_files(n)):
        wav = load_waveform(path).to(device)
        feat = extract_wavlm(wavlm, wav)
        target = wav[:, : feat.shape[0] * HOP].squeeze(0).float()
        with torch.inference_mode():
            base = baseline(feat[None].to(device)).squeeze().float()
            fine = finetuned(feat[None].to(device)).squeeze().float()
        row = {
            "utt": path.stem,
            "baseline_mel": mel_l1(melspec, target, base),
            "finetuned_mel": mel_l1(melspec, target, fine),
        }
        rows.append(row)
        if i < 8:
            torchaudio.save(str(out / f"{path.stem}_original.wav"), target[None].cpu(), 16000)
            torchaudio.save(str(out / f"{path.stem}_baseline.wav"), base[None].clamp(-1, 1).cpu(), 16000)
            torchaudio.save(str(out / f"{path.stem}_finetuned.wav"), fine[None].clamp(-1, 1).cpu(), 16000)
        print(json.dumps(row), flush=True)
    return {
        "n": len(rows),
        "baseline_mel": float(np.mean([r["baseline_mel"] for r in rows])),
        "finetuned_mel": float(np.mean([r["finetuned_mel"] for r in rows])),
        "rows": rows,
    }


def _norm(text: str) -> str:
    import re
    text = text.lower()
    text = re.sub(r"[^0-9a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _lev(a, b) -> int:
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def mkl_conversion(baseline, finetuned, device, limit: int | None, out: Path):
    from mkl import apply, cov_corr
    from methods.variance import groups as variance_groups

    scorers = {}
    try:
        from faster_whisper import WhisperModel
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.Xvector import Xvector
        from speechbrain.processing.features import InputNormalization
        from speaker_similarity_xvector import embed
        whisper_root = Path("/home/jovyan/.cache/huggingface/hub/models--Systran--faster-whisper-base/snapshots")
        snaps = sorted(whisper_root.glob("*"))
        if not snaps:
            raise FileNotFoundError(whisper_root)
        scorers["asr"] = WhisperModel(str(snaps[-1]), device="cuda", compute_type="float16")
        xvec = Xvector(
            in_channels=24,
            activation=torch.nn.LeakyReLU,
            tdnn_blocks=5,
            tdnn_channels=[512, 512, 512, 512, 1500],
            tdnn_kernel_sizes=[5, 3, 3, 1, 1],
            tdnn_dilations=[1, 2, 3, 1, 1],
            lin_neurons=512,
        ).to(device).eval()
        xvec.load_state_dict(torch.load(ROOT / "analysis/ckpts/xvector/embedding_model.ckpt", map_location=device, weights_only=False), strict=True)
        scorers["xvec"] = (
            xvec,
            Fbank(n_mels=24).to(device).eval(),
            InputNormalization(norm_type="sentence", std_norm=False).to(device).eval(),
        )
        scorers["embed"] = embed
    except Exception as exc:
        scorers = {"error": f"{type(exc).__name__}: {exc}"}

    old_root = "/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion"
    pairs = json.loads(PAIRS.read_text())
    for pair in pairs:
        for key in ("src_path", "ref_path"):
            path = pair[key]
            if not Path(path).exists() and path.startswith(old_root):
                pair[key] = str(ROOT / path[len(old_root) + 1:])
    if limit:
        pairs = pairs[:limit]
    out.mkdir(parents=True, exist_ok=True)
    bucket = {"baseline": [], "finetuned": []}
    ref_cache = {}
    for i, pair in enumerate(pairs):
        src = np.load(FEAT / f"{pair['src']}.npy")
        ref = np.load(FEAT / f"{pair['ref']}.npy")
        _, _, std = cov_corr(src.astype(np.float64))
        mapped = apply(src.astype(np.float32), ref, variance_groups(std))
        feat = torch.from_numpy(np.ascontiguousarray(mapped))[None].to(device)
        with torch.inference_mode():
            waves = {
                "baseline": baseline(feat).squeeze().float().cpu(),
                "finetuned": finetuned(feat).squeeze().float().cpu(),
            }
        for name, wav in waves.items():
            if i < 8:
                torchaudio.save(str(out / f"{pair['src']}_to_{pair['tgt_speaker']}_{name}.wav"), wav[None].clamp(-1, 1), 16000)
            row = {"src": pair["src"], "ref": pair["ref"]}
            if "asr" in scorers:
                peak = wav / wav.abs().max().clamp_min(1e-8) * 0.95
                hyp = _norm(" ".join(s.text for s in scorers["asr"].transcribe(peak.numpy(), language="en", vad_filter=False)[0]))
                ref_text = _norm(pair["text"])
                row["wer"] = _lev(hyp.split(), ref_text.split()) / max(len(ref_text.split()), 1)
                row["cer"] = _lev(list(hyp), list(ref_text)) / max(len(ref_text), 1)
                if pair["ref"] not in ref_cache:
                    ref_wav = load_waveform(pair["ref_path"]).squeeze(0).to(device)
                    ref_wav = ref_wav / ref_wav.abs().max().clamp_min(1e-8) * 0.95
                    xvec, fbank, xnorm = scorers["xvec"]
                    ref_cache[pair["ref"]] = scorers["embed"](xvec, fbank, xnorm, ref_wav)
                xvec, fbank, xnorm = scorers["xvec"]
                hyp_e = scorers["embed"](xvec, fbank, xnorm, peak.to(device))
                row["sim"] = float((hyp_e * ref_cache[pair["ref"]]).sum())
            bucket[name].append(row)
        if (i + 1) % 50 == 0:
            print(f"mkl {i + 1}/{len(pairs)}", flush=True)
    summary = {"pairs": len(pairs), "listening_samples": min(8, len(pairs))}
    if "error" in scorers:
        summary["score_error"] = scorers["error"]
    for name, rows in bucket.items():
        if rows and "wer" in rows[0]:
            summary[name] = {
                "wer": float(np.mean([r["wer"] for r in rows])),
                "cer": float(np.mean([r["cer"] for r in rows])),
                "sim": float(np.mean([r["sim"] for r in rows])),
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned", required=True, help="generator-only or full training checkpoint")
    parser.add_argument("--recon-n", type=int, default=32)
    parser.add_argument("--mkl-limit", type=int, default=None)
    parser.add_argument("--skip-mkl", action="store_true")
    parser.add_argument("--out", type=Path, default=EXP_DIR / "evaluation")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h = hifigan_config()
    melspec = LogMelSpectrogram(h.n_fft, h.num_mels, h.sampling_rate, h.hop_size, h.win_size, h.fmin, h.fmax).to(device)
    baseline = load_generator(ROOT / "analysis/ckpts/g_02500000.pt", device, remove_weight_norm=True)
    finetuned = load_generator(Path(args.finetuned), device, remove_weight_norm=True)
    wavlm = load_wavlm(device)
    out = args.out
    summary = {
        "baseline_checkpoint": "analysis/ckpts/g_02500000.pt",
        "finetuned_checkpoint": args.finetuned,
        "raw_wavlm_reconstruction": reconstruction(baseline, finetuned, wavlm, melspec, device, args.recon_n, out / "reconstruction"),
    }
    del wavlm
    torch.cuda.empty_cache()
    if not args.skip_mkl:
        summary["mkl_conversion"] = mkl_conversion(baseline, finetuned, device, args.mkl_limit, out / "mkl")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k != "raw_wavlm_reconstruction"} | {
        "baseline_mel": summary["raw_wavlm_reconstruction"]["baseline_mel"],
        "finetuned_mel": summary["raw_wavlm_reconstruction"]["finetuned_mel"],
    }, indent=2))


if __name__ == "__main__":
    main()
