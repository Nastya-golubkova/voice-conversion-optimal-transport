"""Naturalness (UTMOS) and content (faster-whisper CER/WER) for saved conversions."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
sys.path.insert(0, "/home/jovyan/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0")
from speechmos.utmos22.strong.model import UTMOS22Strong  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

PAIR = ROOT / "analysis" / "results" / "pairing"
UTMOS_CKPT = Path("/home/jovyan/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt")
WHISPER = (
    "/home/jovyan/.cache/huggingface/hub/models--Systran--faster-whisper-medium/"
    "snapshots/08e178d48790749d25932bbc082711ddcfdfbc4f"
)
VC = json.loads((PAIR / "vc.json").read_text())
SR = 16000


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
    if not ref:
        return None
    return levenshtein(list(hyp), list(ref)) / len(ref)


def wer(hyp, ref):
    rh, rr = hyp.split(), ref.split()
    if not rr:
        return None
    return levenshtein(rh, rr) / len(rr)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    utmos = UTMOS22Strong()
    state = torch.load(UTMOS_CKPT, map_location="cpu", weights_only=False)
    utmos.load_state_dict(state)
    utmos = utmos.to(device).eval()
    asr = WhisperModel(WHISPER, device=device, compute_type="float16")

    texts = {}
    import csv
    for i, row in enumerate(csv.DictReader((ROOT / "data" / "poetry_vs_analytics_100.tsv").open(), delimiter="\t")):
        texts[f"r{i:03d}"] = norm(row["orig_text"])

    # source intelligibility ceiling: one source wav per tag
    tags = sorted({r["tag"] for r in VC["rows"]})
    src_paths = {}
    for i, row in enumerate(csv.DictReader((ROOT / "data" / "poetry_vs_analytics_100.tsv").open(), delimiter="\t")):
        tag = f"r{i:03d}"
        if tag in tags:
            src_paths[tag] = row["wav1"]

    def score_wav(path, text):
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        peak = wav.abs().max().clamp_min(1e-8)
        wav = wav / peak * 0.95
        with torch.inference_mode():
            mos = float(utmos(wav.to(device), SR)[0])
        audio_np = wav.squeeze(0).numpy().astype("float32")
        segments, _ = asr.transcribe(audio_np, language="ru", vad_filter=False)
        hyp = norm(" ".join(s.text for s in segments))
        return {"utmos": mos, "cer": cer(hyp, text), "wer": wer(hyp, text), "hyp": hyp}

    rows = []
    ceilings = {}
    for tag in tags:
        print("source", tag, flush=True)
        ceilings[tag] = score_wav(src_paths[tag], texts[tag])
    for rec in VC["rows"]:
        path = PAIR / "wavs" / f"{rec['tag']}_{rec['scheme']}.wav"
        print("score", rec["tag"], rec["scheme"], flush=True)
        scored = score_wav(path, texts[rec["tag"]])
        rows.append({**rec, **scored, "source_wer": ceilings[rec["tag"]]["wer"], "source_cer": ceilings[rec["tag"]]["cer"], "source_utmos": ceilings[tag if False else rec["tag"]]["utmos"]})

    summary = []
    for scheme in ("variance", "corr_source", "corr_target"):
        sub = [r for r in rows if r["scheme"] == scheme]
        item = {"scheme": scheme, "n": len(sub)}
        for k in ("utmos", "cer", "wer", "sim_to_ref"):
            v = np.array([r[k] for r in sub], float)
            item[k] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v, ddof=1))}
        # paired deltas vs variance
        if scheme != "variance":
            base = {r["tag"]: r for r in rows if r["scheme"] == "variance"}
            for k in ("utmos", "cer", "wer", "sim_to_ref"):
                d = np.array([r[k] - base[r["tag"]][k] for r in sub], float)
                item[f"delta_{k}_vs_variance"] = {
                    "mean": float(np.nanmean(d)),
                    "std": float(np.nanstd(d, ddof=1)),
                    "n_better": int(np.nansum(d < 0)) if k in ("cer", "wer") else int(np.nansum(d > 0)),
                }
        summary.append(item)
    src_wer = np.array([ceilings[t]["wer"] for t in tags])
    src_utmos = np.array([ceilings[t]["utmos"] for t in tags])
    out = {
        "summary": summary,
        "source_ceiling": {"wer_mean": float(src_wer.mean()), "utmos_mean": float(src_utmos.mean())},
        "rows": rows,
    }
    (PAIR / "vc_quality.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({"summary": summary, "source_ceiling": out["source_ceiling"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
