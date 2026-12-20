"""100 non-parallel pairs: source text and reference utterance are different poems.

Within each reference speaker, the reference wav is taken from the next row,
so the target voice stays the same and the texts do not match.
Content metrics use the source transcript.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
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
from methods.adaptive_groups import groups as adaptive_groups
from methods.fixed_groups import groups as fixed_groups
from methods.greedy_pairs import groups as greedy_groups
from methods.hybrid_w16 import groups as hybrid_groups
from methods.sinkhorn_frames import map_frames
from methods.variance import groups as variance_groups
from mkl import apply, cov_corr
from speechmos.utmos22.strong.model import UTMOS22Strong
from wavlm.WavLM import WavLM, WavLMConfig

WAVLM_CKPT = Path(
    "/home/jovyan/.cache/s3prl/download/"
    "f2d5200177fd6a33b278b7b76b454f25cd8ee866d55c122e69fccf6c7467d37d.wavlm_large.pt"
)
HIFIGAN_CKPT = ROOT / "analysis/ckpts/prematch_g_02500000.pt"
UTMOS_CKPT = Path("/home/jovyan/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt")
WHISPER = (
    "/home/jovyan/.cache/huggingface/hub/models--Systran--faster-whisper-medium/"
    "snapshots/08e178d48790749d25932bbc082711ddcfdfbc4f"
)
TSV = ROOT / "data/poetry_vs_analytics_100.tsv"
FEAT = ROOT / "analysis/results/features"
OUT = ROOT / "analysis/results/eval100_cross"
SR = 16000
LAYER = 6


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


def crossed_pairs(rows):
    by = defaultdict(list)
    for i, row in enumerate(rows):
        by[row["clonned_voice_hash"]].append(i)
    pairs = []
    for idxs in by.values():
        for k, i in enumerate(idxs):
            j = idxs[(k + 1) % len(idxs)]
            pairs.append({
                "tag": f"r{i:03d}",
                "src_index": i,
                "ref_index": j,
                "ref_tag": f"r{j:03d}",
                "speaker": rows[i]["clonned_voice_hash"],
                "text": norm(rows[i]["orig_text"]),
                "src_wav": rows[i]["wav1"],
                "ref_wav": rows[j]["clonned_wav"],
            })
    return pairs


def load_wav(path: str) -> torch.Tensor:
    wav, sr = torchaudio.load(path, normalize=True)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav


def ensure_features(pairs, device):
    FEAT.mkdir(parents=True, exist_ok=True)
    needed = []
    for pair in pairs:
        src_p = FEAT / f"{pair['tag']}_src.npy"
        ref_p = FEAT / f"{pair['ref_tag']}_ref.npy"
        if not src_p.exists():
            needed.append(("src", pair["tag"], pair["src_wav"], src_p))
        if not ref_p.exists():
            needed.append(("ref", pair["ref_tag"], pair["ref_wav"], ref_p))
    if not needed:
        return
    ckpt = torch.load(WAVLM_CKPT, map_location="cpu", weights_only=False)
    model = WavLM(WavLMConfig(ckpt["cfg"]))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    @torch.inference_mode()
    def feats(path):
        wav = load_wav(path).to(device)
        rep, _ = model.extract_features(wav, output_layer=LAYER, ret_layer_results=False)
        return rep.squeeze(0).float().cpu().numpy()

    for n, (kind, tag, path, dest) in enumerate(needed, 1):
        print(f"extract {n}/{len(needed)} {kind} {tag}", flush=True)
        np.save(dest, feats(path))
    del model
    torch.cuda.empty_cache()


def load_hifi(device):
    with open(ROOT / "mkl-vc/hifigan/config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    gen.load_state_dict(torch.load(HIFIGAN_CKPT, map_location=device, weights_only=False)["generator"])
    gen.eval()
    gen.remove_weight_norm()
    return gen


def maps_for(src, ref, rng):
    cov_s, corr_s, std_s = cov_corr(src)
    _, corr_t, std_t = cov_corr(ref)
    out = {
        "variance": apply(src, ref, variance_groups(std_s)),
        "corr_source": apply(src, ref, greedy_groups(corr_s)),
        "corr_target": apply(src, ref, greedy_groups(corr_t)),
        "fixed_k8": apply(src, ref, fixed_groups(corr_s, std_s, 8)),
        "adaptive_k8": apply(src, ref, adaptive_groups(corr_s, std_s, kmax=8, tau=0.2)),
        "adaptive_k8_target": apply(src, ref, adaptive_groups(corr_t, std_t, kmax=8, tau=0.2)),
        "hybrid_w16": apply(src, ref, hybrid_groups(corr_s, std_s, window_size=16)),
        "sinkhorn_bary_e50": map_frames(src, ref, 50, rng)["bary"],
    }
    del cov_s
    return out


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


def summarize(rows, schemes):
    summary = []
    base = {(r["tag"], "variance"): r for r in rows if r["scheme"] == "variance"}
    for scheme in schemes:
        sub = [r for r in rows if r["scheme"] == scheme]
        item = {"scheme": scheme, "n": len(sub)}
        for k in ("utmos", "wer", "cer"):
            v = np.array([r[k] for r in sub], float)
            item[k] = {"mean": float(np.mean(v)), "median": float(np.median(v))}
        if scheme != "variance":
            for k in ("utmos", "wer", "cer"):
                d = np.array([r[k] - base[(r["tag"], "variance")][k] for r in sub], float)
                item[f"delta_{k}"] = {
                    "mean": float(np.mean(d)),
                    "median": float(np.median(d)),
                    "wins": int(np.sum(d < 0)) if k != "utmos" else int(np.sum(d > 0)),
                    "losses": int(np.sum(d > 0)) if k != "utmos" else int(np.sum(d < 0)),
                    "ties": int(np.sum(np.isclose(d, 0))),
                }
        summary.append(item)
    return summary


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(TSV.open(), delimiter="\t"))
    pairs = crossed_pairs(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs.json").write_text(json.dumps(
        [{k: p[k] for k in ("tag", "ref_tag", "speaker", "src_index", "ref_index")} for p in pairs],
        indent=2,
    ))
    ensure_features(pairs, device)
    gen = load_hifi(device)
    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(UTMOS_CKPT, map_location="cpu", weights_only=False))
    utmos = utmos.to(device).eval()
    asr = WhisperModel(WHISPER, device=device, compute_type="float16")
    rng = np.random.default_rng(0)
    schemes = (
        "variance", "corr_source", "corr_target", "fixed_k8",
        "adaptive_k8", "adaptive_k8_target", "hybrid_w16", "sinkhorn_bary_e50",
    )
    scored = []
    for n, pair in enumerate(pairs, 1):
        src = np.load(FEAT / f"{pair['tag']}_src.npy")
        ref = np.load(FEAT / f"{pair['ref_tag']}_ref.npy")
        converted = maps_for(src, ref, rng)
        src_wav = load_wav(pair["src_wav"]).squeeze(0)
        src_wav = src_wav / src_wav.abs().max().clamp_min(1e-8) * 0.95
        src_score = score_audio(src_wav, pair["text"], utmos, asr, device)
        print(f"{n}/100 source {pair['tag']} wer={src_score['wer']:.3f} utmos={src_score['utmos']:.3f}", flush=True)
        for scheme in schemes:
            wav = vocode(gen, converted[scheme], device)
            rec = score_audio(wav, pair["text"], utmos, asr, device)
            scored.append({
                "tag": pair["tag"], "ref_tag": pair["ref_tag"], "scheme": scheme,
                "source_wer": src_score["wer"], "source_cer": src_score["cer"],
                "source_utmos": src_score["utmos"], **rec,
            })
            print(f"  {scheme} wer={rec['wer']:.3f} utmos={rec['utmos']:.3f}", flush=True)
        if n % 5 == 0:
            (OUT / "rows.json").write_text(json.dumps(scored))
            (OUT / "summary.json").write_text(json.dumps(summarize(scored, schemes), indent=2))
    (OUT / "rows.json").write_text(json.dumps(scored))
    summary = summarize(scored, schemes)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
