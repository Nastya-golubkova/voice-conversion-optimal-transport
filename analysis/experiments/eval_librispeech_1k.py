"""1000 LibriSpeech test-clean pairs, paper-style MKL K=2.

test-clean has the paper's 40 speakers. Utterances are kept only if they
last 5–10 s. Up to five such utterances are taken per speaker. Each source
is converted to the next five other speakers, which gives 1000 pairs when
every speaker has five utterances. The reference is another utterance of the
target speaker, so the texts differ.

Metrics follow the paper's names: Whisper-base English WER/CER on the source
transcript, and cosine of a 512-d x-vector against the target recording.
The x-vector is speechbrain/spkrec-xvect-voxceleb, not the authors' file.
The vocoder is the prematch HiFiGAN used by the paper demo.
"""

from __future__ import annotations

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
sys.path.insert(0, str(ROOT / "analysis/experiments"))

from faster_whisper import WhisperModel
from hifigan.models import Generator as HiFiGAN
from hifigan.utils import AttrDict
from methods.variance import groups as variance_groups
from mkl import apply, cov_corr
from speaker_similarity_xvector import embed, load_xvector
from wavlm.WavLM import WavLM, WavLMConfig

CLEAN = ROOT / "data/librispeech/LibriSpeech/test-clean"
OUT = ROOT / "analysis/results/librispeech_1k"
FEAT = OUT / "features"
WAVLM_CKPT = Path(
    "/home/jovyan/.cache/s3prl/download/"
    "f2d5200177fd6a33b278b7b76b454f25cd8ee866d55c122e69fccf6c7467d37d.wavlm_large.pt"
)
HIFI = ROOT / "analysis/ckpts/prematch_g_02500000.pt"
WHISPER = (
    "/home/jovyan/.cache/huggingface/hub/models--Systran--faster-whisper-base/"
    "snapshots"
)
SR = 16000
LAYER = 6
N_UTT = 5
N_TARGETS = 5


def norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^0-9a-z\s]", " ", text)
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


def wer(hyp, ref):
    rh, rr = hyp.split(), ref.split()
    return None if not rr else levenshtein(rh, rr) / len(rr)


def cer(hyp, ref):
    return None if not ref else levenshtein(list(hyp), list(ref)) / len(ref)


def index_utterances():
    by = {}
    for trans in sorted(CLEAN.glob("*/*/*.trans.txt")):
        speaker = trans.parts[-3]
        texts = {}
        for line in trans.read_text().splitlines():
            utt, _, text = line.partition(" ")
            texts[utt] = norm(text)
        for flac in sorted(trans.parent.glob("*.flac")):
            utt = flac.stem
            info = torchaudio.info(str(flac))
            dur = info.num_frames / info.sample_rate
            if not (5.0 <= dur <= 10.0) or utt not in texts:
                continue
            by.setdefault(speaker, []).append({
                "utt": utt,
                "speaker": speaker,
                "path": str(flac),
                "text": texts[utt],
                "duration": dur,
            })
    chosen = {}
    for speaker, items in sorted(by.items()):
        items = sorted(items, key=lambda x: x["utt"])[:N_UTT]
        if items:
            chosen[speaker] = items
    return chosen


def build_pairs(chosen):
    speakers = list(chosen)
    pairs = []
    for i, speaker in enumerate(speakers):
        targets = [speakers[(i + 1 + k) % len(speakers)] for k in range(N_TARGETS)]
        for src in chosen[speaker]:
            for tgt in targets:
                ref = chosen[tgt][0]
                pairs.append({
                    "src": src["utt"],
                    "ref": ref["utt"],
                    "src_speaker": speaker,
                    "tgt_speaker": tgt,
                    "text": src["text"],
                    "src_path": src["path"],
                    "ref_path": ref["path"],
                })
    return pairs[:1000]


def load_wav(path, device=None):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    wav = wav.squeeze(0)
    if device is not None:
        wav = wav.to(device)
    return wav


def extract_features(paths, device):
    FEAT.mkdir(parents=True, exist_ok=True)
    missing = [(u, p) for u, p in paths.items() if not (FEAT / f"{u}.npy").exists()]
    if not missing:
        return
    ckpt = torch.load(WAVLM_CKPT, map_location="cpu", weights_only=False)
    model = WavLM(WavLMConfig(ckpt["cfg"]))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    for n, (utt, path) in enumerate(missing, 1):
        with torch.inference_mode():
            wav = load_wav(path, device)
            rep, _ = model.extract_features(wav[None], output_layer=LAYER, ret_layer_results=False)
        np.save(FEAT / f"{utt}.npy", rep.squeeze(0).float().cpu().numpy())
        if n % 20 == 0 or n == len(missing):
            print(f"features {n}/{len(missing)}", flush=True)
    del model
    torch.cuda.empty_cache()


def load_hifi(device):
    with open(ROOT / "mkl-vc/hifigan/config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    state = torch.load(HIFI, map_location=device, weights_only=False)["generator"]
    gen.load_state_dict(state)
    gen.eval()
    gen.remove_weight_norm()
    return gen


def whisper_dir():
    snaps = sorted(Path(WHISPER).glob("*"))
    if not snaps:
        raise SystemExit(f"faster-whisper-base is not in {WHISPER}")
    return str(snaps[-1])


def transcribe(asr, wav):
    audio = wav.numpy().astype("float32")
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.95
    segments, _ = asr.transcribe(audio, language="en", vad_filter=False)
    return norm(" ".join(s.text for s in segments))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chosen = index_utterances()
    pairs = build_pairs(chosen)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs.json").write_text(json.dumps(pairs))
    print(f"speakers {len(chosen)} pairs {len(pairs)}", flush=True)
    paths = {}
    for pair in pairs:
        paths[pair["src"]] = pair["src_path"]
        paths[pair["ref"]] = pair["ref_path"]
    extract_features(paths, device)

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

    src_scores = {}
    rows = []
    done = {}
    rows_path = OUT / "rows.json"
    if rows_path.exists():
        rows = json.loads(rows_path.read_text())
        done = {r["src"] + "->" + r["ref_speaker"] for r in rows}
        print(f"resume {len(rows)}", flush=True)

    for n, pair in enumerate(pairs, 1):
        key = pair["src"] + "->" + pair["tgt_speaker"]
        if key in done:
            continue
        src = np.load(FEAT / f"{pair['src']}.npy")
        ref = np.load(FEAT / f"{pair['ref']}.npy")
        _, _, std = cov_corr(src.astype(np.float64))
        mapped = apply(src.astype(np.float32), ref, variance_groups(std))
        with torch.inference_mode():
            wav = gen(torch.from_numpy(np.ascontiguousarray(mapped))[None].to(device)).squeeze().float().cpu()
        wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
        hyp = transcribe(asr, wav)
        e = embed(xvec, fbank, xnorm, wav.to(device))
        e_ref = cached_emb(pair["ref"], pair["ref_path"])
        if pair["src"] not in src_scores:
            src_wav = load_wav(pair["src_path"]).float().cpu()
            src_hyp = transcribe(asr, src_wav)
            src_scores[pair["src"]] = {"wer": wer(src_hyp, pair["text"]), "cer": cer(src_hyp, pair["text"])}
        rec = {
            "src": pair["src"],
            "ref": pair["ref"],
            "src_speaker": pair["src_speaker"],
            "ref_speaker": pair["tgt_speaker"],
            "wer": wer(hyp, pair["text"]),
            "cer": cer(hyp, pair["text"]),
            "sim": float((e * e_ref).sum()),
        }
        rows.append(rec)
        print(f"{len(rows)}/{len(pairs)} {pair['src']} wer {rec['wer']:.3f} sim {rec['sim']:.3f}", flush=True)
        if len(rows) % 25 == 0:
            rows_path.write_text(json.dumps(rows))
            (OUT / "source_scores.json").write_text(json.dumps(src_scores))

    rows_path.write_text(json.dumps(rows))
    (OUT / "source_scores.json").write_text(json.dumps(src_scores))
    def mean(key, items):
        return float(np.mean([r[key] for r in items]))
    summary = {
        "n_pairs": len(rows),
        "n_speakers": len(chosen),
        "utt_per_speaker": N_UTT,
        "targets_per_source": N_TARGETS,
        "duration_s": [5, 10],
        "vocoder": "prematch_g_02500000.pt",
        "asr": "faster-whisper-base",
        "sim": "speechbrain/spkrec-xvect-voxceleb cosine",
        "wer": mean("wer", rows),
        "cer": mean("cer", rows),
        "sim_target": mean("sim", rows),
        "source_wer": mean("wer", list(src_scores.values())),
        "source_cer": mean("cer", list(src_scores.values())),
        "paper_mkl_k2": {"wer": 0.08131, "cer": 0.03846, "sim": 0.94579, "n_pairs": 7800},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
