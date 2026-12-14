import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
sys.path.insert(0, str(ROOT / "mkl-vc"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, "/home/jovyan/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0")

from hifigan.models import Generator as HiFiGAN
from hifigan.utils import AttrDict
from methods.variance import groups as variance_groups
from mkl import apply, cov_corr
from speechmos.utmos22.strong.model import UTMOS22Strong

FEAT = ROOT / "analysis/results/features"
OUT = ROOT / "analysis/results/softer"
TAGS = ["r002", "r003", "r008"]
SR = 16000


def load_hifi(device):
    with open(ROOT / "mkl-vc/hifigan/config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    path = ROOT / "analysis/ckpts/g_02500000.pt"
    gen.load_state_dict(torch.load(path, map_location=device, weights_only=False)["generator"])
    gen.eval()
    gen.remove_weight_norm()
    return gen


def diagonal(src, ref):
    mu_s, mu_t = src.mean(0), ref.mean(0)
    sd_s = np.maximum(src.std(0, ddof=1), 1e-8)
    sd_t = ref.std(0, ddof=1)
    return ((src - mu_s) * (sd_t / sd_s) + mu_t).astype(np.float32)


def quantiles(src, ref, n=64):
    qs = (np.arange(n) + 0.5) / n
    out = np.empty_like(src, dtype=np.float64)
    for d in range(src.shape[1]):
        src_q = np.quantile(src[:, d], qs)
        ref_q = np.quantile(ref[:, d], qs)
        out[:, d] = np.interp(src[:, d], src_q, ref_q)
    return out.astype(np.float32)


def match_frame_energy(mapped, src):
    num = np.linalg.norm(src, axis=1, keepdims=True)
    den = np.maximum(np.linalg.norm(mapped, axis=1, keepdims=True), 1e-8)
    return (mapped * (num / den)).astype(np.float32)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = load_hifi(device)
    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(
        "/home/jovyan/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt",
        map_location="cpu", weights_only=False,
    ))
    utmos = utmos.to(device).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag in TAGS:
        src = np.load(FEAT / f"{tag}_src.npy")
        ref = np.load(FEAT / f"{tag}_ref.npy")
        _, _, std = cov_corr(src)
        block = apply(src, ref, variance_groups(std))
        variants = {
            "copy": src,
            "mkl_k2": block,
            "mkl_k2_frame_energy": match_frame_energy(block, src),
            "blend_0.5": (0.5 * src + 0.5 * block).astype(np.float32),
            "diagonal": diagonal(src, ref),
            "quantile": quantiles(src, ref),
        }
        rec = {"tag": tag}
        for name, feats in variants.items():
            with torch.inference_mode():
                wav = gen(torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)).squeeze().float().cpu()
            wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
            torchaudio_path = OUT / f"{tag}_{name}.wav"
            import torchaudio
            torchaudio.save(str(torchaudio_path), wav[None], SR)
            with torch.inference_mode():
                score = float(utmos(wav[None].to(device), SR)[0])
            rel = float(np.linalg.norm(feats - src) / np.linalg.norm(src))
            rec[name] = {"utmos": score, "rel_l2": rel}
            print(tag, name, f"utmos={score:.3f}", f"l2={rel:.3f}", flush=True)
        rows.append(rec)
    (OUT / "scores.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
