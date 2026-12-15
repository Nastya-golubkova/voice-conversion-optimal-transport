import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
sys.path.insert(0, str(ROOT / "mkl-vc"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, "/home/jovyan/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0")

from hifigan.models import Generator as HiFiGAN
from hifigan.utils import AttrDict
from methods.sinkhorn_frames import map_frames
from methods.variance import groups as variance_groups
from mkl import apply, cov_corr
from speechmos.utmos22.strong.model import UTMOS22Strong

FEAT = ROOT / "analysis/results/features"
OUT = ROOT / "analysis/results/sinkhorn"
CKPT = ROOT / "analysis/ckpts/prematch_g_02500000.pt"
UTMOS_CKPT = Path("/home/jovyan/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt")
TAGS = ["r002", "r003", "r008"]
EPS_DIVS = (50, 10, 2)
SR = 16000


def load_hifi(device):
    with open(ROOT / "mkl-vc/hifigan/config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    gen.load_state_dict(torch.load(CKPT, map_location=device, weights_only=False)["generator"])
    gen.eval()
    gen.remove_weight_norm()
    return gen


def vocode(gen, utmos, feats, path, device):
    with torch.inference_mode():
        wav = gen(torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)).squeeze().float().cpu()
    wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
    torchaudio.save(str(path), wav[None], SR)
    with torch.inference_mode():
        score = float(utmos(wav[None].to(device), SR)[0])
    return score


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = load_hifi(device)
    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(UTMOS_CKPT, map_location="cpu", weights_only=False))
    utmos = utmos.to(device).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for tag in TAGS:
        src = np.load(FEAT / f"{tag}_src.npy")
        ref = np.load(FEAT / f"{tag}_ref.npy")
        _, _, std = cov_corr(src)
        control = apply(src, ref, variance_groups(std))
        rec = {"tag": tag, "n_src": int(src.shape[0]), "n_ref": int(ref.shape[0])}
        score = vocode(gen, utmos, control, OUT / f"{tag}_mkl_k2.wav", device)
        rel = float(np.linalg.norm(control - src) / np.linalg.norm(src))
        rec["mkl_k2"] = {"utmos": score, "rel_l2": rel}
        print(tag, "mkl_k2", f"utmos={score:.3f}", f"l2={rel:.3f}", flush=True)
        for div in EPS_DIVS:
            mapped = map_frames(src, ref, div, rng)
            for kind in ("bary", "sample"):
                feats = mapped[kind]
                name = f"{kind}_e{div}"
                score = vocode(gen, utmos, feats, OUT / f"{tag}_{name}.wav", device)
                rel = float(np.linalg.norm(feats - src) / np.linalg.norm(src))
                rec[name] = {
                    "utmos": score,
                    "rel_l2": rel,
                    "eps": mapped["eps"],
                    "median_cost": mapped["median_cost"],
                }
                print(tag, name, f"utmos={score:.3f}", f"l2={rel:.3f}", f"eps={mapped['eps']:.4g}", flush=True)
        rows.append(rec)
    (OUT / "scores.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
