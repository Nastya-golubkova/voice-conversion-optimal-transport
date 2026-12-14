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
from methods.variance import groups as variance_groups
from mkl import apply, cov_corr
from speechmos.utmos22.strong.model import UTMOS22Strong

FEAT = ROOT / "analysis/results/features"
CKPT = ROOT / "analysis/ckpts"
UTMOS_CKPT = Path("/home/jovyan/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt")
TAGS = ["r002", "r003", "r008"]
SR = 16000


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
        wav = gen(torch.from_numpy(feats.astype(np.float32))[None].to(device)).squeeze().float().cpu()
    wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
    return wav


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(UTMOS_CKPT, map_location="cpu", weights_only=False))
    utmos = utmos.to(device).eval()
    vocoders = {
        "prematch": load_hifi(CKPT / "prematch_g_02500000.pt", device),
        "regular": load_hifi(CKPT / "g_02500000.pt", device),
    }

    def mos(wav):
        with torch.inference_mode():
            return float(utmos(wav[None].to(device), SR)[0])

    rows = []
    for tag in TAGS:
        src = np.load(FEAT / f"{tag}_src.npy")
        ref = np.load(FEAT / f"{tag}_ref.npy")
        _, _, std = cov_corr(src)
        mapped = apply(src, ref, variance_groups(std))
        shift = np.linalg.norm(mapped - src) / np.linalg.norm(src)
        src_std = src.std(0) + 1e-8
        map_std = mapped.std(0)
        ref_std = ref.std(0)
        rows.append({
            "tag": tag,
            "feat_rel_l2": float(shift),
            "median_std_ratio_map_over_src": float(np.median(map_std / src_std)),
            "median_std_ratio_map_over_ref": float(np.median(map_std / (ref_std + 1e-8))),
            "frac_dims_std_x2": float(np.mean(map_std > 2 * src_std)),
        })
        for name, feats in (("copy_src", src), ("copy_ref", ref), ("mkl", mapped)):
            for voc_name, gen in vocoders.items():
                score = mos(vocode(gen, feats, device))
                rows[-1][f"utmos_{name}_{voc_name}"] = score
                print(tag, name, voc_name, f"{score:.3f}", flush=True)
        print(tag, "shift", f"{shift:.3f}", flush=True)

    out = ROOT / "analysis/results/quality_diagnosis.json"
    out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
