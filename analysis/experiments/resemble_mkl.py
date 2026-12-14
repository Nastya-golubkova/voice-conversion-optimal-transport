import csv
import sys
import types
from pathlib import Path

ds = types.ModuleType("deepspeed")


class DeepSpeedConfig:
    def __init__(self, *a, **k):
        pass


ds.DeepSpeedConfig = DeepSpeedConfig
ds.init_distributed = lambda *a, **k: None
acc = types.ModuleType("deepspeed.accelerator")


class Acc:
    def communication_backend_name(self):
        return "nccl"


acc.get_accelerator = lambda: Acc()
engm = types.ModuleType("deepspeed.runtime.engine")


class DeepSpeedEngine:
    def __init__(self, *a, **k):
        pass


engm.DeepSpeedEngine = DeepSpeedEngine
ut = types.ModuleType("deepspeed.runtime.utils")
ut.clip_grad_norm_ = lambda *a, **k: None
rt = types.ModuleType("deepspeed.runtime")
mpl = types.ModuleType("matplotlib")
plt = types.ModuleType("matplotlib.pyplot")
mpl.pyplot = plt
sys.modules.update({
    "deepspeed": ds,
    "deepspeed.accelerator": acc,
    "deepspeed.runtime": rt,
    "deepspeed.runtime.engine": engm,
    "deepspeed.runtime.utils": ut,
    "librosa": types.SimpleNamespace(resample=lambda wav, **k: wav),
    "matplotlib": mpl,
    "matplotlib.pyplot": plt,
})

import torch
import torchaudio
from resemble_enhance.enhancer.inference import denoise, enhance

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
SRC = ROOT / "analysis/results/adaptive/wavs"
OUT = ROOT / "analysis/results/resemble"
TAGS = ["r002", "r003", "r008"]
SR = 16000


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(
        "/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion/mkl-vc/.venv/lib/python3.12/site-packages/resemble_enhance/model_repo/enhancer_stage2"
    )
    rows = list(csv.DictReader((ROOT / "data/poetry_vs_analytics_100.tsv").open(), delimiter="\t"))
    for tag in TAGS:
        wav, sr = torchaudio.load(SRC / f"{tag}_variance.wav")
        wav = wav.mean(0)
        print("denoise", tag, flush=True)
        clean, sr = denoise(wav, sr, device, run_dir=run_dir)
        print("enhance", tag, flush=True)
        out, sr = enhance(clean, sr, device, nfe=128, solver="rk4", lambd=0.9, tau=0.0, run_dir=run_dir)
        if sr != SR:
            out = torchaudio.functional.resample(out, sr, SR)
        out = out / out.abs().max().clamp_min(1e-8) * 0.95
        torchaudio.save(str(OUT / f"{tag}_mkl_resemble.wav"), out[None].cpu(), SR)
        print("saved", tag, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
