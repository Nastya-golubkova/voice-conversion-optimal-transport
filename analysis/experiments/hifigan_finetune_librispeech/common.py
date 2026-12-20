"""Shared paths and the inference feature/vocoder path."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torchaudio

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
sys.path.insert(0, str(ROOT / "mkl-vc"))
sys.path.insert(0, str(ROOT / "analysis"))

from hifigan.models import (  # noqa: E402
    Generator,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
)
from hifigan.utils import AttrDict  # noqa: E402
from wavlm.WavLM import WavLM, WavLMConfig  # noqa: E402

CFG = json.loads((EXP_DIR / "config.json").read_text())
HIFI_JSON = ROOT / CFG["config_v1_wavlm"]
GEN_CKPT = ROOT / CFG["generator_checkpoint"]
WAVLM_CKPT = Path(CFG["wavlm_checkpoint"])
LIBRISPEECH = ROOT / "data/librispeech/LibriSpeech"
CACHE = EXP_DIR / "cache"
SR = int(CFG["sample_rate"])
HOP = int(CFG["hop_size"])
LAYER = int(CFG["wavlm_layer"])


def hifigan_config() -> AttrDict:
    return AttrDict(json.loads(HIFI_JSON.read_text()))


def load_waveform(path: str | Path) -> torch.Tensor:
    """Same waveform load as matcher.get_features with VAD disabled."""
    wav, sr = torchaudio.load(str(path), normalize=True)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.contiguous()


def load_wavlm(device: torch.device) -> WavLM:
    ckpt = torch.load(WAVLM_CKPT, map_location="cpu", weights_only=False)
    model = WavLM(WavLMConfig(ckpt["cfg"]))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def extract_wavlm(model: WavLM, wav: torch.Tensor) -> torch.Tensor:
    """Layer-6 features, shape (frames, 1024). Matches matcher fast path."""
    if wav.dim() == 1:
        wav = wav[None]
    features, _ = model.extract_features(
        wav.to(next(model.parameters()).device),
        output_layer=LAYER,
        ret_layer_results=False,
    )
    return features.squeeze(0).float().cpu()


def load_generator(path: Path, device: torch.device, remove_weight_norm: bool = False) -> Generator:
    h = hifigan_config()
    gen = Generator(h).to(device)
    state = torch.load(path, map_location="cpu", weights_only=False)
    weights = state["generator"] if isinstance(state, dict) and "generator" in state else state
    missing, unexpected = gen.load_state_dict(weights, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"generator load mismatch missing={missing} unexpected={unexpected}")
    gen.eval()
    if remove_weight_norm:
        gen.remove_weight_norm()
    return gen


def new_discriminators(device: torch.device):
    return MultiPeriodDiscriminator().to(device), MultiScaleDiscriminator().to(device)


def conv_feature_length(n_samples: int) -> int:
    length = n_samples
    for kernel, stride in [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]:
        length = (length - kernel) // stride + 1
    return length
