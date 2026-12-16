"""Standalone Colab helpers for a short-reference MKL HiFiGAN experiment.

The notebook embeds this file, so uploading the notebook alone is sufficient.
Only public kNN-VC architecture code/checkpoints and LibriSpeech are downloaded.
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tarfile
import time
from collections import OrderedDict

import numpy as np
import requests
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


VERSION = 1
UPSTREAM_REVISION = "c616845c4e309e24d5927f15adbdf277a3d65358"
RELEASE = "https://github.com/bshall/knn-vc/releases/download/v0.1/"
SR, HOP, DIM = 16000, 320, 1024
BASE_CONFIG = {
    "resblock": "1", "upsample_rates": [10, 8, 2, 2],
    "upsample_kernel_sizes": [20, 16, 4, 4], "upsample_initial_channel": 512,
    "resblock_kernel_sizes": [3, 7, 11],
    "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    "hubert_dim": 1024, "hifi_dim": 512, "sampling_rate": SR,
    "hop_size": HOP, "n_fft": 1024, "win_size": 1024, "num_mels": 80,
    "fmin": 0, "fmax": 8000,
}


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def atomic_torch(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def copy_atomic(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def download(url, path, min_bytes=1, resume=True):
    """Resume large files, but restart stale ranges and handle decoded HTTP bodies."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size >= min_bytes:
        return path
    partial = path.with_name(path.name + ".part")
    for attempt in range(4):
        try:
            offset = partial.stat().st_size if resume and partial.exists() else 0
            # requests.iter_content decodes compression. Ask for the identity body
            # so byte ranges/Content-Length refer to the bytes actually written.
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as r:
                if r.status_code == 416 and offset:
                    # The partial may already reach/past EOF (or the server file
                    # changed). Re-download instead of retrying the same range.
                    partial.unlink(missing_ok=True)
                    raise IOError(f"Stale byte range; restarting {path.name}")
                r.raise_for_status()
                identity_body = r.headers.get("Content-Encoding", "identity").lower() in ("", "identity")
                append = r.status_code == 206 and offset > 0
                range_total = None
                if r.status_code == 206:
                    content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                    if (not content_range or not identity_body
                            or int(content_range[1]) != offset
                            or int(content_range[2]) < offset
                            or int(content_range[2]) + 1 != int(content_range[3])):
                        partial.unlink(missing_ok=True)
                        raise IOError(f"Invalid byte range; restarting {path.name}")
                    range_total = int(content_range[3])
                if not append:
                    offset = 0
                # If a proxy still compresses a full 200 response, Content-Length
                # describes compressed bytes, not iter_content's decoded bytes.
                response_length = int(r.headers.get("Content-Length", 0)) if identity_body else 0
                total = range_total or (response_length + offset if response_length else 0)
                with open(partial, "ab" if append else "wb") as f, tqdm(
                    total=total or None, initial=offset, unit="B", unit_scale=True,
                    desc=path.name,
                ) as bar:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            bar.update(len(chunk))
                if total and partial.stat().st_size != total:
                    raise IOError(f"Incomplete download: {path.name}")
            if partial.stat().st_size < min_bytes:
                partial.unlink(missing_ok=True)
                raise IOError(f"Unexpectedly small file: {path.name}")
            os.replace(partial, path)
            return path
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def setup_assets(local_root, persistent_root):
    local, persistent = Path(local_root), Path(persistent_root)
    code = local / "upstream"
    public_files = ["hifigan/models.py", "hifigan/utils.py", "wavlm/WavLM.py",
                    "wavlm/modules.py", "LICENSE"]
    for name in public_files:
        url = f"https://raw.githubusercontent.com/bshall/knn-vc/{UPSTREAM_REVISION}/{name}"
        # Tiny public source files are simpler and safer to download in full.
        download(url, code / name, resume=False)
    for package in ("hifigan", "wavlm"):
        (code / package / "__init__.py").touch()
    sys.path.insert(0, str(code))
    assets = {}
    for name, minimum in [("WavLM-Large.pt", 1_000_000_000),
                          ("prematch_g_02500000.pt", 50_000_000)]:
        cached = download(RELEASE + name, persistent / "assets" / name, minimum)
        target = local / "assets" / name
        if not target.exists() or target.stat().st_size != cached.stat().st_size:
            copy_atomic(cached, target)
        assets[name] = str(target)
    manifest = {
        "upstream_revision": UPSTREAM_REVISION,
        "source_hashes": {name: sha256_file(code / name) for name in public_files},
        "checkpoint_hashes": {name: sha256_file(path) for name, path in assets.items()},
    }
    manifest_path = persistent / "assets" / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Asset hashes changed. Use a new persistent experiment folder.")
    atomic_json(manifest_path, manifest)
    return assets, manifest


def get_librispeech(local_root):
    """Official train-clean-100 only. Never train on test-clean/dev-clean."""
    root = Path(local_root) / "corpus"
    corpus = root / "LibriSpeech" / "train-clean-100"
    marker = root / "extraction_complete.json"
    if marker.exists() and corpus.is_dir():
        return corpus
    root.mkdir(parents=True, exist_ok=True)
    archive = download(
        "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
        root / "train-clean-100.tar.gz", 6_000_000_000,
    )
    print("Extracting train-clean-100 (~6.3 GB archive); this can take several minutes.")
    with tarfile.open(archive, "r:gz") as tar:
        # Python >=3.12 provides a filter that rejects traversal and unsafe links.
        tar.extractall(root, filter="data")
    atomic_json(marker, {"archive_bytes": archive.stat().st_size})
    archive.unlink()  # The extracted corpus is enough; free local disk space.
    return corpus


def select_records(corpus, cfg):
    """Stable selection with disjoint adaptation-train and validation speakers."""
    corpus = Path(corpus)
    transcripts = {}
    for path in sorted(corpus.rglob("*.trans.txt")):
        for line in path.read_text().splitlines():
            utterance, text = line.split(" ", 1)
            transcripts[utterance] = text.strip()
    speakers = sorted([p for p in corpus.iterdir() if p.is_dir()], key=lambda p: p.name)
    rng = random.Random(cfg["seed"])
    rng.shuffle(speakers)
    required = cfg["train_speakers"] + cfg["valid_speakers"]
    selected = []
    for speaker in tqdm(speakers, desc="Selecting speakers/5–10 s utterances"):
        candidates = sorted(speaker.rglob("*.flac"))
        rng.shuffle(candidates)
        good = []
        for path in candidates:
            info = sf.info(path)
            if (info.samplerate == SR and cfg["min_seconds"] <= info.duration <= cfg["max_seconds"]
                    and path.stem in transcripts):
                good.append({"id": path.stem, "speaker": speaker.name,
                             "path": str(path.relative_to(corpus)), "seconds": info.duration,
                             "text": transcripts[path.stem]})
            if len(good) == cfg["utterances_per_speaker"]:
                break
        if len(good) != cfg["utterances_per_speaker"]:
            continue
        if len({r["text"] for r in good}) < 2:
            continue
        split = "train" if len(selected) < cfg["train_speakers"] else "valid"
        for i, record in enumerate(good):
            refs = good[i + 1:] + good[:i]
            ref = next(r for r in refs if r["text"] != record["text"])
            record.update(split=split, ref_id=ref["id"])
        selected.append(good)
        if len(selected) == required:
            break
    if len(selected) != required:
        raise RuntimeError(f"Only {len(selected)} eligible speakers; reduce selection sizes.")
    return [record for group in selected for record in group]


def mkl_map(source, reference, block_size=2, ridge=1e-6):
    """Gaussian OT per block, shared source-std order; float64 covariance algebra."""
    src, ref = np.asarray(source, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if src.ndim != 2 or ref.ndim != 2 or src.shape[1] != ref.shape[1]:
        raise ValueError("Features must be [frames, dimensions] with matching dimensions.")
    if min(len(src), len(ref)) < 3 or src.shape[1] % block_size:
        raise ValueError("Need >=3 frames and dimensions divisible by block_size.")
    if ridge < 0 or not np.isfinite(src).all() or not np.isfinite(ref).all():
        raise ValueError("Features must be finite and ridge nonnegative.")
    order = np.argsort(-src.std(0, ddof=1), kind="stable")
    xs = src[:, order].reshape(len(src), -1, block_size)
    xr = ref[:, order].reshape(len(ref), -1, block_size)
    ms, mr = xs.mean(0), xr.mean(0)
    cs, cr = xs - ms, xr - mr
    cov_s = np.einsum("tbi,tbj->bij", cs, cs) / (len(src) - 1)
    cov_r = np.einsum("tbi,tbj->bij", cr, cr) / (len(ref) - 1)
    eye = np.eye(block_size)[None]
    # Small, explicit numerical regularization, recorded in the experiment config.
    cov_s += eye * (ridge * np.trace(cov_s, axis1=1, axis2=2) / block_size + 1e-10)[:, None, None]
    cov_r += eye * (ridge * np.trace(cov_r, axis1=1, axis2=2) / block_size + 1e-10)[:, None, None]

    def power(mat, exponent):
        values, vectors = np.linalg.eigh((mat + mat.transpose(0, 2, 1)) / 2)
        return (vectors * np.maximum(values, 1e-12)[:, None, :] ** exponent) @ vectors.transpose(0, 2, 1)

    sq, inv = power(cov_s, .5), power(cov_s, -.5)
    transform = inv @ power(sq @ cov_r @ sq, .5) @ inv
    mapped = np.einsum("tbi,bij->tbj", cs, transform) + mr
    out = np.empty_like(src)
    out[:, order] = mapped.reshape(src.shape)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite MKL features.")
    return out.astype(np.float32)


def load_wavlm(path, device):
    from wavlm.WavLM import WavLM, WavLMConfig
    # This file is the original, trusted kNN-VC release, not user-supplied pickle.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = WavLM(WavLMConfig(ckpt["cfg"]))
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode(model, waveform, device):
    x = torch.as_tensor(waveform, dtype=torch.float32, device=device)[None]
    if model.cfg.normalize:
        x = F.layer_norm(x, x.shape)
    # Keep extraction in float32; AMP is used only for vocoder adaptation.
    features = model.extract_features(x, output_layer=6, ret_layer_results=False)[0]
    return features[0].float().cpu().numpy()


def data_signature(records, cfg, asset_manifest):
    data_keys = ["seed", "train_speakers", "valid_speakers", "utterances_per_speaker",
                 "min_seconds", "max_seconds", "mkl_block_size", "mkl_ridge"]
    return fingerprint({"version": VERSION, "records": records,
                        "parameters": {k: cfg[k] for k in data_keys}, "assets": asset_manifest})


def features_cached(records, cfg, asset_manifest, run_dir):
    signature = data_signature(records, cfg, asset_manifest)
    return all((Path(run_dir) / "features" / f"{speaker}_{signature[:16]}.pt").exists()
               for speaker in {r["speaker"] for r in records})


def prepare_features(corpus, records, assets, local_root, run_dir, cfg, asset_manifest):
    """A shard per speaker allows interrupted preparation to resume on Drive."""
    local = Path(local_root) / "features"
    persistent = Path(run_dir) / "features"
    local.mkdir(parents=True, exist_ok=True)
    persistent.mkdir(parents=True, exist_ok=True)
    signature = data_signature(records, cfg, asset_manifest)
    groups = {}
    for record in records:
        groups.setdefault(record["speaker"], []).append(record)
    model = None
    manifest = []
    try:
        for speaker, group in tqdm(groups.items(), desc="Preparing/caching speaker shards"):
            filename = f"{speaker}_{signature[:16]}.pt"
            cached, target = persistent / filename, local / filename
            if cached.exists():
                if not target.exists() or target.stat().st_size != cached.stat().st_size:
                    copy_atomic(cached, target)
            else:
                if model is None:
                    model = load_wavlm(assets["WavLM-Large.pt"], "cuda")
                raw, waves = {}, {}
                for r in group:
                    wav, sr = sf.read(Path(corpus) / r["path"], dtype="float32")
                    if sr != SR or wav.ndim != 1:
                        raise ValueError("Expected mono 16 kHz LibriSpeech audio.")
                    wav = wav * (.95 / max(float(np.max(np.abs(wav))), 1e-8))
                    raw[r["id"]] = encode(model, wav, "cuda")
                    waves[r["id"]] = wav
                entries = {}
                for r in group:
                    features = raw[r["id"]]
                    mapped = mkl_map(features, raw[r["ref_id"]], cfg["mkl_block_size"], cfg["mkl_ridge"])
                    samples = len(features) * HOP
                    if len(waves[r["id"]]) < samples:
                        raise ValueError("Audio is shorter than its feature grid.")
                    entries[r["id"]] = {
                        "raw": torch.from_numpy(features).half(),
                        "mkl": torch.from_numpy(mapped).half(),
                        "waveform": torch.from_numpy(waves[r["id"]][:samples].copy()),
                    }
                atomic_torch(target, {"signature": signature, "entries": entries})
                copy_atomic(target, cached)
            # Validate the completed shard rather than trusting an interrupted file.
            shard = torch.load(target, map_location="cpu", weights_only=True)
            if shard["signature"] != signature or set(shard["entries"]) != {r["id"] for r in group}:
                raise RuntimeError(f"Invalid cache shard: {target}")
            for record in group:
                manifest.append({**record, "shard": filename})
            del shard
        atomic_json(Path(run_dir) / "data_manifest.json", {"signature": signature, "records": manifest})
        atomic_json(local / "manifest.json", {"signature": signature, "records": manifest})
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return local, signature


class FeatureBank:
    def __init__(self, feature_dir, cache_speakers=2):
        self.root = Path(feature_dir)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.signature = manifest["signature"]
        self.records = manifest["records"]
        self.cache = OrderedDict()
        self.limit = cache_speakers

    def get(self, record):
        name = record["shard"]
        if name not in self.cache:
            obj = torch.load(self.root / name, map_location="cpu", weights_only=True)
            if obj["signature"] != self.signature:
                raise RuntimeError("Feature cache configuration mismatch.")
            self.cache[name] = obj["entries"]
        self.cache.move_to_end(name)
        while len(self.cache) > self.limit:
            self.cache.popitem(last=False)
        return self.cache[name][record["id"]]

    def batch(self, split, batch_size, frames, rng, raw_probability=0.):
        eligible = [r for r in self.records if r["split"] == split]
        if not eligible:
            raise ValueError(f"Empty split: {split}")
        features, waves = [], []
        for _ in range(batch_size):
            entry = self.get(rng.choice(eligible))
            kind = "raw" if rng.random() < raw_probability else "mkl"
            x, y = entry[kind], entry["waveform"]
            if len(x) < frames or len(y) < len(x) * HOP:
                raise ValueError("Prepared utterance is too short or not aligned.")
            start = rng.randrange(len(x) - frames + 1)
            features.append(x[start:start + frames].float())
            waves.append(y[start * HOP:(start + frames) * HOP].float())
        return torch.stack(features), torch.stack(waves)[:, None]


class LogMel(torch.nn.Module):
    """Float32, Slaney mel frontend matching the original HiFiGAN training."""
    def __init__(self, config):
        super().__init__()
        from librosa.filters import mel
        self.n_fft = config["n_fft"]
        self.hop = config["hop_size"]
        filters = mel(sr=SR, n_fft=self.n_fft, n_mels=config["num_mels"],
                      fmin=config["fmin"], fmax=config["fmax"])
        self.register_buffer("filters", torch.from_numpy(filters))
        self.register_buffer("window", torch.hann_window(config["win_size"]))

    def forward(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            wave = wave.float().squeeze(1)
            pad = (self.n_fft - self.hop) // 2
            wave = F.pad(wave[:, None], (pad, pad), mode="reflect").squeeze(1)
            spectrum = torch.stft(wave, self.n_fft, self.hop, window=self.window,
                                  center=False, return_complex=True)
            magnitude = torch.sqrt(spectrum.real.square() + spectrum.imag.square() + 1e-9)
            return torch.log((self.filters @ magnitude).clamp_min(1e-5))


def load_generator(path, device, model_config=None):
    from hifigan.models import Generator
    from hifigan.utils import AttrDict
    model = Generator(AttrDict(model_config or BASE_CONFIG))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["generator"], strict=True)
    return model.to(device)


def loss_discriminator(real, fake):
    return sum((1 - r.float()).square().mean() + f.float().square().mean()
               for r, f in zip(real, fake))


def loss_generator(fake, real_maps, fake_maps):
    adv = sum((1 - f.float()).square().mean() for f in fake)
    fm = 2 * sum((r.detach().float() - f.float()).abs().mean()
                 for real, generated in zip(real_maps, fake_maps)
                 for r, f in zip(real, generated))
    return adv + fm


@torch.inference_mode()
def validate(generator, bank, mel, cfg, device):
    generator.eval()
    rng = random.Random(cfg["seed"] + 100_000)
    errors = []
    for _ in range(cfg["validation_batches"]):
        x, y = bank.batch("valid", 1, cfg["segment_frames"], rng)
        prediction = generator(x.to(device))
        if prediction.shape != y.shape:
            raise RuntimeError(f"Misaligned validation audio: {prediction.shape} vs {y.shape}")
        errors.append(F.l1_loss(mel(prediction), mel(y.to(device))).item())
    generator.train()
    return float(np.mean(errors))


def run_training(feature_dir, assets, run_dir, local_root, cfg, model_config=None,
                 device="cuda", model_factory=None):
    """One-GPU GAN adaptation, explicit pretrained init and complete restart state."""
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime in Colab before training.")
    if cfg["max_steps"] < 1 or cfg["save_every"] < 1 or cfg["validate_every"] < 1:
        raise ValueError("Step counts/intervals must be positive.")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
    bank = FeatureBank(feature_dir)
    model_config = model_config or BASE_CONFIG
    # max_steps can be increased on restart; settings affecting updates cannot.
    ignored = {"max_steps", "save_every", "validate_every", "log_every"}
    training_signature = fingerprint({"version": VERSION, "data": bank.signature,
        "model": model_config, "config": {k: v for k, v in cfg.items() if k not in ignored}})
    run_dir, local_root = Path(run_dir), Path(local_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    state_dir = run_dir / "checkpoints"
    state_dir.mkdir(exist_ok=True)
    latest = state_dir / "latest.pt"
    previous = state_dir / "previous.pt"
    # CPU load avoids holding all model/optimizer checkpoint tensors on the GPU.
    state = None
    latest_is_valid = False
    if latest.exists() or previous.exists():
        errors = []
        required = {"training_signature", "step", "best_validation_mel", "generator", "mpd", "msd",
                    "optim_g", "optim_d", "scaler_g", "scaler_d", "batch_rng", "python_rng",
                    "numpy_rng", "torch_rng", "cuda_rng"}
        for candidate in (latest, previous):
            if not candidate.exists():
                continue
            try:
                loaded = torch.load(candidate, map_location="cpu", weights_only=False)
                if not isinstance(loaded, dict) or not required.issubset(loaded):
                    raise RuntimeError("Incomplete restart state.")
            except Exception as exc:
                errors.append(f"{candidate.name}: {exc}")
                continue
            if loaded["training_signature"] != training_signature:
                raise ValueError("Checkpoint/config mismatch. Restore settings or change RUN_NAME.")
            state = loaded
            del loaded
            latest_is_valid = candidate == latest
            print(f"Resuming {candidate.name}: completed steps={state['step']}")
            break
        if state is None:
            raise RuntimeError("No readable restart checkpoint. " + "; ".join(errors))
    if model_factory is None:
        from hifigan.models import MultiPeriodDiscriminator, MultiScaleDiscriminator
        generator = load_generator(assets["prematch_g_02500000.pt"], device, model_config)
        mpd, msd = MultiPeriodDiscriminator().to(device), MultiScaleDiscriminator().to(device)
    else:  # CPU verification with small models, not used by the notebook.
        generator, mpd, msd = model_factory()
        generator, mpd, msd = generator.to(device), mpd.to(device), msd.to(device)
    opt_g = torch.optim.AdamW(generator.parameters(), lr=cfg["learning_rate"], betas=(.8, .99))
    opt_d = torch.optim.AdamW(itertools.chain(mpd.parameters(), msd.parameters()),
                              lr=cfg["learning_rate"], betas=(.8, .99))
    use_amp = bool(cfg["fp16"] and device.type == "cuda")
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, best = 0, float("inf")
    rng = random.Random(cfg["seed"])
    if state is not None:
        generator.load_state_dict(state["generator"])
        mpd.load_state_dict(state["mpd"])
        msd.load_state_dict(state["msd"])
        opt_g.load_state_dict(state["optim_g"])
        opt_d.load_state_dict(state["optim_d"])
        scaler_g.load_state_dict(state["scaler_g"])
        scaler_d.load_state_dict(state["scaler_d"])
        step, best = state["step"], state["best_validation_mel"]
        rng.setstate(state["batch_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    generator.train()
    mpd.train()
    msd.train()
    mel = LogMel(model_config).to(device)
    atomic_json(run_dir / "training_config.json", {"config": cfg, "model": model_config,
                                                   "training_signature": training_signature})
    atomic_json(run_dir / "config.json", model_config)
    log_path = run_dir / "metrics.jsonl"
    last_saved_step = None

    def log(row):
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def export(name):
        temp = local_root / name
        atomic_torch(temp, {"generator": generator.state_dict(), "step": step,
                            "training_signature": training_signature})
        copy_atomic(temp, run_dir / name)

    def save():
        nonlocal latest_is_valid, last_saved_step
        temp = local_root / "restart.pt"
        atomic_torch(temp, {
            "version": VERSION, "training_signature": training_signature, "step": step,
            "best_validation_mel": best, "generator": generator.state_dict(),
            "mpd": mpd.state_dict(), "msd": msd.state_dict(),
            "optim_g": opt_g.state_dict(), "optim_d": opt_d.state_dict(),
            "scaler_g": scaler_g.state_dict(), "scaler_d": scaler_d.state_dict(),
            "batch_rng": rng.getstate(), "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        })
        if latest.exists() and latest_is_valid:
            copy_atomic(latest, previous)
        copy_atomic(temp, latest)
        latest_is_valid = True
        last_saved_step = step
        export("g_latest.pt")
        print(f"Saved complete state at step {step}: {latest}", flush=True)

    # Check the data/architecture alignment before the first optimizer update.
    probe_rng = random.Random(cfg["seed"])
    probe_x, probe_y = bank.batch("train", 1, cfg["segment_frames"], probe_rng)
    with torch.no_grad():
        prediction = generator(probe_x.to(device))
        if prediction.shape != probe_y.shape or mel(prediction).shape != mel(probe_y.to(device)).shape:
            raise RuntimeError("Feature/waveform/mel alignment check failed.")
    del probe_x, probe_y, prediction
    if step == 0:
        baseline = validate(generator, bank, mel, cfg, device)
        best = baseline
        log({"step": 0, "validation_mel": baseline, "kind": "pretrained_baseline"})
        export("g_best.pt")
        save()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        while step < cfg["max_steps"]:
            x, y = bank.batch("train", cfg["batch_size"], cfg["segment_frames"], rng,
                              cfg["raw_probability"])
            x, y = x.to(device), y.to(device)
            adversarial = step >= cfg["warmup_steps"]
            opt_g.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                y_hat = generator(x)
            if adversarial:
                opt_d.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    pr, pf, _, _ = mpd(y, y_hat.detach())
                    sr, sfake, _, _ = msd(y, y_hat.detach())
                    loss_d = loss_discriminator(pr, pf) + loss_discriminator(sr, sfake)
                if not torch.isfinite(loss_d):
                    raise FloatingPointError("Nonfinite discriminator loss; try fp16=False in a NEW run.")
                scaler_d.scale(loss_d).backward()
                scaler_d.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(itertools.chain(mpd.parameters(), msd.parameters()), 10.)
                scaler_d.step(opt_d)
                scaler_d.update()
                opt_d.zero_grad(set_to_none=True)
                del pr, pf, sr, sfake
            loss_mel = F.l1_loss(mel(y_hat), mel(y))
            loss_g = 45 * loss_mel
            if adversarial:
                # Discriminator weights stay fixed during the generator update.
                mpd.requires_grad_(False)
                msd.requires_grad_(False)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    _, pf, rm, fm = mpd(y, y_hat)
                    loss_g = loss_g + loss_generator(pf, rm, fm)
                    _, sfake, rm2, fm2 = msd(y, y_hat)
                    loss_g = loss_g + loss_generator(sfake, rm2, fm2)
            if not torch.isfinite(loss_g):
                raise FloatingPointError("Nonfinite generator loss; try fp16=False in a NEW run.")
            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 10.)
            scaler_g.step(opt_g)
            scaler_g.update()
            if adversarial:
                mpd.requires_grad_(True)
                msd.requires_grad_(True)
                del pf, sfake, rm, fm, rm2, fm2
            step += 1
            if step % cfg["log_every"] == 0:
                row = {"step": step, "train_mel": loss_mel.item(), "generator_loss": loss_g.item(),
                       "adversarial": adversarial, "elapsed_seconds": time.monotonic() - started}
                if device.type == "cuda":
                    row["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
                print(row, flush=True)
                log(row)
            # Drop the training graph before validation/checkpoint CPU copies.
            del x, y, y_hat, loss_g, loss_mel
            if adversarial:
                del loss_d
            if step % cfg["validate_every"] == 0:
                error = validate(generator, bank, mel, cfg, device)
                log({"step": step, "validation_mel": error, "kind": "validation"})
                print(f"Validation step {step}: mel L1={error:.5f}", flush=True)
                if error < best:
                    best = error
                    export("g_best.pt")
            if step % cfg["save_every"] == 0:
                save()
        # Always validate/export the final update, including short smoke runs.
        error = validate(generator, bank, mel, cfg, device)
        log({"step": step, "validation_mel": error, "kind": "final_validation"})
        if error < best:
            best = error
            export("g_best.pt")
        if last_saved_step != step:
            save()
    except KeyboardInterrupt:
        # An interrupt may happen halfway through an optimizer update. Never save
        # that partial update: latest/previous remain complete periodic snapshots.
        print("Interrupted. Resume from the last complete periodic checkpoint.")
    finally:
        del generator, mpd, msd, opt_g, opt_d, bank, mel
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {"completed_steps": step, "best_validation_mel": best,
            "latest_generator": str(run_dir / "g_latest.pt")}


@torch.inference_mode()
def export_listening(feature_dir, assets, run_dir, cfg, model_config=None, device="cuda"):
    """Same input features, baseline and adapted outputs; also held-out cross-speaker VC."""
    bank = FeatureBank(feature_dir)
    valid = [r for r in bank.records if r["split"] == "valid"]
    source = valid[0]
    target = next(r for r in valid if r["speaker"] != source["speaker"])
    s, r = bank.get(source), bank.get(target)
    converted = mkl_map(s["raw"].float().numpy(), r["raw"].float().numpy(),
                        cfg["mkl_block_size"], cfg["mkl_ridge"])
    cases = {"same_speaker_mkl": s["mkl"].float(), "cross_speaker_mkl": torch.from_numpy(converted)}
    out = Path(run_dir) / "listening"
    out.mkdir(exist_ok=True)
    # Keep common gain; per-output peak normalization could hide loudness changes.
    sf.write(out / "source.wav", s["waveform"].numpy(), SR, subtype="FLOAT")
    sf.write(out / "reference.wav", r["waveform"].numpy(), SR, subtype="FLOAT")
    variants = {"pretrained": Path(assets["prematch_g_02500000.pt"]),
                "adapted_latest": Path(run_dir) / "g_latest.pt",
                "adapted_best_mel": Path(run_dir) / "g_best.pt"}
    for variant, path in variants.items():
        generator = load_generator(path, device, model_config).eval()
        for case, x in cases.items():
            wav = generator(x[None].to(device)).squeeze().float().cpu().numpy()
            if not np.isfinite(wav).all():
                raise FloatingPointError("Nonfinite generated audio.")
            sf.write(out / f"{case}_{variant}.wav", wav, SR, subtype="FLOAT")
        del generator
    atomic_json(out / "pairs.json", {"source": source, "reference": target,
                "note": "Cross-speaker audio has no paired target waveform. Best-mel uses same-speaker validation."})
    bank.cache.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
