"""Reproducible Colab experiment for pairing_ot (imports audio libraries lazily)."""

import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import time

import numpy as np

from pairing_ot import convert_features, make_pairings, pair_diagnostics, paired_comparison


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def lock_protocol(path, protocol):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError(f"Protocol changed. Use a new output directory: {path.parent}")
    else:
        save_json(path, protocol)


def read_audio(path):
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz, got {sr}: {path}")
    audio = audio.mean(axis=1)
    if len(audio) < 16000 or not np.isfinite(audio).all():
        raise ValueError(f"Invalid or too short audio: {path}")
    return audio


def prepare_pairs(data_dir, n_pairs=120, seed=20261213):
    """Balanced source speakers; unique source utterances; 5-10 s full recordings.

    Download LibriSpeech test-clean (~350 MB archive). Reference utterances are
    chosen from another speaker, also 5-10 s. Never crop text-bearing audio.
    A fixed seed gives a stable prefix when n_pairs is increased.
    """
    import pandas as pd
    import soundfile as sf
    from torchaudio.datasets import LIBRISPEECH
    if not isinstance(n_pairs, int) or n_pairs < 1:
        raise ValueError("n_pairs must be positive.")
    root = Path(data_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    LIBRISPEECH(root, url="test-clean", download=True)
    by_speaker = {}
    for transcript in sorted((root / "LibriSpeech/test-clean").rglob("*.trans.txt")):
        for line in transcript.read_text().splitlines():
            utterance, text = line.split(" ", 1)
            path = transcript.parent / f"{utterance}.flac"
            duration = sf.info(path).duration
            if 5 <= duration <= 10:
                speaker = utterance.split("-")[0]
                by_speaker.setdefault(speaker, []).append({
                    "id": utterance, "path": str(path), "text": text,
                    "speaker": speaker, "duration": duration,
                })
    if len(by_speaker) < 2 or sum(map(len, by_speaker.values())) < n_pairs:
        raise ValueError("Not enough eligible utterances or distinct speakers.")
    rng_source, rng_ref = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    speakers = sorted(by_speaker)
    schedule = list(rng_source.permutation(speakers))
    remaining = {s: [by_speaker[s][i] for i in rng_source.permutation(len(by_speaker[s]))]
                 for s in speakers}
    rows = []
    while len(rows) < n_pairs:
        for speaker in schedule:
            if not remaining[speaker]:
                continue
            source = remaining[speaker].pop()
            target_speaker = str(rng_ref.choice([s for s in speakers if s != speaker]))
            reference = by_speaker[target_speaker][int(rng_ref.integers(len(by_speaker[target_speaker])))]
            rows.append({
                "pair_id": f"{source['id']}__{reference['id']}",
                "source_id": source["id"], "reference_id": reference["id"],
                "source_path": source["path"], "reference_path": reference["path"],
                "source_speaker": str(speaker), "reference_speaker": target_speaker,
                "source_text": source["text"], "source_seconds": source["duration"],
                "reference_seconds": reference["duration"],
            })
            if len(rows) == n_pairs:
                break
    return pd.DataFrame(rows)


def download_checkpoints(models_dir):
    import torch
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    for name in ("WavLM-Large.pt", "prematch_g_02500000.pt"):
        destination = models_dir / name
        if not destination.exists():
            temporary = destination.with_suffix(".download")
            torch.hub.download_url_to_file(
                f"https://github.com/bshall/knn-vc/releases/download/v0.1/{name}",
                str(temporary), progress=True)
            temporary.replace(destination)
    return models_dir


def _environment():
    versions = {"python": platform.python_version()}
    for name in ("torch", "torchaudio", "numpy", "speechbrain", "huggingface-hub",
                 "faster-whisper", "ctranslate2", "jiwer", "soundfile"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def run_conversion(pairs, output_dir, repo_dir, models_dir, window_size=16, seed=42):
    """Cache source features once; apply all three pairings to identical inputs.

    Resume only if the manifest, code, environment and checkpoint hashes agree.
    Saves FLOAT WAVs as in the original demo, without enhancement or clipping.
    """
    import pandas as pd
    import soundfile as sf
    import torch
    from tqdm.auto import tqdm
    from wavlm.WavLM import WavLM, WavLMConfig
    from hifigan.models import Generator
    from hifigan.utils import AttrDict

    repo_dir, output_dir, models_dir = map(Path, (repo_dir, output_dir, models_dir))
    if pairs.empty or pairs.pair_id.duplicated().any():
        raise ValueError("Need a nonempty manifest with unique pair IDs.")
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    protocol = {
        "window_size": window_size, "K": 2, "layer": 6, "seed": seed,
        "sample_rate": 16000, "vocoder": "prematched", "vad": False,
        "environment": _environment(), "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip(),
        "code": {p: sha256(Path(__file__).parent / p)
                 for p in ("pairing_ot.py", "pairing_experiment.py")},
        "checkpoints": {p: sha256(models_dir / p)
                        for p in ("WavLM-Large.pt", "prematch_g_02500000.pt")},
        "audio_hashes": {p: sha256(p) for p in sorted(
            set(pairs.source_path) | set(pairs.reference_path))},
        "pairs": pairs.to_dict("records"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_protocol(output_dir / "conversion_protocol.json", protocol)
    pairs.to_csv(output_dir / "pairs.csv", index=False)
    cache = output_dir / "features"
    cache.mkdir(exist_ok=True)
    checkpoint = torch.load(models_dir / "WavLM-Large.pt", map_location="cpu", weights_only=False)
    wavlm = WavLM(WavLMConfig(checkpoint["cfg"]))
    wavlm.load_state_dict(checkpoint["model"])
    del checkpoint
    wavlm = wavlm.to(device).eval()
    config = AttrDict(json.loads((repo_dir / "hifigan/config_v1_wavlm.json").read_text()))
    generator = Generator(config)
    state = torch.load(models_dir / "prematch_g_02500000.pt", map_location="cpu", weights_only=False)
    generator.load_state_dict(state["generator"])
    del state
    generator.remove_weight_norm()
    generator = generator.to(device).eval()

    def features(path):
        # Audio-content hash avoids stale caches if a file is replaced in-place.
        saved = cache / f"{sha256(path)}.npy"
        if not saved.exists():
            audio = torch.from_numpy(read_audio(path))[None].to(device)
            with torch.inference_mode():
                result = wavlm.extract_features(
                    audio, output_layer=6, ret_layer_results=False)[0].squeeze(0)
            temporary = saved.with_suffix(".tmp.npy")
            np.save(temporary, result.cpu().numpy())
            temporary.replace(saved)
        return np.load(saved)

    try:
        for pair in tqdm(pairs.to_dict("records"), desc="Voice conversion"):
            result_file = output_dir / "diagnostics" / f"{pair['pair_id']}.json"
            methods = ("variance", "corr_source", f"hybrid_w{window_size}")
            paths = [output_dir / "audio" / m / f"{pair['pair_id']}.wav" for m in methods]
            if result_file.exists() and all(p.exists() for p in paths):
                continue
            source, reference = features(pair["source_path"]), features(pair["reference_path"])
            start = time.perf_counter()
            pairings = make_pairings(source, window_size=window_size)
            pairing_seconds = time.perf_counter() - start
            rows, stored_pairs = [], {}
            for (method, indices), path in zip(pairings.items(), paths):
                start = time.perf_counter()
                converted = convert_features(source, reference, indices)
                ot_seconds = time.perf_counter() - start
                with torch.inference_mode():
                    prediction = generator(torch.from_numpy(converted)[None].to(device)).cpu().numpy().reshape(-1)
                if not np.isfinite(prediction).all():
                    raise FloatingPointError(f"Non-finite audio for {pair['pair_id']}, {method}")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp.wav")
                sf.write(temporary, prediction, 16000, subtype="FLOAT")
                temporary.replace(path)
                row = {"pair_id": pair["pair_id"], "method": method,
                       "source_speaker": str(pair["source_speaker"]),
                       "pairing_all_methods_seconds": pairing_seconds, "ot_seconds": ot_seconds,
                       "audio_peak": float(np.max(np.abs(prediction)))}
                row.update({"source_" + k: v for k, v in pair_diagnostics(source, indices).items()})
                row.update({"reference_" + k: v for k, v in pair_diagnostics(reference, indices).items()})
                rows.append(row)
                stored_pairs[method] = indices
            result_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(result_file.with_name(result_file.stem + "_pairs.npz"), **stored_pairs)
            save_json(result_file, rows)
    finally:
        del generator, wavlm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    records = [row for pair in pairs.to_dict("records") for row in json.loads(
        (output_dir / "diagnostics" / f"{pair['pair_id']}.json").read_text())]
    diagnostics = pd.DataFrame(records)
    diagnostics.to_csv(output_dir / "diagnostics.csv", index=False)
    return diagnostics


def normalize_text(text):
    """Same fixed English normalization for ground truth and ASR hypotheses."""
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower().replace("’", "'")))


def evaluate(pairs, output_dir, models_dir, window_size=16, asr_name="base"):
    """Evaluate conversion and natural-source controls; no WavLM similarity proxy.

    ECAPA cosine is reported raw [-1, 1], not a probability and not the paper's
    X-vector SIM. Faster-whisper runs on CPU int8 to avoid CUDA-library coupling.
    Evaluation models are loaded only AFTER conversion releases WavLM/HiFi-GAN.
    """
    import pandas as pd
    import torch
    import jiwer
    from faster_whisper import WhisperModel
    from huggingface_hub import HfApi, snapshot_download
    from speechbrain.inference.speaker import EncoderClassifier
    from tqdm.auto import tqdm

    output_dir, models_dir = Path(output_dir), Path(models_dir)
    conversion_protocol = json.loads((output_dir / "conversion_protocol.json").read_text())
    if conversion_protocol["pairs"] != pairs.to_dict("records"):
        raise ValueError("Evaluation manifest differs from conversion manifest.")
    if conversion_protocol["window_size"] != window_size:
        raise ValueError("Evaluation window differs from conversion window.")
    settings_path = output_dir / "evaluation_protocol.json"
    settings = {
        "asr": asr_name, "language": "en", "beam_size": 5,
        "temperature": 0, "vad_filter": False, "condition_on_previous_text": False,
        "asr_device": "cpu", "compute_type": "int8", "environment": _environment(),
        "speaker_model": "speechbrain/spkrec-ecapa-voxceleb",
        "code_sha256": sha256(__file__),
    }
    # Pin HF revisions at the first run, then reuse them when resuming.
    if settings_path.exists():
        old = json.loads(settings_path.read_text())
        settings.update({k: old[k] for k in ("asr_revision", "speaker_revision")})
    else:
        settings["asr_revision"] = HfApi().model_info(f"Systran/faster-whisper-{asr_name}").sha
        settings["speaker_revision"] = HfApi().model_info(settings["speaker_model"]).sha
    lock_protocol(settings_path, settings)
    asr_dir = snapshot_download(f"Systran/faster-whisper-{asr_name}",
                               revision=settings["asr_revision"])
    recognizer = WhisperModel(asr_dir, device="cpu", compute_type="int8", cpu_threads=4)
    speaker_dir = snapshot_download(settings["speaker_model"], revision=settings["speaker_revision"])
    speaker = EncoderClassifier.from_hparams(
        source=speaker_dir, savedir=str(models_dir / "ecapa" / settings["speaker_revision"]),
        overrides={"pretrained_path": speaker_dir},
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"})
    speaker_cache = {}

    def embedding(path):
        key = str(path)
        if key not in speaker_cache:
            with torch.inference_mode():
                value = speaker.encode_batch(torch.from_numpy(read_audio(path))[None]).flatten().cpu()
            speaker_cache[key] = value / value.norm().clamp_min(1e-12)
        return speaker_cache[key]

    methods = ("source", "variance", "corr_source", f"hybrid_w{window_size}")
    rows = []
    try:
        for pair in tqdm(pairs.to_dict("records"), desc="WER / CER / ECAPA"):
            truth = normalize_text(pair["source_text"])
            if not truth:
                raise ValueError("Empty ground-truth transcript.")
            reference_embedding = embedding(pair["reference_path"])
            for method in methods:
                saved = output_dir / "scores" / method / f"{pair['pair_id']}.json"
                if saved.exists():
                    rows.append(json.loads(saved.read_text()))
                    continue
                audio_path = (Path(pair["source_path"]) if method == "source" else
                              output_dir / "audio" / method / f"{pair['pair_id']}.wav")
                segments, _ = recognizer.transcribe(
                    read_audio(audio_path), language="en", beam_size=5, temperature=0,
                    vad_filter=False, condition_on_previous_text=False)
                hypothesis = normalize_text(" ".join(segment.text for segment in segments))
                words = jiwer.process_words(truth, hypothesis)
                chars = jiwer.process_characters(truth, hypothesis)
                row = {
                    "pair_id": pair["pair_id"], "source_speaker": str(pair["source_speaker"]),
                    "reference_speaker": str(pair["reference_speaker"]), "method": method,
                    "wer": float(words.wer), "cer": float(chars.cer),
                    "word_errors": words.substitutions + words.deletions + words.insertions,
                    "n_words": len(truth.split()),
                    "speaker_sim": float(embedding(audio_path) @ reference_embedding),
                    "truth": truth, "hypothesis": hypothesis,
                }
                save_json(saved, row)
                rows.append(row)
    finally:
        del speaker, recognizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    return metrics


def summarize(metrics, output_dir, window_size=16):
    import pandas as pd
    output_dir = Path(output_dir)
    if metrics.duplicated(["pair_id", "method"]).any():
        raise ValueError("Duplicate pair/method observations.")
    counts = metrics.groupby("method").pair_id.nunique()
    if not (counts == metrics.pair_id.nunique()).all():
        raise ValueError("Methods have different pair sets.")
    summary = metrics.groupby("method").agg(
        n_pairs=("pair_id", "count"), mean_wer=("wer", "mean"), median_wer=("wer", "median"),
        mean_cer=("cer", "mean"), speaker_sim=("speaker_sim", "mean"),
        word_errors=("word_errors", "sum"), n_words=("n_words", "sum"))
    summary["corpus_wer"] = summary.word_errors / summary.n_words
    summary.to_csv(output_dir / "summary.csv")
    records = metrics.to_dict("records")
    comparisons = pd.DataFrame([
        paired_comparison(records, method=method, baseline=baseline)
        for method, baseline in (("corr_source", "variance"),
                                 (f"hybrid_w{window_size}", "variance"),
                                 (f"hybrid_w{window_size}", "corr_source"))
    ])
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    return summary, comparisons
