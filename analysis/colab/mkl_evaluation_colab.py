"""Paired pretrained/adapted MKL-VC evaluation, independent of GAN training."""
from __future__ import annotations

import csv
import gc
import importlib.metadata
import json
from pathlib import Path
import re
import tarfile
import zipfile

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

import mkl_vocoder_colab as m


EVAL_VERSION = 2
ECAPA_REPO = "speechbrain/spkrec-ecapa-voxceleb"
ASR_REPO = "Systran/faster-whisper-base"


def normalize_text(text):
    """English protocol used by the local LibriSpeech experiments; CER includes spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z\s]", " ", text.lower())).strip()


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def error_counts(reference, hypothesis):
    reference, hypothesis = normalize_text(reference), normalize_text(hypothesis)
    words = reference.split()
    if not words or not reference:
        raise ValueError("An evaluation reference transcript must not be empty.")
    we = edit_distance(words, hypothesis.split())
    ce = edit_distance(reference, hypothesis)
    return dict(word_edits=we, word_count=len(words), char_edits=ce,
                char_count=len(reference), wer=we / len(words), cer=ce / len(reference))


def build_pairs(records, targets_per_source):
    by_speaker = {}
    for r in records:
        by_speaker.setdefault(r["speaker"], []).append(r)
    speakers = sorted(by_speaker)
    if not 1 <= targets_per_source < len(speakers):
        raise ValueError("targets_per_source must be less than the number of speakers.")
    pairs = []
    for index, speaker in enumerate(speakers):
        for source in by_speaker[speaker]:
            for offset in range(1, targets_per_source + 1):
                target = speakers[(index + offset) % len(speakers)]
                eligible = [r for r in by_speaker[target]
                            if normalize_text(r["text"]) != normalize_text(source["text"])]
                if len(eligible) < 2:
                    raise ValueError("Need two different-text target utterances for reference/enrollment.")
                ref = eligible[0]
                enrollment = next((r for r in eligible[1:]
                                   if normalize_text(r["text"]) != normalize_text(ref["text"])), None)
                if enrollment is None:
                    raise ValueError("Reference and enrollment need different texts.")
                pairs.append(dict(pair_id=f"{source['id']}__{ref['id']}", source=source["id"],
                                  reference=ref["id"], enrollment=enrollment["id"],
                                  source_speaker=speaker, target_speaker=target, text=source["text"]))
    return pairs


def get_test_corpus(local_root):
    root = Path(local_root) / "test_corpus"
    corpus = root / "LibriSpeech/test-clean"
    marker = root / "complete.json"
    if marker.exists() and corpus.is_dir():
        return corpus
    archive = m.download("https://www.openslr.org/resources/12/test-clean.tar.gz",
                         root / "test-clean.tar.gz", 300_000_000)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(root, filter="data")
    m.atomic_json(marker, {"archive_bytes": archive.stat().st_size})
    archive.unlink()
    return corpus


def prepare_test_features(corpus, records, assets, local_root, device="cuda"):
    root = Path(local_root)
    signature = m.fingerprint({"version": EVAL_VERSION, "records": records, "device": str(device),
                                "wavlm": m.sha256_file(assets["WavLM-Large.pt"])})
    cache = root / f"test_features_{signature[:16]}.pt"
    if cache.exists():
        result = torch.load(cache, map_location="cpu", weights_only=True)
        if result["signature"] != signature:
            raise RuntimeError("Test feature cache mismatch.")
        return result["entries"]
    encoder = m.load_wavlm(assets["WavLM-Large.pt"], device)
    entries = {}
    try:
        for record in tqdm(records, desc="Test-clean WavLM features"):
            wave, sr = sf.read(Path(corpus) / record["path"], dtype="float32")
            if sr != m.SR or wave.ndim != 1:
                raise ValueError("Expected mono 16 kHz test-clean audio.")
            wave = peak_normalize(wave)
            x = m.encode(encoder, wave, device)
            entries[record["id"]] = {"features": torch.from_numpy(x),
                                      "waveform": torch.from_numpy(wave[:len(x) * m.HOP].copy())}
        m.atomic_torch(cache, {"signature": signature, "entries": entries})
    finally:
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return entries


def peak_normalize(wave):
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("Expected finite mono audio.")
    return wave * (.95 / max(float(np.max(np.abs(wave))), 1e-8))


def snapshot_generators(assets, run_dir, eval_root, checkpoint_name="g_latest.pt"):
    """Freeze a completed generator so an interrupted evaluation uses the same weights."""
    eval_root = Path(eval_root)
    manifest_path = eval_root / "generator_snapshots.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["adapted_filename"] != checkpoint_name:
            raise ValueError("Checkpoint selection changed; use a new EVAL_NAME.")
        for entry in manifest["variants"].values():
            path = eval_root / entry["path"]
            if m.sha256_file(path) != entry["sha256"]:
                raise RuntimeError("Generator snapshot is missing/corrupt; use a new EVAL_NAME.")
        return manifest
    source = Path(run_dir) / checkpoint_name
    if not source.exists():
        raise FileNotFoundError(f"Finish training first: {source}")
    variants = {}
    for name, path in {"pretrained": Path(assets["prematch_g_02500000.pt"]), "adapted": source}.items():
        target = eval_root / "snapshots" / f"{name}.pt"
        m.copy_atomic(path, target)
        checkpoint = torch.load(target, map_location="cpu", weights_only=True)
        variants[name] = {"path": str(target.relative_to(eval_root)),
                          "sha256": m.sha256_file(target), "step": checkpoint.get("step")}
    manifest = {"adapted_filename": checkpoint_name, "variants": variants}
    m.atomic_json(manifest_path, manifest)
    return manifest


@torch.inference_mode()
def generate_audio(entries, pairs, snapshots, eval_root, ridge=1e-6, device="cuda"):
    eval_root = Path(eval_root)
    originals = eval_root / "audio/original"
    originals.mkdir(parents=True, exist_ok=True)
    for key, entry in entries.items():
        path = originals / f"{key}.wav"
        if not path.exists():
            sf.write(path, entry["waveform"].numpy(), m.SR, subtype="FLOAT")
    # Identical conversion features are reused for both vocoders.
    mapped = {p["pair_id"]: m.mkl_map(entries[p["source"]]["features"].numpy(),
                entries[p["reference"]]["features"].numpy(), block_size=2, ridge=ridge) for p in pairs}
    for name, checkpoint in snapshots["variants"].items():
        root = eval_root / "audio" / name
        root.mkdir(exist_ok=True)
        missing = [p for p in pairs if not (root / f"{p['pair_id']}.wav").exists()]
        if not missing:
            continue
        generator = m.load_generator(eval_root / checkpoint["path"], device).eval()
        try:
            for pair in tqdm(missing, desc=f"Vocode: {name}"):
                features = torch.from_numpy(mapped[pair["pair_id"]])[None].to(device)
                wav = generator(features).squeeze().float().cpu().numpy()
                if not np.isfinite(wav).all():
                    raise FloatingPointError("Nonfinite vocoder output.")
                path = root / f"{pair['pair_id']}.wav"
                temporary = path.with_suffix(".tmp.wav")
                sf.write(temporary, wav, m.SR, subtype="FLOAT")
                temporary.replace(path)
        finally:
            del generator
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def resolve_metric_assets(persistent_root, asr_device="cpu"):
    """Resolve immutable HF revisions and save them for later notebook restarts."""
    from huggingface_hub import HfApi, snapshot_download, hf_hub_download
    root = Path(persistent_root) / "metric_assets"
    root.mkdir(parents=True, exist_ok=True)
    revision_file = root / "revisions.json"
    if revision_file.exists():
        revisions = json.loads(revision_file.read_text())
    else:
        api = HfApi()
        revisions = {repo: api.model_info(repo).sha for repo in [ECAPA_REPO, ASR_REPO]}
        m.atomic_json(revision_file, revisions)
    asr_path = snapshot_download(ASR_REPO, revision=revisions[ASR_REPO],
                    allow_patterns=["model.bin", "config.json", "tokenizer.json", "vocabulary.*"],
                    local_dir=root / "whisper-base")
    ecapa_path = hf_hub_download(ECAPA_REPO, "embedding_model.ckpt", revision=revisions[ECAPA_REPO],
                                local_dir=root / "ecapa")
    versions = {}
    for package in ["torch", "torchaudio", "speechbrain", "faster-whisper", "ctranslate2", "numpy"]:
        versions[package] = importlib.metadata.version(package)
    return dict(asr_path=str(asr_path), ecapa_path=str(ecapa_path), revisions=revisions,
                ecapa_sha256=m.sha256_file(ecapa_path), asr_device=asr_device,
                asr_compute_type="int8" if asr_device == "cpu" else "float16",
                language="en", beam_size=5, vad_filter=False, temperature=0.,
                condition_on_previous_text=True, versions=versions,
                ecapa_embedding="192d, cosine, sentence mean removal; no global embedding mean removal",
                cer_normalization="lowercase ASCII letters/digits; punctuation->space; CER includes spaces")


class EcapaEncoder:
    def __init__(self, path, device="cuda"):
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.processing.features import InputNormalization
        self.device = torch.device(device)
        self.fbank = Fbank(n_mels=80).to(self.device).eval()
        self.norm = InputNormalization(norm_type="sentence", std_norm=False).to(self.device).eval()
        self.model = ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072],
                               kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                               attention_channels=128, lin_neurons=192)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.model = self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, wave):
        x = torch.from_numpy(peak_normalize(wave))[None].to(self.device)
        lengths = torch.ones(1, device=self.device)
        features = self.norm(self.fbank(x), lengths)
        vector = self.model(features, lengths).flatten()
        return F.normalize(vector.float(), dim=0).cpu().numpy()


def read_audio(path):
    wave, sr = sf.read(path, dtype="float32")
    if sr != m.SR or wave.ndim != 1:
        raise ValueError(f"Expected 16 kHz mono: {path}")
    return peak_normalize(wave)


def score_audio(pairs, eval_root, metric_assets, ecapa_device="cuda", asr_factory=None,
                ecapa_factory=None):
    """Run ASR and ECAPA separately to keep GPU memory usage low; cache each file."""
    root = Path(eval_root)
    paths = sorted((root / "audio").rglob("*.wav"))
    paths = [p for p in paths if not p.name.endswith(".tmp.wav")]
    asr_cache = root / "asr_cache.json"
    transcripts = json.loads(asr_cache.read_text()) if asr_cache.exists() else {}
    if asr_factory is None:
        from faster_whisper import WhisperModel
        asr_factory = lambda: WhisperModel(metric_assets["asr_path"], device=metric_assets["asr_device"],
                            compute_type=metric_assets["asr_compute_type"], cpu_threads=2)
    pending = [p for p in paths if str(p.relative_to(root)) not in transcripts]
    if pending:
        asr = asr_factory()
        try:
            for path in tqdm(pending, desc="Whisper-base WER/CER"):
                segments, _ = asr.transcribe(read_audio(path), language="en", beam_size=5,
                         vad_filter=False, temperature=0., condition_on_previous_text=True)
                transcripts[str(path.relative_to(root))] = normalize_text(" ".join(s.text for s in segments))
                m.atomic_json(asr_cache, transcripts)
        finally:
            del asr
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    embedding_path = root / "ecapa_cache.json"
    embeddings = json.loads(embedding_path.read_text()) if embedding_path.exists() else {}
    pending = [p for p in paths if str(p.relative_to(root)) not in embeddings]
    if pending:
        encoder = (ecapa_factory or (lambda: EcapaEncoder(metric_assets["ecapa_path"], ecapa_device)))()
        try:
            for path in tqdm(pending, desc="ECAPA speaker embeddings"):
                vector = encoder(read_audio(path))
                if not np.isfinite(vector).all():
                    raise FloatingPointError("Nonfinite ECAPA embedding.")
                embeddings[str(path.relative_to(root))] = vector.tolist()
                m.atomic_json(embedding_path, embeddings)
        finally:
            del encoder
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    rows = []
    def original(key):
        return f"audio/original/{key}.wav"

    def cosine(a, b):
        va, vb = np.asarray(embeddings[a]), np.asarray(embeddings[b])
        return float(np.clip(np.dot(va, vb) / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-12), -1, 1))

    for pair in pairs:
        for variant in ["original", "pretrained", "adapted"]:
            path = original(pair["source"]) if variant == "original" else f"audio/{variant}/{pair['pair_id']}.wav"
            row = {**pair, "variant": variant, "hypothesis": transcripts[path],
                   **error_counts(pair["text"], transcripts[path]),
                   "ecapa_target": cosine(path, original(pair["reference"])),
                   "ecapa_source": cosine(path, original(pair["source"])),
                   "ecapa_enrollment": cosine(path, original(pair["enrollment"])),
                   "target_same_speaker_control": cosine(original(pair["reference"]), original(pair["enrollment"]))}
            rows.append(row)
    m.atomic_json(root / "rows.json", rows)
    with open(root / "rows.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows, seed=42, bootstrap_repeats=2000):
    variants = {}
    for name in ["original", "pretrained", "adapted"]:
        selected = [r for r in rows if r["variant"] == name]
        if not selected:
            raise ValueError(f"Missing variant: {name}")
        variants[name] = {
            "n_pairs": len(selected), "n_unique_sources": len({r["source"] for r in selected}),
            **{metric: float(np.mean([r[metric] for r in selected])) for metric in
               ["wer", "cer", "ecapa_target", "ecapa_source", "ecapa_enrollment", "target_same_speaker_control"]},
            "wer_micro": sum(r["word_edits"] for r in selected) / sum(r["word_count"] for r in selected),
            "cer_micro": sum(r["char_edits"] for r in selected) / sum(r["char_count"] for r in selected),
        }
    before = {r["pair_id"]: r for r in rows if r["variant"] == "pretrained"}
    after = {r["pair_id"]: r for r in rows if r["variant"] == "adapted"}
    if (before.keys() != after.keys() or len(before) != variants["pretrained"]["n_pairs"]
            or len(after) != variants["adapted"]["n_pairs"]):
        raise ValueError("Pretrained/adapted rows must be uniquely paired.")
    clusters = sorted({r["source_speaker"] for r in before.values()})
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(clusters), size=(bootstrap_repeats, len(clusters)))
    changes = {}
    for metric in ["wer", "cer", "ecapa_target", "ecapa_source", "ecapa_enrollment"]:
        sums, counts = [], []
        deltas = []
        for speaker in clusters:
            values = [after[key][metric] - row[metric] for key, row in before.items()
                      if row["source_speaker"] == speaker]
            deltas.extend(values)
            sums.append(sum(values))
            counts.append(len(values))
        boot = np.asarray(sums)[samples].sum(1) / np.asarray(counts)[samples].sum(1)
        changes[metric] = {"mean_delta_adapted_minus_pretrained": float(np.mean(deltas)),
                          "ci95": [float(x) for x in np.quantile(boot, [.025, .975])]}
    differences = [after[key]["wer"] - before[key]["wer"] for key in before]
    return {"variants": variants, "paired_changes": changes,
            "wer_pair_wins_losses_ties": {"wins": sum(d < 0 for d in differences),
                    "losses": sum(d > 0 for d in differences), "ties": sum(d == 0 for d in differences)},
            "bootstrap": {"cluster": "source_speaker", "clusters": len(clusters),
                          "repeats": bootstrap_repeats, "seed": seed},
            "units": "WER/CER are fractions; ECAPA is cosine, not a probability.",
            "limitations": ["One reference and separate enrollment utterance per target speaker.",
                "Source-speaker bootstrap does not fully model shared target-speaker dependencies.",
                "WER/CER/ECAPA do not measure naturalness; no MOS/UTMOS is computed.",
                "This is a new fixed test sample, not the earlier 100/1000-pair experiment."]}


def export_report(eval_root, pairs, metric_assets):
    root = Path(eval_root)
    rows = json.loads((root / "rows.json").read_text())
    summary = summarize(rows)
    summary["protocol"] = metric_assets
    summary["generator_snapshots"] = json.loads((root / "generator_snapshots.json").read_text())
    m.atomic_json(root / "summary.json", summary)
    lines = ["# MKL vocoder: pretrained vs adapted", "",
             "WER/CER below are per-pair means in percent; ECAPA is cosine.", "",
             "| Variant | WER % | CER % | ECAPA target | ECAPA source | ECAPA enrollment |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, values in summary["variants"].items():
        lines.append(f"| {name} | {100*values['wer']:.2f} | {100*values['cer']:.2f} | "
                     f"{values['ecapa_target']:.4f} | {values['ecapa_source']:.4f} | {values['ecapa_enrollment']:.4f} |")
    lines += ["", "Paired changes: adapted minus pretrained; 95% source-speaker cluster bootstrap CI.", ""]
    for metric, change in summary["paired_changes"].items():
        factor = 100 if metric in ("wer", "cer") else 1
        unit = "percentage points" if factor == 100 else "cosine"
        lo, hi = change["ci95"]
        lines.append(f"- {metric}: {factor*change['mean_delta_adapted_minus_pretrained']:+.4f} {unit}, "
                     f"CI [{factor*lo:+.4f}, {factor*hi:+.4f}]")
    lines += ["", "## Limits", ""] + ["- " + note for note in summary["limitations"]]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    m.atomic_json(root / "pairs.json", pairs)
    bundle = root / "results_for_review.zip"
    run_dir = root.parents[1]
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for filename in ["summary.json", "rows.json", "rows.csv", "report.md", "pairs.json",
                         "protocol.json", "generator_snapshots.json", "asr_cache.json", "ecapa_cache.json"]:
            path = root / filename
            if path.exists():
                z.write(path, filename)
        for filename in ["metrics.jsonl", "training_config.json", "environment.json"]:
            path = run_dir / filename
            if path.exists():
                z.write(path, f"training/{filename}")
        # A few representative pairs, so the review archive remains small.
        for pair in pairs[:3]:
            for variant in ["pretrained", "adapted"]:
                path = root / f"audio/{variant}/{pair['pair_id']}.wav"
                if path.exists():
                    z.write(path, f"audio/{variant}/{path.name}")
            for key in ["source", "reference", "enrollment"]:
                path = root / f"audio/original/{pair[key]}.wav"
                if path.exists() and f"audio/original/{path.name}" not in z.namelist():
                    z.write(path, f"audio/original/{path.name}")
    return summary, bundle
