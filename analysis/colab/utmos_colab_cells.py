# %% 1. Run after the completed evaluation notebook: EVAL_ROOT and mkl already exist.
import csv
import gc
import json
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

EVAL_ROOT = Path(EVAL_ROOT)
rows = json.loads((EVAL_ROOT / "rows.json").read_text())
variants = ("original", "pretrained", "adapted")
assert rows and {r["variant"] for r in rows} == set(variants)

def audio_key(row):
    if row["variant"] == "original":
        return f"audio/original/{row['source']}.wav"
    return f"audio/{row['variant']}/{row['pair_id']}.wav"

audio_files = sorted({audio_key(r) for r in rows})
missing = [name for name in audio_files if not (EVAL_ROOT / name).is_file()]
assert not missing, f"Missing audio: {missing[:3]}"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
utmos = torch.hub.load(
    "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True,
).to(DEVICE).eval().requires_grad_(False)
weight_path = Path(torch.hub.get_dir()) / "checkpoints/utmos22_strong_step7459_v1.pt"
UTMOS_PROTOCOL = {
    "model": "tarepan/SpeechMOS:v1.2.0/utmos22_strong",
    "weight_sha256": mkl.sha256_file(weight_path),
    "device": DEVICE, "sample_rate": 16000, "normalization": "peak_0.95",
    "torch": str(torch.__version__),
}
print("Device:", DEVICE, "| unique audio files:", len(audio_files))

# %% 2. Score each unique file once; save complete cache entries atomically.
cache_path = EVAL_ROOT / "utmos_cache.json"
cache = json.loads(cache_path.read_text()) if cache_path.exists() else {
    "protocol": UTMOS_PROTOCOL, "scores": {},
}
assert cache["protocol"] == UTMOS_PROTOCOL, (
    "UTMOS protocol changed. Use the same device/version or rename utmos_cache.json."
)
for name in tqdm(audio_files, desc="UTMOS22 Strong"):
    path = EVAL_ROOT / name
    digest = mkl.sha256_file(path)
    if cache["scores"].get(name, {}).get("sha256") == digest:
        continue
    wave, sr = sf.read(path, dtype="float32")
    assert sr == 16000 and wave.ndim == 1 and len(wave) > 400
    assert np.isfinite(wave).all(), f"Nonfinite audio: {name}"
    wave = wave * (.95 / max(float(np.max(np.abs(wave))), 1e-8))
    with torch.inference_mode():
        score = float(utmos(torch.from_numpy(wave)[None].to(DEVICE), sr).item())
    assert np.isfinite(score), f"Nonfinite UTMOS score: {name}"
    cache["scores"][name] = {"sha256": digest, "utmos": score}
    mkl.atomic_json(cache_path, cache)

rows_with_utmos = [
    {**row, "utmos": cache["scores"][audio_key(row)]["utmos"]}
    for row in rows
]
mkl.atomic_json(EVAL_ROOT / "rows_with_utmos.json", rows_with_utmos)
with open(EVAL_ROOT / "rows_with_utmos.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows_with_utmos[0]))
    writer.writeheader()
    writer.writerows(rows_with_utmos)
if "utmos" in globals():
    del utmos
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# %% 3. Paired source-speaker cluster bootstrap, as in the main evaluation.
before = {r["pair_id"]: r for r in rows_with_utmos if r["variant"] == "pretrained"}
after = {r["pair_id"]: r for r in rows_with_utmos if r["variant"] == "adapted"}
assert before.keys() == after.keys() and before
assert len(before) == sum(r["variant"] == "pretrained" for r in rows_with_utmos)
assert len(after) == sum(r["variant"] == "adapted" for r in rows_with_utmos)
speakers = sorted({r["source_speaker"] for r in before.values()})
group_deltas = [
    [after[key]["utmos"] - row["utmos"] for key, row in before.items()
     if row["source_speaker"] == speaker]
    for speaker in speakers
]
sums = np.array([sum(values) for values in group_deltas])
counts = np.array([len(values) for values in group_deltas])
rng = np.random.default_rng(42)
indices = rng.integers(0, len(speakers), size=(2000, len(speakers)))
bootstrap = sums[indices].sum(1) / counts[indices].sum(1)
delta = float(sums.sum() / counts.sum())
ci = np.quantile(bootstrap, [.025, .975]).tolist()
means = {
    name: float(np.mean([r["utmos"] for r in rows_with_utmos if r["variant"] == name]))
    for name in variants
}
utmos_summary = {
    "mean_utmos": means,
    "delta_adapted_minus_pretrained": delta, "ci95": ci,
    "n_pairs": len(before), "n_unique_audio": len(audio_files),
    "bootstrap": {"cluster": "source_speaker", "clusters": len(speakers),
                  "repeats": 2000, "seed": 42},
    "protocol": UTMOS_PROTOCOL,
    "limitations": ["UTMOS is a predicted naturalness MOS, not a human listening test.",
                    "Source-speaker bootstrap does not fully model shared target dependencies."],
}
mkl.atomic_json(EVAL_ROOT / "utmos_summary.json", utmos_summary)
for name, mean in means.items():
    print(f"{name:12s} UTMOS = {mean:.4f}")
print(f"Adapted - pretrained: {delta:+.4f}; 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
print("Higher UTMOS is better. These scores are predictions, not human MOS.")

# %% 4. Optional: download a small bundle with old metrics and new UTMOS results.
bundle = EVAL_ROOT / "results_with_utmos.zip"
old_bundle = EVAL_ROOT / "results_for_review.zip"
with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
    if old_bundle.exists():
        with zipfile.ZipFile(old_bundle) as old:
            for name in old.namelist():
                z.writestr(name, old.read(name))
    for name in ["utmos_summary.json", "rows_with_utmos.json",
                 "rows_with_utmos.csv", "utmos_cache.json"]:
        z.write(EVAL_ROOT / name, name)
print(bundle)
from google.colab import files
files.download(str(bundle))
