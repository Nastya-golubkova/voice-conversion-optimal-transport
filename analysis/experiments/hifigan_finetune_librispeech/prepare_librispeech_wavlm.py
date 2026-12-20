#!/usr/bin/env python3
"""Precompute frozen WavLM layer-6 features for LibriSpeech fine-tuning.

Uses the same load and extract_features call as mkl-vc/matcher.py.
Writes resumable shards plus a manifest. Does not touch test-clean.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tarfile
import urllib.request
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from common import (
    CACHE,
    HOP,
    LIBRISPEECH,
    ROOT,
    conv_feature_length,
    extract_wavlm,
    load_generator,
    load_waveform,
    load_wavlm,
)

URLS = {
    "dev-clean": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "train-clean-100": "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
    "train-clean-360": "https://www.openslr.org/resources/12/train-clean-360.tar.gz",
    "train-other-500": "https://www.openslr.org/resources/12/train-other-500.tar.gz",
}
DOWNLOAD_DIR = ROOT / "data/librispeech/_download"


def ensure_subset(name: str) -> Path:
    dest = LIBRISPEECH / name
    if dest.is_dir() and any(dest.rglob("*.flac")):
        return dest
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    archive = DOWNLOAD_DIR / f"{name}.tar.gz"
    if not archive.exists() or archive.stat().st_size < 1_000_000:
        print(f"downloading {name}", flush=True)
        urllib.request.urlretrieve(URLS[name], archive)
    print(f"extracting {archive}", flush=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(LIBRISPEECH.parent)
    return dest


def index_subset(name: str) -> list[dict]:
    rows = []
    root = ensure_subset(name)
    texts = {}
    for trans in root.glob("*/*/*.trans.txt"):
        for line in trans.read_text().splitlines():
            utt, _, text = line.partition(" ")
            texts[utt] = text
    for flac in sorted(root.glob("*/*/*.flac")):
        utt = flac.stem
        speaker = flac.parts[-3]
        rows.append({
            "utt": utt,
            "speaker": speaker,
            "subset": name,
            "path": str(flac),
            "text": texts.get(utt, ""),
        })
    return rows


def done_utts(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    return {json.loads(line)["utt"] for line in manifest.read_text().splitlines() if line.strip()}


def align_report(model, gen, rows: list[dict], device, n: int, out: Path) -> None:
    report = []
    for row in rows[:n]:
        wav = load_waveform(row["path"])
        feat = extract_wavlm(model, wav.to(device))
        expected = conv_feature_length(wav.shape[-1])
        with torch.inference_mode():
            audio = gen(feat[None].to(device))
        tail = wav.shape[-1] - feat.shape[0] * HOP
        item = {
            "utt": row["utt"],
            "samples": int(wav.shape[-1]),
            "frames": int(feat.shape[0]),
            "conv_frames": int(expected),
            "generator_samples": int(audio.shape[-1]),
            "tail_samples": int(tail),
            "feature_dim": int(feat.shape[-1]),
            "frames_match_conv": int(feat.shape[0]) == expected,
            "audio_match_hop": int(audio.shape[-1]) == feat.shape[0] * HOP,
            "tail_is_conv_remainder": 0 <= tail <= HOP,
        }
        report.append(item)
        print(json.dumps(item), flush=True)
        if not (item["frames_match_conv"] and item["audio_match_hop"] and item["tail_is_conv_remainder"]):
            out.write_text(json.dumps(report, indent=2))
            raise SystemExit("alignment check failed; not writing a training cache")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))


def verify_shards(model, rows: list[dict], device, n: int) -> None:
    by_utt = {r["utt"]: r for r in rows}
    manifest = CACHE / "manifest.jsonl"
    cached = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    random.seed(0)
    sample = random.sample(cached, min(n, len(cached)))
    max_err = 0.0
    for rec in sample:
        blob = torch.load(CACHE / rec["shard"], map_location="cpu", weights_only=False)
        saved = blob[rec["utt"]]["feat"].float()
        fresh = extract_wavlm(model, load_waveform(by_utt[rec["utt"]]["path"]).to(device))
        err = (saved - fresh).abs().max().item()
        max_err = max(max_err, err)
        print(f"verify {rec['utt']} max_abs {err:.3e}", flush=True)
        if err > 1e-4:
            raise SystemExit(f"cached features differ from inference extraction: {err}")
    print(f"verify_ok max_abs {max_err:.3e}", flush=True)


def extract(rows: list[dict], device: torch.device, shard_size: int, limit: int | None) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = CACHE / "manifest.jsonl"
    finished = done_utts(manifest)
    todo = [r for r in rows if r["utt"] not in finished]
    if limit is not None:
        todo = todo[:limit]
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    todo = todo[rank::world]
    print(f"rank {rank}/{world} extracting {len(todo)}", flush=True)
    model = load_wavlm(device)
    local_manifest = CACHE / f"manifest.rank{rank}.jsonl"
    bucket = {}
    shard_index = 0
    while (CACHE / f"shard-{rank:02d}-{shard_index:05d}.pt").exists():
        shard_index += 1

    def flush():
        nonlocal bucket, shard_index
        if not bucket:
            return
        name = f"shard-{rank:02d}-{shard_index:05d}.pt"
        path = CACHE / name
        torch.save(bucket, path)
        with local_manifest.open("a") as f:
            for utt, payload in bucket.items():
                rec = {
                    "utt": utt,
                    "speaker": payload["speaker"],
                    "subset": payload["subset"],
                    "path": payload["path"],
                    "text": payload["text"],
                    "shard": name,
                    "n_frames": int(payload["feat"].shape[0]),
                    "n_samples": int(payload["wav"].shape[-1]),
                    "feature_dim": int(payload["feat"].shape[-1]),
                    "hop": HOP,
                    "dtype": "float32",
                }
                f.write(json.dumps(rec) + "\n")
        print(f"rank {rank} wrote {name} ({len(bucket)})", flush=True)
        bucket = {}
        shard_index += 1

    for i, row in enumerate(todo, 1):
        wav = load_waveform(row["path"])
        feat = extract_wavlm(model, wav.to(device))
        usable = feat.shape[0] * HOP
        if usable < 22 * HOP or feat.shape[-1] != 1024:
            print(f"skip {row['utt']} frames {feat.shape[0]}", flush=True)
            continue
        bucket[row["utt"]] = {
            "feat": feat,
            "wav": wav[:, :usable].contiguous(),
            "speaker": row["speaker"],
            "subset": row["subset"],
            "path": row["path"],
            "text": row["text"],
        }
        if len(bucket) >= shard_size:
            flush()
        if i % 20 == 0 or i == len(todo):
            print(f"rank {rank} {i}/{len(todo)}", flush=True)
    flush()
    if world > 1:
        dist.barrier()
    if rank == 0:
        with manifest.open("a") as out:
            for part in sorted(CACHE.glob("manifest.rank*.jsonl")):
                out.write(part.read_text())
                part.unlink()
        n = sum(1 for line in manifest.read_text().splitlines() if line.strip())
        print(f"manifest {n} utterances", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsets", nargs="+", default=["train-clean-100", "dev-clean"])
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--align", type=int, default=4)
    parser.add_argument("--verify", type=int, default=0)
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=6))
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")

    rows = []
    if rank == 0:
        for name in args.subsets:
            if name == "test-clean":
                raise SystemExit("test-clean is reserved for final evaluation")
            rows.extend(index_subset(name))
        (CACHE).mkdir(parents=True, exist_ok=True)
        torch.save(rows, CACHE / "_index.pt")
    if world > 1:
        dist.barrier()
    rows = torch.load(CACHE / "_index.pt", weights_only=False)

    if args.align and rank == 0:
        model = load_wavlm(device)
        gen = load_generator(ROOT / "analysis/ckpts/g_02500000.pt", device)
        align_report(model, gen, rows, device, args.align, CACHE / "alignment.json")
        del model, gen
        torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()
    if (CACHE / "alignment.json").exists():
        bad = [x for x in json.loads((CACHE / "alignment.json").read_text()) if not x["audio_match_hop"]]
        if bad:
            raise SystemExit("alignment.json reports a mismatch")

    if not args.skip_extract:
        extract(rows, device, args.shard_size, args.limit)
    if args.verify and rank == 0:
        model = load_wavlm(device)
        verify_shards(model, rows, device, args.verify)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
