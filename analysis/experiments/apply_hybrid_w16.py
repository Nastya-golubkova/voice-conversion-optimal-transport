"""Apply hybrid_w16 to cached WavLM features using the existing Gaussian OT.

Example, from the repository root:
    python analysis/experiments/apply_hybrid_w16.py --source source.npy \
        --reference reference.npy --output converted.npy

This command converts features only. Audio synthesis uses the same HiFi-GAN
as the original pipeline. See analysis/results/hybrid_w16/README.md for the
completed LibriSpeech comparison and its executable Colab notebook.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkl import apply, cov_corr
from methods.hybrid_w16 import groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.output.suffix != ".npy":
        parser.error("--output must end in .npy")
    source = np.load(args.source, allow_pickle=False)
    reference = np.load(args.reference, allow_pickle=False)
    if (source.ndim != 2 or reference.ndim != 2
            or min(len(source), len(reference)) < 3
            or source.shape[1] != reference.shape[1]
            or not np.isfinite(source).all() or not np.isfinite(reference).all()):
        parser.error("Expected finite (frames, dimensions) arrays with equal dimensions and >= 3 frames")
    # Float64 statistics match the recorded Colab implementation. Preserve the
    # original feature dtype when applying OT, as in the original experiment.
    _, corr, std = cov_corr(source.astype(np.float64))
    pairing = groups(corr, std, window_size=args.window_size)
    converted = apply(source, reference, pairing)
    if not np.isfinite(converted).all():
        raise FloatingPointError("Gaussian OT returned non-finite features")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, converted)
    pairing_path = args.output.with_suffix(".pairs.npy")
    np.save(pairing_path, np.asarray(pairing, dtype=np.int64))
    print(f"Converted {len(source)} frames; saved {len(pairing)} pairs to {pairing_path}")


if __name__ == "__main__":
    main()
