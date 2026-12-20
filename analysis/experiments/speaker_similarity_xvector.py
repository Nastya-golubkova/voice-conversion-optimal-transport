"""Speaker similarity as cosine of X-vector embeddings.

The paper defines SIM as cosine similarity between X-vector embeddings of
the generated speech and the target voice (Snyder et al., Odyssey 2018).
The encoder is the public TDNN x-vector speechbrain/spkrec-xvect-voxceleb:
24-mel filterbank, sentence mean removal, 512-d embedding, L2 normalization.
This is not the WavLM layer that MKL transforms and not the WavLM ECAPA
stored under analysis/results/speaker_similarity/.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from speechbrain.lobes.features import Fbank
from speechbrain.lobes.models.Xvector import Xvector
from speechbrain.processing.features import InputNormalization

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
sys.path.insert(0, str(ROOT / "mkl-vc"))
sys.path.insert(0, str(ROOT / "analysis"))

from hifigan.models import Generator as HiFiGAN
from hifigan.utils import AttrDict
from methods.variance import groups as variance_groups
from mkl import apply, cov_corr

FEAT = ROOT / "analysis/results/features"
PAIRS = ROOT / "analysis/results/eval100_cross/pairs.json"
TSV = ROOT / "data/poetry_vs_analytics_100.tsv"
OUT = ROOT / "analysis/results/speaker_similarity_xvector"
CKPT = ROOT / "analysis/ckpts/xvector/embedding_model.ckpt"
HIFI = ROOT / "analysis/ckpts/g_02500000.pt"
SR = 16000
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def load_xvector(device):
    fbank = Fbank(n_mels=24).to(device).eval()
    norm = InputNormalization(norm_type="sentence", std_norm=False).to(device).eval()
    model = Xvector(
        in_channels=24,
        activation=torch.nn.LeakyReLU,
        tdnn_blocks=5,
        tdnn_channels=[512, 512, 512, 512, 1500],
        tdnn_kernel_sizes=[5, 3, 3, 1, 1],
        tdnn_dilations=[1, 2, 3, 1, 1],
        lin_neurons=512,
    ).to(device).eval()
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(state, strict=True)
    return model, fbank, norm


def load_hifi(device):
    with open(ROOT / "mkl-vc/hifigan/config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    gen.load_state_dict(torch.load(HIFI, map_location=device, weights_only=False)["generator"])
    gen.eval()
    gen.remove_weight_norm()
    return gen


def load_wav(path, device):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    wav = wav.squeeze(0)
    wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
    return wav.to(device)


@torch.inference_mode()
def embed(model, fbank, norm, wav):
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    feats = norm(fbank(wav), torch.ones(wav.shape[0], device=wav.device))
    vec = model(feats).view(-1)
    return F.normalize(vec, dim=0)


def cosine(a, b):
    return float((a * b).sum())


def cluster_ci(groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    items = list(groups.values())
    means = []
    for _ in range(n):
        draw = rng.integers(0, len(items), size=len(items))
        means.append(np.concatenate([items[i] for i in draw]).mean())
    means = np.sort(np.array(means))
    return {
        "mean": float(np.concatenate(items).mean()),
        "ci_low": float(means[int(0.025 * n)]),
        "ci_high": float(means[int(0.975 * n) - 1]),
    }


def validate(model, fbank, norm, rows, device):
    by = {}
    for i, row in enumerate(rows):
        by.setdefault(row["clonned_voice_hash"], []).append(i)
    src_a = embed(model, fbank, norm, load_wav(rows[0]["wav1"], device))
    src_b = embed(model, fbank, norm, load_wav(rows[1]["wav1"], device))
    spk = next(iter(by))
    i, j = by[spk][:2]
    other = next(s for s in by if s != spk)
    same_a = embed(model, fbank, norm, load_wav(rows[i]["clonned_wav"], device))
    same_b = embed(model, fbank, norm, load_wav(rows[j]["clonned_wav"], device))
    diff = embed(model, fbank, norm, load_wav(rows[by[other][0]]["clonned_wav"], device))
    scores = {
        "source_vs_source": cosine(src_a, src_b),
        "target_same_speaker": cosine(same_a, same_b),
        "target_different_speaker": cosine(same_a, diff),
        "source_vs_target": cosine(src_a, same_a),
    }
    ok = all(np.isfinite(list(scores.values())))
    ok = ok and scores["source_vs_source"] > scores["source_vs_target"] + 0.02
    ok = ok and scores["target_same_speaker"] > scores["target_different_speaker"] + 0.02
    return scores, ok


def svg(summary, path):
    tgt = [summary[f"l{lam:.2f}"]["sim_target"]["mean"] for lam in LAMBDAS]
    src = [summary[f"l{lam:.2f}"]["sim_source"]["mean"] for lam in LAMBDAS]
    lo, hi = min(tgt + src) - 0.02, max(tgt + src) + 0.02
    def line(vals, color):
        pts = []
        for x, v in zip(LAMBDAS, vals):
            px = 70 + 110 * (x / 0.25)
            py = 40 + 180 * (hi - v) / (hi - lo)
            pts.append(f"{px:.1f},{py:.1f}")
        return f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(pts)}"/>'
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="260"><rect width="680" height="260" fill="white"/>',
        line(tgt, "#1f4e79"), line(src, "#c45911"),
        '<text x="70" y="22" fill="#1f4e79" font-size="14">x-vector cosine to target</text>',
        '<text x="300" y="22" fill="#c45911" font-size="14">x-vector cosine to source</text>',
    ]
    for x in LAMBDAS:
        body.append(f'<text x="{70 + 110 * (x / 0.25) - 10}" y="245" font-size="12">{x}</text>')
    body.append("</svg>")
    path.write_text("\n".join(body))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows_tsv = list(csv.DictReader(TSV.open(), delimiter="\t"))
    pairs = json.loads(PAIRS.read_text())
    model, fbank, norm = load_xvector(device)
    scores, ok = validate(model, fbank, norm, rows_tsv, device)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps({
        "model": "speechbrain/spkrec-xvect-voxceleb",
        "embedding": "512-d TDNN x-vector, L2-normalized, no global-mean subtraction",
        "scores": scores,
        "passed": ok,
    }, indent=2))
    print("validation", scores, "passed", ok, flush=True)
    if not ok:
        raise SystemExit("x-vector failed the control check")
    gen = load_hifi(device)
    results = []
    for n, pair in enumerate(pairs, 1):
        tag = pair["tag"]
        e_src = embed(model, fbank, norm, load_wav(rows_tsv[pair["src_index"]]["wav1"], device))
        e_ref = embed(model, fbank, norm, load_wav(rows_tsv[pair["ref_index"]]["clonned_wav"], device))
        src = np.load(FEAT / f"{tag}_src.npy").astype(np.float64)
        ref = np.load(FEAT / f"{pair['ref_tag']}_ref.npy")
        _, _, std = cov_corr(src)
        mapped = apply(src.astype(np.float32), ref, variance_groups(std)).astype(np.float64)
        rec = {"tag": tag, "speaker": pair["speaker"], "source_vs_target": cosine(e_src, e_ref)}
        for lam in LAMBDAS:
            feats = (src + lam * (mapped - src)).astype(np.float32)
            with torch.inference_mode():
                wav = gen(torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)).squeeze()
            wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
            e = embed(model, fbank, norm, wav)
            rec[f"l{lam:.2f}"] = {"sim_target": cosine(e, e_ref), "sim_source": cosine(e, e_src)}
        results.append(rec)
        print(f"{n}/100 {tag} tgt {rec['l0.00']['sim_target']:.3f}->{rec['l1.00']['sim_target']:.3f}", flush=True)
        if n % 10 == 0:
            (OUT / "rows.json").write_text(json.dumps(results))
    summary = {"source_vs_target": float(np.mean([r["source_vs_target"] for r in results])), "n_target_speakers": 4}
    for lam in LAMBDAS:
        key = f"l{lam:.2f}"
        item = {}
        for metric in ("sim_target", "sim_source"):
            vals = [r[key][metric] for r in results]
            item[metric] = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}
            if lam != 0.0:
                groups = {}
                for r in results:
                    groups.setdefault(r["speaker"], []).append(r[key][metric] - r["l0.00"][metric])
                item[f"delta_{metric}_vs_0"] = cluster_ci(groups)
        summary[key] = item
    (OUT / "rows.json").write_text(json.dumps(results))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    svg(summary, OUT / "similarity.svg")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
