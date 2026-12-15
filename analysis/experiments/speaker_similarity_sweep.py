"""Speaker cosine vs OT strength on the 100 cross-text pairs.

The cached wavlm_sv.pth has no accompanying class. The head is an ECAPA-TDNN
on a weighted sum of WavLM layers, reconstructed from the state-dict names.
Embeddings are 256-d, cosine after L2 normalization. Audio is 16 kHz mono,
peak-normalized to 0.95, matching the UTMOS pipeline.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

ROOT = Path("/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion")
sys.path.insert(0, str(ROOT / "mkl-vc"))
sys.path.insert(0, str(ROOT / "analysis"))

from hifigan.models import Generator as HiFiGAN
from hifigan.utils import AttrDict
from methods.variance import groups as variance_groups
from mkl import apply, cov_corr
from wavlm.WavLM import WavLM, WavLMConfig

FEAT = ROOT / "analysis/results/features"
PAIRS = ROOT / "analysis/results/eval100_cross/pairs.json"
TSV = ROOT / "data/poetry_vs_analytics_100.tsv"
OUT = ROOT / "analysis/results/speaker_similarity"
SV = Path("/home/jovyan/.cache/speaker_encoder_models/wavlm_sv.pth")
WAVLM_CFG = Path(
    "/home/jovyan/.cache/s3prl/download/"
    "f2d5200177fd6a33b278b7b76b454f25cd8ee866d55c122e69fccf6c7467d37d.wavlm_large.pt"
)
HIFI = ROOT / "analysis/ckpts/g_02500000.pt"
SR = 16000
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)


class Res2(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(64, 64, 3, padding=dilation, dilation=dilation) for _ in range(7)]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(64) for _ in range(7)])

    def forward(self, x):
        parts = list(torch.chunk(x, 8, dim=1))
        y = None
        out = []
        for i, part in enumerate(parts):
            if i == 0:
                y = part
            else:
                y = F.relu(self.bns[i - 1](self.convs[i - 1](part if i == 1 else part + y)))
            out.append(y)
        return torch.cat(out, dim=1)


class SE(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(512, 128)
        self.linear2 = nn.Linear(128, 512)

    def forward(self, x):
        s = x.mean(-1)
        s = torch.sigmoid(self.linear2(F.relu(self.linear1(s))))
        return x * s.unsqueeze(-1)


class Block(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.Conv1dReluBn1 = nn.Module()
        self.Conv1dReluBn1.conv = nn.Conv1d(512, 512, 1)
        self.Conv1dReluBn1.bn = nn.BatchNorm1d(512)
        self.Res2Conv1dReluBn = Res2(dilation)
        self.Conv1dReluBn2 = nn.Module()
        self.Conv1dReluBn2.conv = nn.Conv1d(512, 512, 1)
        self.Conv1dReluBn2.bn = nn.BatchNorm1d(512)
        self.SE_Connect = SE()

    def forward(self, x):
        y = F.relu(self.Conv1dReluBn1.bn(self.Conv1dReluBn1.conv(x)))
        y = self.Res2Conv1dReluBn(y)
        y = F.relu(self.Conv1dReluBn2.bn(self.Conv1dReluBn2.conv(y)))
        return x + self.SE_Connect(y)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_weight = nn.Parameter(torch.zeros(25))
        self.layer1 = nn.Module()
        self.layer1.conv = nn.Conv1d(1024, 512, 5, padding=2)
        self.layer1.bn = nn.BatchNorm1d(512)
        self.layer2 = Block(2)
        self.layer3 = Block(3)
        self.layer4 = Block(4)
        self.conv = nn.Conv1d(1536, 1536, 1)
        self.pooling = nn.Module()
        self.pooling.linear1 = nn.Conv1d(1536, 128, 1)
        self.pooling.linear2 = nn.Conv1d(128, 1536, 1)
        self.bn = nn.BatchNorm1d(3072)
        self.linear = nn.Linear(3072, 256)

    def forward(self, layers):
        stacked = torch.stack(layers, dim=0)
        w = torch.softmax(self.feature_weight, dim=0)
        x = (stacked * w[:, None, None, None]).sum(0)
        x = x.transpose(1, 2)
        x = F.relu(self.layer1.bn(self.layer1.conv(x)))
        x2 = self.layer2(x)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x = F.relu(self.conv(torch.cat([x2, x3, x4], dim=1)))
        attn = torch.softmax(self.pooling.linear2(torch.tanh(self.pooling.linear1(x))), dim=2)
        mean = torch.sum(attn * x, dim=2)
        var = torch.sum(attn * x * x, dim=2) - mean * mean
        stats = torch.cat([mean, torch.sqrt(var.clamp_min(1e-7))], dim=1)
        return self.linear(self.bn(stats))


def load_models(device):
    blob = torch.load(SV, map_location="cpu", weights_only=False)["model"]
    cfg_blob = torch.load(WAVLM_CFG, map_location="cpu", weights_only=False)
    wavlm = WavLM(WavLMConfig(cfg_blob["cfg"]))
    front = {k[len("feature_extract.model."):]: v for k, v in blob.items() if k.startswith("feature_extract.model.")}
    missing, unexpected = wavlm.load_state_dict(front, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected wavlm keys: {unexpected[:8]}")
    head = Head()
    head_state = {k: v for k, v in blob.items() if not k.startswith("feature_extract.") and not k.startswith("loss_calculator.")}
    head.load_state_dict(head_state, strict=True)
    wavlm = wavlm.to(device).eval()
    head = head.to(device).eval()
    with open(ROOT / "mkl-vc/hifigan/config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h).to(device)
    gen.load_state_dict(torch.load(HIFI, map_location=device, weights_only=False)["generator"])
    gen.eval()
    gen.remove_weight_norm()
    return wavlm, head, gen, missing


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
def embed(wavlm, head, wav):
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    if wavlm.cfg.normalize:
        wav = F.layer_norm(wav, wav.shape)
    features = wavlm.feature_extractor(wav).transpose(1, 2)
    features = wavlm.layer_norm(features)
    if wavlm.post_extract_proj is not None:
        features = wavlm.post_extract_proj(features)
    x = features
    x = x + wavlm.encoder.pos_conv(x.transpose(1, 2)).transpose(1, 2)
    if not wavlm.encoder.layer_norm_first:
        x = wavlm.encoder.layer_norm(x)
    x = x.transpose(0, 1)
    layers = [x.transpose(0, 1)]
    pos_bias = None
    for layer in wavlm.encoder.layers:
        x, _, pos_bias = layer(x, need_weights=False, pos_bias=pos_bias)
        layers.append(x.transpose(0, 1))
    if len(layers) != 25:
        raise RuntimeError(f"expected 25 layers, got {len(layers)}")
    vec = head(layers)
    return F.normalize(vec, dim=-1).squeeze(0)


def cosine(a, b):
    return float((a * b).sum())


def cluster_ci(values_by_speaker, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    groups = list(values_by_speaker.values())
    means = []
    for _ in range(n):
        draw = rng.integers(0, len(groups), size=len(groups))
        means.append(np.concatenate([groups[i] for i in draw]).mean())
    means = np.sort(np.array(means))
    point = np.concatenate(groups).mean()
    return {"mean": float(point), "ci_low": float(means[int(0.025 * n)]), "ci_high": float(means[int(0.975 * n) - 1])}


def validate(wavlm, head, rows, device):
    by = {}
    for i, row in enumerate(rows):
        by.setdefault(row["clonned_voice_hash"], []).append(i)
    src_a = embed(wavlm, head, load_wav(rows[0]["wav1"], device))
    src_b = embed(wavlm, head, load_wav(rows[1]["wav1"], device))
    spk = next(iter(by))
    i, j = by[spk][:2]
    other = next(s for s in by if s != spk)
    same_a = embed(wavlm, head, load_wav(rows[i]["clonned_wav"], device))
    same_b = embed(wavlm, head, load_wav(rows[j]["clonned_wav"], device))
    diff = embed(wavlm, head, load_wav(rows[by[other][0]]["clonned_wav"], device))
    scores = {
        "source_vs_source": cosine(src_a, src_b),
        "target_same_speaker": cosine(same_a, same_b),
        "target_different_speaker": cosine(same_a, diff),
        "source_vs_target": cosine(src_a, same_a),
    }
    ok = all(np.isfinite(v) for v in scores.values())
    ok = ok and scores["source_vs_source"] > scores["source_vs_target"]
    ok = ok and scores["target_same_speaker"] > scores["target_different_speaker"]
    return scores, ok


def svg(summary, path):
    tgt = [summary[f"l{lam:.2f}"]["sim_target"]["mean"] for lam in LAMBDAS]
    src = [summary[f"l{lam:.2f}"]["sim_source"]["mean"] for lam in LAMBDAS]
    lo = min(tgt + src) - 0.02
    hi = max(tgt + src) + 0.02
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
        '<text x="70" y="22" fill="#1f4e79" font-size="14">sim to target</text>',
        '<text x="220" y="22" fill="#c45911" font-size="14">sim to source</text>',
    ]
    for x in LAMBDAS:
        body.append(f'<text x="{70 + 110 * (x / 0.25) - 10}" y="245" font-size="12">{x}</text>')
    body.append("</svg>")
    path.write_text("\n".join(body))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows_tsv = list(csv.DictReader(TSV.open(), delimiter="\t"))
    pairs = json.loads(PAIRS.read_text())
    wavlm, head, gen, missing = load_models(device)
    scores, ok = validate(wavlm, head, rows_tsv, device)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps({"scores": scores, "passed": ok, "wavlm_missing": len(missing)}, indent=2))
    print("validation", scores, "passed", ok, flush=True)
    if not ok:
        raise SystemExit("speaker model failed the control check")

    results = []
    for n, pair in enumerate(pairs, 1):
        tag = pair["tag"]
        src_wav = load_wav(rows_tsv[pair["src_index"]]["wav1"], device)
        ref_wav = load_wav(rows_tsv[pair["ref_index"]]["clonned_wav"], device)
        e_src = embed(wavlm, head, src_wav)
        e_ref = embed(wavlm, head, ref_wav)
        src = np.load(FEAT / f"{tag}_src.npy").astype(np.float64)
        ref = np.load(FEAT / f"{pair['ref_tag']}_ref.npy")
        _, _, std = cov_corr(src)
        mapped = apply(src.astype(np.float32), ref, variance_groups(std)).astype(np.float64)
        rec = {
            "tag": tag,
            "speaker": pair["speaker"],
            "source_vs_target": cosine(e_src, e_ref),
        }
        for lam in LAMBDAS:
            feats = (src + lam * (mapped - src)).astype(np.float32)
            with torch.inference_mode():
                wav = gen(torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)).squeeze()
            wav = wav / wav.abs().max().clamp_min(1e-8) * 0.95
            e = embed(wavlm, head, wav)
            key = f"l{lam:.2f}"
            rec[key] = {"sim_target": cosine(e, e_ref), "sim_source": cosine(e, e_src)}
        results.append(rec)
        print(f"{n}/100 {tag} tgt {rec['l0.00']['sim_target']:.3f}->{rec['l1.00']['sim_target']:.3f} src {rec['l0.00']['sim_source']:.3f}->{rec['l1.00']['sim_source']:.3f}", flush=True)
        if n % 10 == 0:
            (OUT / "rows.json").write_text(json.dumps(results))

    summary = {
        "source_vs_target": float(np.mean([r["source_vs_target"] for r in results])),
        "n_target_speakers": 4,
    }
    for lam in LAMBDAS:
        key = f"l{lam:.2f}"
        item = {}
        for metric in ("sim_target", "sim_source"):
            by = {}
            for r in results:
                by.setdefault(r["speaker"], []).append(r[key][metric])
            item[metric] = {
                "mean": float(np.mean([r[key][metric] for r in results])),
                "median": float(np.median([r[key][metric] for r in results])),
            }
            if lam != 0.0:
                delta = {}
                for r in results:
                    delta.setdefault(r["speaker"], []).append(r[key][metric] - r["l0.00"][metric])
                item[f"delta_{metric}_vs_0"] = cluster_ci(delta)
        summary[key] = item
    (OUT / "rows.json").write_text(json.dumps(results))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    svg(summary, OUT / "similarity.svg")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
