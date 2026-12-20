# Voice conversion: MKL and follow-up experiments

The conversion code is `mkl-vc/`. Everything measured after that lives in `analysis/`.

## Layout

| Path | What is there |
|---|---|
| `mkl-vc/` | MKL-VC inference: WavLM features, HiFi-GAN, the original demo. |
| `analysis/methods/` | Feature-grouping maps: variance K=2, correlation pairs, fixed and adaptive blocks, `hybrid_w16`, Sinkhorn. |
| `analysis/mkl.py` | Gaussian OT used by the grouping experiments. |
| `analysis/experiments/` | One script per experiment. The LibriSpeech HiFi-GAN fine-tune is the folder `hifigan_finetune_librispeech/`. |
| `analysis/results/` | Saved pairs, metrics, and a few listening wavs. One subdirectory per experiment. |
| `analysis/reports/` | Written notes for the later stages. The overview is `analysis/REPORT.md`. |
| `analysis/notebooks/` | Listening notebooks. |
| `analysis/ckpts/` | Original HiFi-GAN checkpoints and the x-vector model. These files are not overwritten by the fine-tune. |
| `data/` | Poetry samples used by the 100-pair runs. LibriSpeech is downloaded locally and is not stored in git. |

## Experiments

- `eval_100_cross.py` — 100 poetry pairs, different texts.
- `eval_librispeech_1k.py` — variance K=2 on 1000 LibriSpeech pairs.
- `eval_librispeech_methods.py` — the other groupings on the same 1000 pairs.
- `ot_strength_sweep.py` — partial map `X + λ(T(X) − X)`.
- `speaker_similarity_xvector.py` — x-vector similarity.
- `hifigan_finetune_librispeech/` — fine-tune of the ordinary generator on raw WavLM features. The 100-hour and 960-hour runs, metrics, and listening pairs are described in that folder's `README.md`.

Feature caches, discriminator states, and LibriSpeech audio stay on disk and are ignored by git. The two generator checkpoints kept from the fine-tune are `run/g_0004501.pt` (100 hours) and `run_960h/g_0007001.pt` (960 hours).
