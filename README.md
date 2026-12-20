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

## How to run

Conversion of one pair is the notebook `mkl-vc/mkl_vc_demo.ipynb`. Put the checkpoints in `mkl-vc/models/`:

```bash
mkdir -p mkl-vc/models
cp analysis/ckpts/prematch_g_02500000.pt analysis/ckpts/g_02500000.pt mkl-vc/models/
```

Open the notebook from `mkl-vc/`, run the cells, and call `run_inference(src_path, ref_path, result_path, batch_size=2)`. `batch_size` here is the MKL block width K, not a GPU batch. The demo uses the prematch generator.

Listening notebooks are in `analysis/notebooks/`. The fine-tune comparison is `analysis/experiments/hifigan_finetune_librispeech/listen_finetune.ipynb`.

To repeat the vocoder fine-tune, from `analysis/experiments/hifigan_finetune_librispeech/`:

```bash
BIN=/home/jovyan/.mlspace/envs/emb-wavlm-large/bin
MASTER_ADDR=127.0.0.1 MASTER_PORT=29511 \
  $BIN/torchrun --nproc_per_node=8 prepare_librispeech_wavlm.py \
  --subsets train-clean-100 dev-clean --verify 8

MASTER_ADDR=127.0.0.1 MASTER_PORT=29521 \
  $BIN/torchrun --nproc_per_node=8 train_hifigan_finetune.py \
  --steps 8000 --batch-size 8 --run-dir "$PWD/run"
```

`torchrun` must be the script itself, not `torchrun python ...`. `test-clean` is not used for training. Scoring WER needs an environment with `faster_whisper` and `speechbrain`; UTMOS is `score_utmos.py`. Details are in that folder's `README.md`.

Several older analysis scripts still contain the path `/workspace-SR008.nfs3/ayagolubkova/repo/voice_conversion`. On this machine replace it with the repository root before running them. The fine-tune scripts resolve the root from their own location.
