# WavLM HiFi-GAN fine-tune on LibriSpeech

Ordinary generator `analysis/ckpts/g_02500000.pt`, config `mkl-vc/hifigan/config_v1_wavlm.json`. Inference code and the original checkpoints are not modified. Findings before training are in `NOTES.md`.

Python: `/home/jovyan/.mlspace/envs/emb-wavlm-large/bin/python`

## 1. Features

From this directory:

```bash
PY=/home/jovyan/.mlspace/envs/emb-wavlm-large/bin/python
# alignment plus a 32-utterance smoke cache
$PY prepare_librispeech_wavlm.py --subsets dev-clean --limit 32 --align 4 --verify 4

# full train-clean-100 and dev-clean, 8 GPUs
MASTER_ADDR=127.0.0.1 MASTER_PORT=29511 \
/home/jovyan/.mlspace/envs/emb-wavlm-large/bin/torchrun --nproc_per_node=8 \
  prepare_librispeech_wavlm.py --subsets train-clean-100 dev-clean --verify 8
```

`test-clean` is refused by the preparer. Cached features are checked against a fresh `extract_features` call.

## 2. Pilot, then the 8-GPU run

```bash
PY=/home/jovyan/.mlspace/envs/emb-wavlm-large/bin/python
MASTER_ADDR=127.0.0.1 MASTER_PORT=29521 \
/home/jovyan/.mlspace/envs/emb-wavlm-large/bin/torchrun --nproc_per_node=8 \
  train_hifigan_finetune.py --steps 300 --batch-size 8 --run-dir "$PWD/run_pilot"

bash launch_8gpu.sh
```

Losses must stay finite. Rank 0 writes `run/validation/step_0000000` (baseline audio) and later fine-tuned samples. Discriminators start from scratch; see `run/checkpoint_load.json`.

## 3. Evaluation

```bash
$PY evaluate_hifigan_finetune.py --finetuned run/g_0008000.pt
```

Raw reconstruction is a fixed spread of `test-clean`. MKL uses `analysis/results/librispeech_1k/pairs.json`, the cached features there, and the variance-group mapping from the 1000-pair script. The summary is `evaluation/summary.json`.

## Reading the result

- Both raw reconstruction and MKL quality improve: vocoder fit to WavLM features was part of the bottleneck.
- Raw reconstruction improves and MKL does not: the remaining error is in the transformed MKL features. This run does not teach target-speaker conversion; the targets are the original LibriSpeech waveforms.
