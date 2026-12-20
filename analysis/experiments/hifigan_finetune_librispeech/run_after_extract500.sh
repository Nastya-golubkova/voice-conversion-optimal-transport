#!/bin/bash
set -euo pipefail
EXP="$(cd "$(dirname "$0")" && pwd)"
DL="/workspace-SR004.nfs3/ayagolubkova/ayagolubkova02/repo/voice_conversion/data/librispeech/_download"
LS="/workspace-SR004.nfs3/ayagolubkova/ayagolubkova02/repo/voice_conversion/data/librispeech"
LOG="$EXP/run_960h_pipeline.log"
exec >>"$LOG" 2>&1
echo "extract500 setsid $(date -Is)"
tar -xzf "$DL/train-other-500.tar.gz" -C "$LS"
echo "EXTRACT500_DONE $(date -Is) speakers $(ls "$LS/LibriSpeech/train-other-500" | wc -l)"
cd "$EXP"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29571
/home/jovyan/.mlspace/envs/emb-wavlm-large/bin/torchrun --nproc_per_node=8 prepare_librispeech_wavlm.py \
  --subsets train-clean-360 train-other-500 --align 0 --verify 8
echo "features done $(date -Is)"
export MASTER_PORT=29581
/home/jovyan/.mlspace/envs/emb-wavlm-large/bin/torchrun --nproc_per_node=8 train_hifigan_finetune.py \
  --steps 8000 --batch-size 8 --run-dir "$EXP/run_960h"
echo "training done $(date -Is)"
