#!/bin/bash
# Full fine-tune on 8 A100s. Run the pilot first; see README.md.
set -euo pipefail
cd "$(dirname "$0")"
PY=/home/jovyan/.mlspace/envs/emb-wavlm-large/bin
export PYTHONPATH="$(cd ../../.. && pwd)/mkl-vc:${PYTHONPATH:-}"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-29521}"
"$PY/torchrun" --nproc_per_node=8 train_hifigan_finetune.py \
  --steps 8000 \
  --batch-size 8 \
  --run-dir "$(pwd)/run"
