#!/bin/bash
# Wait for the extra LibriSpeech archives, extract WavLM features, then fine-tune.
set -euo pipefail
EXP="$(cd "$(dirname "$0")" && pwd)"
DL="/workspace-SR004.nfs3/ayagolubkova/ayagolubkova02/repo/voice_conversion/data/librispeech/_download"
PY=/home/jovyan/.mlspace/envs/emb-wavlm-large/bin
LOG="$EXP/run_960h_pipeline.log"
exec >>"$LOG" 2>&1
echo "pipeline start $(date -Is)"

wait_wget() {
  local name="$1"
  while pgrep -f "wget .*${name}.tar.gz" >/dev/null; do
    ls -lh "$DL/${name}.tar.gz" || true
    sleep 60
  done
  echo "$name wget finished $(date -Is)"
  if ! gzip -t "$DL/${name}.tar.gz"; then
    echo "$name gzip failed, full redownload $(date -Is)"
    wget -O "$DL/${name}.tar.gz.redownload" "https://www.openslr.org/resources/12/${name}.tar.gz"
    gzip -t "$DL/${name}.tar.gz.redownload"
    mv "$DL/${name}.tar.gz.redownload" "$DL/${name}.tar.gz"
  fi
  echo "$name gzip ok"
}

wait_wget train-clean-360
wait_wget train-other-500

cd "$EXP"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29571
"$PY/torchrun" --nproc_per_node=8 prepare_librispeech_wavlm.py \
  --subsets train-clean-360 train-other-500 \
  --align 0 --verify 8
echo "features done $(date -Is)"

export MASTER_PORT=29581
"$PY/torchrun" --nproc_per_node=8 train_hifigan_finetune.py \
  --steps 8000 \
  --batch-size 8 \
  --run-dir "$EXP/run_960h"
echo "training done $(date -Is)"
