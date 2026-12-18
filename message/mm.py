#!/usr/bin/env bash

set -e

export TARGET_COL="${1:-GAP}"
export PYTHONPATH="$PWD:$PYTHONPATH"

MAX_EPOCH="${2:-100}"
RUN_NAME="${3:-$TARGET_COL}"

HEAD_ARGS=()

if [ "$TARGET_COL" = "GAP" ]; then
    HEAD_ARGS+=(--load-pretrained-model-output-layer)
fi

fairseq-train \
    --user-dir ./graphormer \
    --user-data-dir company_dataset \
    --dataset-name company \
    --task graph_prediction \
    --criterion l1_loss \
    --arch graphormer_base \
    --num-classes 1 \
    --pretrained-model-path ./pretrained/checkpoint_best_pcqm4mv2.pt \
    "${HEAD_ARGS[@]}" \
    --encoder-layers 12 \
    --encoder-embed-dim 768 \
    --encoder-ffn-embed-dim 768 \
    --encoder-attention-heads 32 \
    --attention-dropout 0.1 \
    --act-dropout 0.1 \
    --dropout 0.0 \
    --optimizer adam \
    --adam-betas '(0.9, 0.999)' \
    --adam-eps 1e-8 \
    --clip-norm 5.0 \
    --weight-decay 1e-4 \
    --lr-scheduler fixed \
    --lr 1e-5 \
    --batch-size 16 \
    --max-epoch "$MAX_EPOCH" \
    --patience 15 \
    --num-workers 0 \
    --max-nodes 128 \
    --required-batch-size-multiple 1 \
    --train-epoch-shuffle \
    --valid-subset valid \
    --seed 42 \
    --no-epoch-checkpoints \
    --save-dir "checkpoints/$RUN_NAME"