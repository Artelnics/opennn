#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

# Repeat the single-device Dense controls and strong scaling at batch 8192.
set -eu
runner=$(dirname "$(realpath "$0")")/../run.py
export OPENNN_BENCH_DATA="${OPENNN_BENCH_DATA:-$HOME/opennn-benchmark-data}"
export OPENNN_BENCH_SESSION="dense-control-$(date -u +%Y%m%dT%H%M%SZ)"
action=${1:-plan}
case "$action" in
    plan|run) ;;
    *) echo "Usage: $0 [plan|run]" >&2; exit 2 ;;
esac
control() {
    local cmd=("${PYTHON:-python3}" -B -u "$runner" --family dense --engines opennn
               --mode train --hidden 1024 --layers 2 --activation relu --epochs 5
               --batch 8192 --rounds 3 --warmup-rounds 1 --label "$OPENNN_BENCH_SESSION" "$@")
    if [[ $action == run ]]; then
        "${cmd[@]}"
    else
        printf '%q ' "${cmd[@]}"
        printf '\n'
    fi
}
status=0
control --device cpu --precision fp32 || status=1
for cards in 1 2; do
    control --device cuda --precision bf16 --train-data "$OPENNN_BENCH_DATA/higgs/higgs_train.csv" \
        --gpus "$cards" || status=1
done
exit "$status"
