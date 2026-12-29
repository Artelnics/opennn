#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González
#
# Runs a program once per GPU for data-parallel training on this machine
# (opennn/core/distributed.h). Each process sees only its own GPU, writes its
# output to a log in OPENNN_DP_LOG_DIR (default: the current directory) and
# rank 0's also goes to the terminal. The script stops every process when one
# fails and returns the first non-zero exit code.
#
#   tools/launch_data_parallel.sh <gpus> <program> [arguments...]
#
# <gpus> is a number (the first n GPUs) or a comma-separated list of CUDA device
# numbers in PCI bus order, such as 0,1. OPENNN_DP_PORT picks the port the
# processes meet on (default 29500).

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <gpus> <program> [arguments...]" >&2
    exit 2
fi

gpus_argument=$1
shift

if [[ $gpus_argument =~ ^[0-9]+$ ]]; then
    gpus=()
    for ((gpu = 0; gpu < gpus_argument; ++gpu)); do gpus+=("$gpu"); done
else
    IFS=, read -r -a gpus <<< "$gpus_argument"
fi

world_size=${#gpus[@]}
if [[ $world_size -lt 1 ]]; then
    echo "$0: no GPUs given" >&2
    exit 2
fi

log_dir=${OPENNN_DP_LOG_DIR:-.}
mkdir -p "$log_dir"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_COMM_ID=127.0.0.1:${OPENNN_DP_PORT:-29500}
export OPENNN_WORLD_SIZE=$world_size

pids=()
stop_all() { kill "${pids[@]}" 2>/dev/null || true; }
trap stop_all INT TERM

for ((rank = 0; rank < world_size; ++rank)); do
    log="$log_dir/rank$rank.log"
    if [[ $rank -eq 0 ]]; then
        OPENNN_RANK=$rank CUDA_VISIBLE_DEVICES=${gpus[$rank]} "$@" > >(tee "$log") 2>&1 &
    else
        OPENNN_RANK=$rank CUDA_VISIBLE_DEVICES=${gpus[$rank]} "$@" > "$log" 2>&1 &
    fi
    pids+=($!)
done

status=0
remaining=$world_size
while [[ $remaining -gt 0 ]]; do
    code=0
    wait -n "${pids[@]}" || code=$?
    remaining=$((remaining - 1))
    if [[ $code -ne 0 && $status -eq 0 ]]; then
        status=$code
        echo "$0: a process failed with code $code; stopping the others (logs in $log_dir)" >&2
        stop_all
    fi
done

exit "$status"
