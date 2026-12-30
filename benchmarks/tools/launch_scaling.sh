#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

# Keep a long session awake where systemd allows it. Only "run" starts training.
set -eu
script=$(dirname "$(realpath "$0")")/../scaling.py
ulimit -c 0
if [[ ${1:-} == run ]] && command -v systemd-inhibit >/dev/null &&
   systemd-inhibit --what=idle:sleep --mode=block true 2>/dev/null; then
    exec systemd-inhibit --what=idle:sleep --mode=block --why="OpenNN and PyTorch benchmarks" \
        "${PYTHON:-python3}" -B -u "$script" "$@"
fi
exec "${PYTHON:-python3}" -B -u "$script" "$@"
