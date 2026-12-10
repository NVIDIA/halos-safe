#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Prepare the mounted Halos SAFE checkout inside the dependency-only container.
# --dev installs only the local package metadata and entry points, avoiding dependency
#   reconciliation. Use this for SSH/debug containers with prepared dependencies.
# --sync reconciles /opt/venv with uv.lock and copies packages out of the uv cache so
#   the environment is independent of cache state. This is the default for batch jobs.
set -euo pipefail

usage="usage: setup_container_env.sh /path/to/halos-safe --dev|--sync [extra ...]
  --dev   fast editable install of Halos SAFE only; requires prepared dependencies
  --sync  full uv.lock sync with copied packages; default for batch jobs
  extra   optional dependency extras for sync; defaults to runtime"
halos_project_root="${1:?$usage}"
mode="${2:?$usage}"
extras=("${@:3}")
if (( ${#extras[@]} == 0 )); then
  extras=(runtime)
fi

export UV_PROJECT_ENVIRONMENT=/opt/venv
export VIRTUAL_ENV=/opt/venv
export PATH="/opt/venv/bin:$PATH"

cd "$halos_project_root"

case "$mode" in
  --dev)
    uv pip install --python /opt/venv/bin/python --no-deps --no-build-isolation -e .
    ;;
  --sync)
    extra_args=()
    for extra in "${extras[@]}"; do
      extra_args+=(--extra "$extra")
    done
    uv sync "${extra_args[@]}" --frozen --inexact --link-mode=copy
    ;;
  *)
    echo "$usage" >&2
    exit 2
    ;;
esac
