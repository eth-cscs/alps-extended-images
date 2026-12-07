#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cd -- "$scratch"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HYDRA_FULL_ERROR=1

# This smoke test is single-process, including when launched inside Slurm or MPI.
export DISTRIBUTED_INITIALIZATION_METHOD=ENV
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29500

# Compose through the installed consumer entry points, without executing data loading
# or resolving the upstream private dataset/checkpoint paths.
python -m hirad.training.train --config-name=training_era_real_regression --cfg job > training.yaml
python -m hirad.inference.generate --config-name=generate_era_real --cfg job > generation.yaml
python "$script_dir/smoke.py"
python "$script_dir/data_smoke.py"
