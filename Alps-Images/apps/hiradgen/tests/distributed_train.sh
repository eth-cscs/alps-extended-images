#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export RANK="${RANK:-${SLURM_PROCID:?RANK or SLURM_PROCID is required}}"
export LOCAL_RANK="${LOCAL_RANK:-${SLURM_LOCALID:?LOCAL_RANK or SLURM_LOCALID is required}}"
export WORLD_SIZE="${WORLD_SIZE:-${SLURM_NTASKS:?WORLD_SIZE or SLURM_NTASKS is required}}"
export DISTRIBUTED_INITIALIZATION_METHOD=ENV
expected_nodes=${HIRAD_DISTRIBUTED_EXPECTED_NODES:-2}
expected_world_size=${HIRAD_DISTRIBUTED_EXPECTED_WORLD_SIZE:-8}

# The container has Python, but need not contain Slurm's scontrol executable.
# Expand only the first allocated hostname, preserving zero-padded node numbers.
MASTER_ADDR=$(python - "$expected_nodes" <<'PY'
import ipaddress
import os
import re
import socket
import sys

address = os.environ.get("MASTER_ADDR")
if not address:
    nodes = os.environ.get("SLURM_JOB_NODELIST", "")
    if not nodes:
        raise SystemExit("MASTER_ADDR or allocated SLURM_JOB_NODELIST is required")
    first = re.split(r",(?![^\[]*\])", nodes, maxsplit=1)[0]
    address = re.sub(
        r"\[([^]]+)\]", lambda m: m[1].split(",")[0].split("-")[0], first
    )
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", address):
        raise SystemExit(f"Invalid first allocated hostname: {address!r}")
if int(sys.argv[1]) > 1:
    for entry in socket.getaddrinfo(address, None):
        ip = ipaddress.ip_address(entry[4][0])
        if ip.is_loopback or ip.is_unspecified:
            raise SystemExit(f"Multi-node MASTER_ADDR is not routable: {address!r}")
print(address)
PY
)
export MASTER_ADDR

if [[ -n ${HIRAD_DISTRIBUTED_WORK_DIR:-} ]]; then
    work_dir=$HIRAD_DISTRIBUTED_WORK_DIR
else
    # CSCS CI_PROJECT_DIR is the shared scratch workspace, not node-local /tmp.
    work_dir="${CI_PROJECT_DIR:?Set HIRAD_DISTRIBUTED_WORK_DIR outside CI}/.hirad-distributed-${CI_JOB_ID:?}-${SLURM_JOB_ID:?}"
fi

# Separate rendezvous ports for four fresh process groups, including on resume.
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    [[ $SLURM_JOB_ID =~ ^[0-9]+$ ]] || { echo "Invalid SLURM_JOB_ID" >&2; exit 1; }
    base_port=$((15000 + (10#$SLURM_JOB_ID % 10000) * 4))
else
    base_port=${MASTER_PORT:?MASTER_PORT is required outside Slurm}
    [[ $base_port =~ ^[0-9]+$ ]] || { echo "Invalid MASTER_PORT" >&2; exit 1; }
    # torchrun may already host its agent store on the supplied MASTER_PORT.
    base_port=$((10#$base_port + 1))
fi
((base_port >= 1024 && base_port <= 65532)) || { echo "MASTER_PORT must leave room for four ports" >&2; exit 1; }
# Each child owns its phase store instead of reusing torchrun's agent store.
export TORCHELASTIC_USE_AGENT_STORE=False

require_ofi=${HIRAD_DISTRIBUTED_REQUIRE_OFI:-1}
if [[ ${CI:-false} == true && $require_ofi != 1 ]]; then
    echo "CI requires the Alps OFI/CXI transport" >&2
    exit 1
fi
case "$require_ofi" in
    1)
        # Exact plugin name verified by the base-image environment test.
        # NCCL_NET requires this implementation: missing OFI cannot fall back to TCP.
        export NCCL_NET="AWS Libfabric"
        export FI_PROVIDER=cxi
        ;;
    0)
        [[ $expected_nodes == 1 ]] || { echo "Socket override is single-node only" >&2; exit 1; }
        export NCCL_NET=Socket
        unset FI_PROVIDER
        ;;
    *) echo "HIRAD_DISTRIBUTED_REQUIRE_OFI must be 0 or 1" >&2; exit 1 ;;
esac

# Isolate per-rank caches and Anemoi configuration from the user's home.
# Pre-create the disabled analytics config so workers cannot race to write it.
runtime_dir="$(mktemp -d "${TMPDIR:-/tmp}/hirad-training.XXXXXX")"
trap 'rm -rf "$runtime_dir"' EXIT
export HOME="$runtime_dir"
mkdir -p "$HOME/.config/anemoi"
printf '%s\n' '{"enabled": false}' > "$HOME/.config/anemoi/analytics.json"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HYDRA_FULL_ERROR=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_BLOCKING_WAIT=1

phase=0
for stage in regression diffusion; do
    for resume in 0 4; do
        export MASTER_PORT=$((base_port + phase))
        steps=4
        if ((resume)); then steps=6; fi
        python "$script_dir/distributed_train.py" \
            --work-dir "$work_dir" --stage "$stage" \
            --steps "$steps" --resume-from-steps "$resume" \
            --expected-nodes "$expected_nodes" \
            --expected-world-size "$expected_world_size"
        phase=$((phase + 1))
    done
done
