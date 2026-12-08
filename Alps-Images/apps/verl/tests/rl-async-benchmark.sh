#!/usr/bin/env bash
set -euo pipefail

export MODEL_NAME="Apertus-8B-Instruct-2509"
export MODEL_REPO="swiss-ai"

export PROJECT_NAME="cscs-async-grpo-gsm8k-pipeline"
export EXPERIMENT_NAME="${MODEL_NAME}-grpo-gsm8k-Async-pipeline-on-${SLURM_JOB_NUM_NODES}-nodes"
export RUN_NAME="${EXPERIMENT_NAME}-run-${SLURM_JOB_ID}"
export TRAINING_HOME=/tmp/verl-pipeline-${SLURM_JOB_ID}
export TRAINING_CONFIG=/tmp
export CHECKPOINT_HOME=/tmp/checkpoints-${SLURM_JOB_ID}

# /tmp is node-local: distribute the head's private token before releasing workers.
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN_PATH="${TRAINING_CONFIG}/ray-auth-token-${SLURM_JOB_ID}"
RAY_ADDRESS_FILE="${TRAINING_CONFIG}/ray-address-${SLURM_JOB_ID}.txt"
unset RAY_AUTH_TOKEN
trap 'rm -f -- "$RAY_AUTH_TOKEN_PATH"' EXIT

export  HOME=/workspace/verl

mkdir -p $TRAINING_HOME
cd $TRAINING_HOME
echo "Training home: $TRAINING_HOME on $(hostname) (rank $SLURM_PROCID and local rank $SLURM_LOCALID)"


if [ $SLURM_PROCID -eq 0 ]; then
    export MASTER_NODE=$(hostname)
    export MASTER_NODE_IP=$(hostname -i)
    export PORT=6382
    export RAY_ADDRESS="${MASTER_NODE_IP}:${PORT}"
    # Explicit 0600 permissions also exclude inherited directory ACL access.
    python3 - <<'PY'
import os
import secrets

fd = os.open(os.environ["RAY_AUTH_TOKEN_PATH"], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as token_file:
    print(secrets.token_hex(32), file=token_file)
PY
    sbcast --force --preserve "${RAY_AUTH_TOKEN_PATH}" "${RAY_AUTH_TOKEN_PATH}"
    # Publish the job-specific address only after every node has the token.
    echo "${RAY_ADDRESS}" > "${RAY_ADDRESS_FILE}"
    echo "Master Ray address: ${RAY_ADDRESS}"
    sbcast -f "${RAY_ADDRESS_FILE}" "${RAY_ADDRESS_FILE}"
else
   while true; do
            if [ -s "${RAY_ADDRESS_FILE}" ]; then
                break
            fi
            echo "Waiting for master address..."
            sleep 5
    done
   RAY_ADDRESS="$(< "${RAY_ADDRESS_FILE}")"
   export RAY_ADDRESS
fi



if [ $SLURM_LOCALID -eq 0 ]; then

export  ROLLOUT_NNODES=$(python3 -c "import math; print(max(1, math.ceil($SLURM_JOB_NUM_NODES * 0.25)))")
export  TRAINING_NNODES=$(( SLURM_JOB_NUM_NODES - ROLLOUT_NNODES ))

cat > "${TRAINING_CONFIG}/grpo_gsm8k.yaml" <<- EOF
defaults:
  - ppo_trainer
  - override rollout@actor_rollout_ref.rollout: rollout
  - override actor@actor_rollout_ref.actor: dp_actor
  - override data@data: legacy_data
  - _self_

# ── Required by fully_async_main ──────────────────────────────────────────────
async_training:
  staleness_threshold: 0
  trigger_parameter_sync_step: 1

  require_batches: 1
  partial_rollout: False
  use_trainer_do_validate: False

# Top-level rollout block — fully_async_main copies .nnodes/.n_gpus_per_node
# into actor_rollout_ref.rollout, so keep these in sync with the rollout block below.
rollout:
  nnodes: ${ROLLOUT_NNODES}
  n_gpus_per_node: 4
  total_rollout_steps: 504  # 2 global steps: ppo_mini_batch_size=252 * 2 steps = 504
  test_freq: 1
# ──────────────────────────────────────────────────────────────────────────────

data:
  train_files: ${TRAINING_HOME}/data/gsm8k/train.parquet
  val_files:   ${TRAINING_HOME}/data/gsm8k/test.parquet
  train_batch_size: 0    # must be 0 in fully-async mode
  gen_batch_size: 1      # must be 1 in fully-async mode
  return_raw_chat: True

actor_rollout_ref:
  hybrid_engine: False

  model:
    path: ${TRAINING_HOME}/models/${MODEL_NAME}
    override_config:
      attn_implementation: flash_attention_2
    use_shm: false

  actor:
    strategy: fsdp2
    ppo_mini_batch_size: 252 #must be divisible by (rollout.n_gpus_per_node * rollout.nnodes)
    use_rollout_log_probs: True   # required for fully-async log prob correctness
    use_dynamic_bsz: True

  rollout:
    name: sglang
    mode: async
    load_format: dummy
    n_gpus_per_node: 4
    temperature: 1.0
    n: 16 #num responses per prompt 
    tensor_model_parallel_size: 2
    gpu_memory_utilization: 0.8 #do not set too high, otherwise the rollout will OOM, need to leave a buffer for NCCL comms.
    log_prob_use_dynamic_bsz: True
    checkpoint_engine:
      backend: nccl # weight sync via NCCL broadcast

  ref:
    log_prob_use_dynamic_bsz: True

algorithm:
  adv_estimator: grpo
  kl_ctrl:
    type: adaptive
    kl_coef: 0.001
    target_kl: 0.05
    horizon: 10000
  rollout_correction:
    bypass_mode: True   # required for off-policy log prob correction

reward:
  custom_reward_function:
    path: ${TRAINING_CONFIG}/gsm8k_reward.py
    name: compute_reward

trainer:
  total_epochs: 1
  project_name: ${PROJECT_NAME}
  experiment_name: ${RUN_NAME}
  nnodes: ${TRAINING_NNODES}
  n_gpus_per_node: 4
  save_freq: 50
  default_local_dir: ${CHECKPOINT_HOME}
  logger: ["console"]

ray_kwargs:
  ray_init:
    address: "auto"

critic:
  enable: false

distillation:
  enabled: false
EOF

cat > "${TRAINING_CONFIG}/gsm8k_reward.py" <<- EOF
# gsm8k_reward.py
import re
import math
from typing import Optional


def extract_model_answer(response: str) -> Optional[str]:
    """
    Pull the content of the last <answer>...</answer> block.
    Returns None if the model did not produce the expected format.
    """
    matches = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if not matches:
        return None
    raw = matches[-1].strip().replace(",", "")
    try:
        val = float(raw)
        return str(val) if not math.isfinite(val) else (str(int(val)) if val == int(val) else str(val))
    except ValueError:
        return raw


def compute_reward(
    data_source, solution_str, ground_truth, extra_info=None, **kwargs
) -> float:
    # Truncated response (thinking opened but never closed): return 0, not a large
    # negative, to avoid extreme GRPO advantages that cause gradient spikes.
    if "<think>" in solution_str and "</think>" not in solution_str:
        return 0.0

    model_ans = extract_model_answer(solution_str)
    has_answer = "<answer>" in solution_str and "</answer>" in solution_str
    format_reward  = 0.1 if has_answer else 0.0
    outcome_reward = 1.0 if (model_ans is not None and model_ans == str(ground_truth)) else 0.0

    # Smooth length penalty starting at 350 words (~455 tokens), max -0.2 at 700 words.
    # Keeps thinking chains well below the 1024-token hard cap so truncation stays rare.
    words = len(solution_str.split())
    length_penalty = -0.2 * min(1.0, max(0.0, (words - 350) / 350))

    return outcome_reward + format_reward + length_penalty
EOF

# Download model (skip if already present)
if [ ! -d "${TRAINING_HOME}/models/${MODEL_NAME}" ]; then
    echo "Downloading ${MODEL_NAME}..."
    hf download ${MODEL_REPO}/${MODEL_NAME} --local-dir ${TRAINING_HOME}/models/${MODEL_NAME}
else
    echo "Model already present, skipping download."
fi

fi

if [ $SLURM_PROCID -eq 0 ]; then

cat > "${TRAINING_CONFIG}/prepare_gsm8k.py" <<- EOF
import re
import os
import datasets
import pandas as pd
from pathlib import Path

SYSTEM_PROMPT = """You are a precise math solver.
Solve the problem step by step, then give your final answer as a single number inside <answer>...</answer> tags.

Example:
<answer>42</answer>"""

def extract_ground_truth(solution: str) -> str:
    """Pull the number after #### from a GSM8K solution string."""
    match = re.search(r"####\s*([\d,\-\.]+)", solution)
    return match.group(1).replace(",", "").strip() if match else ""

def make_prompt(question: str) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": question},
    ]

def prepare(split: str, output_path: str):
    training_home = os.environ.get("TRAINING_HOME", ".")
    raw_path = os.path.join(training_home, "data/gsm8k_raw")

    if os.path.exists(raw_path):
        print(f"Loading {split} from local cache: {raw_path}")
        ds = datasets.load_from_disk(raw_path)[split]
    else:
        print(f"Downloading {split} from HuggingFace...")
        ds = datasets.load_dataset("openai/gsm8k", "main", split=split)

    # Use a slice large enough for 2 training steps (ppo_mini_batch_size=252 * 2 steps)
    max_rows = 512 if split == "train" else 16
    ds = ds.select(range(min(len(ds), max_rows)))

    rows = []
    skipped = 0
    for item in ds:
        gt = extract_ground_truth(item["answer"])
        if not gt:
            skipped += 1
            continue
        rows.append({
            "prompt": make_prompt(item["question"]),
            "data_source": "gsm8k",
            "reward_model": {"ground_truth": gt},
        })

    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"[{split}] Saved {len(df)} rows → {output_path} (skipped {skipped})")

if __name__ == "__main__":
    training_home = os.environ.get("TRAINING_HOME", ".")
    prepare("train", os.path.join(training_home, "data/gsm8k/train.parquet"))
    prepare("test",  os.path.join(training_home, "data/gsm8k/test.parquet"))
EOF



echo "Preparing GSM8K dataset (benchmark subset: 32 train / 16 test rows)..."
python ${TRAINING_CONFIG}/prepare_gsm8k.py


fi


cd ${HOME}


export RAY_memory_usage_threshold=0.99


# Apply Verl fixes
git remote add pr_origin https://github.com/theely/verl.git 2>/dev/null || true
# Pinned commit (branch tip of theely/verl Fix-fsdp-model-loading-on-async as of 2026-11-10).
git fetch pr_origin 9708019aba71867b506578fb5c3b35868cc01efa \
    || { echo "FATAL: could not fetch theely/verl 9708019a"; exit 1; }
git reset --hard 9708019aba71867b506578fb5c3b35868cc01efa

# Redirect all JIT/kernel caches to local tmpfs — Lustre does not support file locking
export FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer_${SLURM_JOB_ID}_${SLURM_PROCID}
mkdir -p $FLASHINFER_WORKSPACE_BASE

# Pre-warm FlashInfer JIT cache to avoid contention during training
python3 -c "
import os
import flashinfer
from flashinfer.prefill import get_batch_prefill_module
" 2>/dev/null || true

# Also disable CUDA graphs in SGLang to avoid the capture issue
export SGLANG_DISABLE_CUDA_GRAPH=1

# Disable SGlang TP memory imbalance, we need this because on some nodes FSDP takes more memory.
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0

export VERL_LOGGING_LEVEL=INFO


if [ $SLURM_PROCID -eq 0 ]; then
    # Start Ray head on rank 0
    ray start --head \
        --node-ip-address=$MASTER_NODE_IP \
        --port=$PORT \
        --num-cpus=288 \
        --num-gpus=4 \
        --disable-usage-stats

    while true; do
            alive_nodes=$(ray status | awk "/Active:/{flag=1;next}/Pending:/{flag=0}flag" | grep "node_" | wc -l)
            if ! [[ "$alive_nodes" =~ ^[0-9]+$ ]]; then
                alive_nodes=0
            fi
            if [ "$alive_nodes" -ge "$SLURM_JOB_NUM_NODES" ]; then
                break
            fi
            echo "Waiting for all nodes to join [$alive_nodes/$SLURM_JOB_NUM_NODES]"
            sleep 5
    done

    HYDRA_FULL_ERROR=1 python -m verl.experimental.fully_async_policy.fully_async_main \
        --config-path ${TRAINING_CONFIG} \
        --config-name grpo_gsm8k \
        --config-dir /workspace/verl/verl/trainer/config
    TRAINING_EXIT_CODE=$?

    # Stop Ray cleanly so worker raylets shut down gracefully instead of
    # flooding logs with GCS-unavailable errors after the head exits.
    ray stop --force 2>/dev/null || true

    exit $TRAINING_EXIT_CODE
else
    # Worker nodes join the Ray cluster
    sleep 15
    ray start \
        --address="${RAY_ADDRESS}" \
        --node-ip-address=$(hostname -i) \
        --num-cpus=288 \
        --num-gpus=4 \
        --block || true
fi