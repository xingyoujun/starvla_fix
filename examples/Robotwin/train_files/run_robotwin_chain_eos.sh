#!/bin/bash
# =============================================================================
# EOS continuous-restart training via singleton job-chaining, inside an enroot
# container.
#
# Each job runs ONE ~4h segment, then the trainer self-checkpoints full state at
# trainer.max_runtime_seconds (3h50m) and exits cleanly. This script then submits
# the next segment, which (thanks to --dependency=singleton) waits for this one to
# finish before starting. The chain stops when the trainer writes TRAINING_DONE
# (reached max_train_steps).
#
# Container: training runs inside `srun --container-image=... --container-mounts=...`
# (enroot). EOS gives whole nodes (8 GPUs) — do NOT request --gres. Container args
# go on the srun line, NOT as #SBATCH directives.
#
# Usage:
#   sbatch examples/Robotwin/train_files/run_robotwin_chain_eos.sh
#
# Resume is automatic: trainer.is_resume=true loads the latest
#   results/Checkpoints/<run_id>/checkpoints/state_step_<N>/ (model + AdamW moments
#   + LR scheduler + RNG + DeepSpeed ZeRO shards). First segment starts from scratch.
# =============================================================================
#SBATCH -A general_sa
#SBATCH -p batch
#SBATCH -J general_sa-robotwin.train      # singleton chains by (name, user)
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --no-requeue                       # we chain manually; don't auto-requeue
#SBATCH --dependency=singleton             # serialize same-named jobs (the chain)
#SBATCH --output=/lustre/fsw/general_sa/chuanruiz/code/starVLA/results/Checkpoints/robotwin_qwen3_4b_gc_nocotrain/logs/%x_%j.out
#SBATCH --error=/lustre/fsw/general_sa/chuanruiz/code/starVLA/results/Checkpoints/robotwin_qwen3_4b_gc_nocotrain/logs/%x_%j.err

set -euo pipefail

###########################################################################################
# === Edit for your environment ===
REPO_DIR=/lustre/fsw/general_sa/chuanruiz/code/starVLA
VENV=${REPO_DIR}/.venv
# enroot container image (.sqsh). cuda126_base matches the .venv (torch 2.6.0+cu126).
CONTAINER_IMAGE=/lustre/fsw/general_sa/chuanruiz/env/cuda126_base.sqsh
# Bind-mounts into the container (comma-separated). /lustre holds the repo, .venv, data.
CONTAINER_MOUNTS=/lustre:/lustre
Framework_name=QwenOFT
base_vlm=playground/Pretrained_models/Qwen3-VL-4B-Instruct
config_yaml=./examples/Robotwin/train_files/starvla_train_robotwin.yaml
run_root_dir=./results/Checkpoints
# Full mix: Clean + Randomized, all 100 task-splits (action_indices=16).
data_mix=robotwin_all
run_id=robotwin_qwen3_4b_gc_nocotrain
GPUS_PER_NODE=8
# === End edit ===
###########################################################################################

cd "${REPO_DIR}"

output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}/logs"
cp "$0" "${output_dir}/" 2>/dev/null || true

# Stop the chain if training already finished.
if [ -f "${output_dir}/TRAINING_DONE" ]; then
  echo "TRAINING_DONE present in ${output_dir}; chain complete. Not submitting next segment."
  exit 0
fi

TOTAL_GPUS=${GPUS_PER_NODE}

# Everything that must run INSIDE the container goes in this command string.
# We call the .venv binaries directly (not `activate`) so it works regardless of
# the container's PATH / base conda. accelerate spawns the 8 per-GPU processes
# itself within this single srun task.
#
# NOTE: the .venv interpreter symlinks to /root/.local/share/uv/python/... which is
# OUTSIDE /lustre. It resolves because cuda126_base.sqsh carries that uv python. If a
# future image lacks it, the preflight check below fails loudly — fix by either
# rebuilding the image with the uv python, or adding it to CONTAINER_MOUNTS, e.g.:
#   CONTAINER_MOUNTS=/lustre:/lustre,/root/.local/share/uv:/root/.local/share/uv
read -r -d '' IN_CONTAINER <<EOF || true
set -euo pipefail
cd ${REPO_DIR}

# Preflight: fail fast with a clear message if the venv interpreter isn't usable.
${VENV}/bin/python -c "import torch, deepspeed; from starVLA.model.framework.base_framework import build_framework; print('[preflight] venv OK | torch', torch.__version__, '| cuda', torch.cuda.is_available())" \
  || { echo "[preflight] FATAL: .venv broken inside container (see CONTAINER_MOUNTS note in script)"; exit 42; }

# NCCL networking. Do NOT hardcode NCCL_SOCKET_IFNAME=bond0 / NCCL_IB_HCA=mlx5_*
# — those interfaces are from a different cluster and DO NOT EXIST on EOS, which
# caused "Bootstrap : no socket interface found" and an instant crash. Let NCCL
# auto-detect the interface. If auto-detect ever picks a bad one, set the correct
# EOS interface explicitly here (check with \`ip -o link\` on a compute node).
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# --- wandb (compute nodes only mount /lustre, so ~/.netrc from \`wandb login\` is
# NOT visible here). Put your key (one line, from https://wandb.ai/authorize) in
# ${REPO_DIR}/.wandb_key -> online logging. If that file is absent, fall back to
# OFFLINE mode so the run never crashes on wandb; sync later from the login node:
#   wandb sync ${output_dir}/wandb/offline-run-*
if [ -f "${REPO_DIR}/.wandb_key" ]; then
  export WANDB_API_KEY=\$(tr -d '[:space:]' < "${REPO_DIR}/.wandb_key")
  export WANDB_MODE=online
else
  echo "[wandb] ${REPO_DIR}/.wandb_key not found -> WANDB_MODE=offline"
  export WANDB_MODE=offline
fi
export WANDB_DIR=${output_dir}
export WANDB_CACHE_DIR=${REPO_DIR}/.wandb_cache

${VENV}/bin/accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes ${TOTAL_GPUS} \
  starVLA/training/train_starvla.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --datasets.vla_data.per_device_batch_size 4 \
  --datasets.vla_data.data_mix ${data_mix} \
  --trainer.is_resume True \
  --trainer.max_runtime_seconds 13800 \
  --trainer.max_train_steps 150000 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 100 \
  --trainer.eval_interval 1000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project starVLA_Robotwin \
  --wandb_entity xingyoujunzcr-tsinghua-university
EOF

seg_start=$(date +%s)
set +e
srun \
  --container-image="${CONTAINER_IMAGE}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  bash -lc "${IN_CONTAINER}"
status=$?
set -e
seg_dur=$(( $(date +%s) - seg_start ))

echo "segment exited with status=${status} after ${seg_dur}s"

# Stop if training finished.
if [ -f "${output_dir}/TRAINING_DONE" ]; then
  echo "TRAINING_DONE written; chain complete."
  exit 0
fi

# CRASH-LOOP GUARD: a fast non-zero exit means a real error (bad NCCL iface, OOM,
# data bug), NOT a wall-clock time-out. Do NOT resubmit — otherwise the chain spams
# hundreds of failing jobs. The trainer self-exits cleanly (status 0) at
# max_runtime_seconds well before the 4h SIGKILL, so a healthy segment is either
# status 0, or a long (>MIN_RUNTIME) run that got SIGKILLed at the walltime.
MIN_RUNTIME=600   # seconds
if [ ${status} -ne 0 ] && [ ${seg_dur} -lt ${MIN_RUNTIME} ]; then
  echo "FATAL: segment failed after only ${seg_dur}s (status=${status}). Treating as a real" \
       "error, NOT resubmitting. Inspect ${output_dir}/logs/. Fix, then resubmit manually."
  exit ${status}
fi

# Healthy: clean time-budget exit, or a long run cut off at the walltime -> continue.
echo "Submitting next chained segment..."
sbatch "${output_dir}/$(basename "$0")"
exit ${status}
