# RoboTwin VLA Training (Qwen3-VL-4B) — Setup & Run Guide

End-to-end recipe for the de-cotrained RoboTwin VLA experiment used to verify the
[gradient-checkpointing fix](gradient_checkpointing_fix.md): Qwen3-VL-4B backbone +
GR00T-style flow-matching action head, trained on the RoboTwin dataset, with full-state
checkpointing for 4h job-chaining on EOS.

## 1. What this experiment is

- **Framework**: `QwenOFT` (Qwen-VL + action head).
- **Backbone**: `Qwen3-VL-4B-Instruct` (its `hidden_size=2560` matches the action
  head `output_dim`).
- **De-cotrained**: trained with `starVLA/training/train_starvla.py` (the
  `VLATrainer`), which consumes **only** `datasets.vla_data`. The original
  `starvla_cotrain_robotwin.yaml` carried a `vlm_data` block that this trainer never
  reads — it has been dropped. (Cotraining lives in `train_starvla_cotrain.py`.)
- **Memory**: gradient checkpointing enabled via
  `framework.qwenvl.enable_gradient_checkpointing: true`.

Key files:

| File | Purpose |
|------|---------|
| `examples/Robotwin/train_files/starvla_train_robotwin.yaml` | de-cotrained training config |
| `examples/Robotwin/train_files/run_robotwin_train_nocotrain.sh` | single-node local launch (accelerate, 8 GPUs) |
| `examples/Robotwin/train_files/run_robotwin_chain_eos.sh` | EOS 4h job-chaining launch (enroot container) |
| `scripts/download_robotwin.py` | resilient HF dataset downloader |

## 2. Environment

### Option A — uv venv (bare metal / login node)

```bash
bash setup_env_uv.sh           # builds .venv (Python 3.10, torch 2.6.0+cu126, flash-attn)
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> The `.venv` is created as the building user. If another user (or a container as a
> different user) cannot execute `.venv/bin/python` ("permission denied"), it is
> because the interpreter symlinks into that user's home — rebuild the venv as
> yourself, or use the system Python for non-GPU tasks like downloads.

### Option B — enroot container (EOS compute nodes)

Image: `cuda126_base.sqsh` (CUDA 12.6, ABI-compatible with the cu126 `.venv`).
The chaining script runs training inside:

```bash
srun --container-image=/lustre/fsw/general_sa/chuanruiz/env/cuda126_base.sqsh \
     --container-mounts=/lustre:/lustre \
     bash -lc '<activate .venv; accelerate launch ...>'
```

The container's default `python` is its own miniconda (no torch), so the script
calls the `.venv` binaries directly (`${VENV}/bin/python`, `${VENV}/bin/accelerate`)
and runs a preflight `import torch, deepspeed, starVLA` that fails loudly if the env
is broken.

## 3. Download the dataset

Dataset: [`StarVLA/RoboTwin-Randomized`](https://huggingface.co/datasets/StarVLA/RoboTwin-Randomized)
— `Clean/` + `Randomized/`, 50 tasks each, 50 episodes/task (parquet + 3 camera mp4s + meta).

```bash
HF_HUB_DISABLE_XET=1 python scripts/download_robotwin.py
```

The repo has ~110k files; a single `snapshot_download` trips HF's 2500-req/5min rate
limit (HTTP 429). `scripts/download_robotwin.py` instead pulls **one task at a time**,
verifies completeness (parquet + 3× videos + meta), sleeps between tasks, retries with
backoff, and is fully resumable. `HF_HUB_DISABLE_XET=1` avoids the xet token endpoint
that triggers most 429s. Data lands in `playground/Datasets/RoboTwin/` (on `/lustre`,
so it survives across jobs).

Data mixtures (`examples/Robotwin/train_files/data_registry/data_config.py`):
- `robotwin_all` — Clean + Randomized, `action_indices=16` (matches `action_horizon: 16`).
- `robotwin_clean` — Clean only (use before Randomized finishes downloading).
- `robotwin_smoke` — 11 Clean tasks, for quick pipeline checks.

## 4. Run

### Single node (interactive / local)

```bash
bash examples/Robotwin/train_files/run_robotwin_train_nocotrain.sh
```

### EOS, chained across the 4h wall-clock limit

```bash
sbatch examples/Robotwin/train_files/run_robotwin_chain_eos.sh
```

How chaining works:
- Each job runs one ~4h segment. The trainer self-checkpoints **full state** at
  `trainer.max_runtime_seconds` (3h50m) and exits cleanly.
- `--dependency=singleton` serializes same-named jobs; the script `sbatch`s the next
  segment, which waits for the current one. The chain stops when the trainer writes
  `TRAINING_DONE` (reached `max_train_steps`).
- **Crash-loop guard**: a fast non-zero exit (`< 600 s`) is treated as a real error
  and is **not** resubmitted (prevents spamming hundreds of failing jobs).

Full-state resume (`trainer.is_resume: true`) restores model + AdamW moments + LR
scheduler + RNG + DeepSpeed ZeRO shards from
`results/Checkpoints/<run_id>/checkpoints/state_step_<N>/`, so there is no optimizer
reset between segments. A fresh run with no checkpoint starts from scratch.

### EOS gotchas baked into the script

- **Do not** set `NCCL_SOCKET_IFNAME=bond0` / `NCCL_IB_HCA=mlx5_*` — those interfaces
  don't exist on EOS and cause `ncclInternalError: Bootstrap : no socket interface
  found`. Let NCCL auto-detect.
- **Do not** request `--gres=gpu:8` — EOS allocates whole 8-GPU nodes.
- Use absolute `--output`/`--error` log paths.

### wandb

Compute nodes only mount `/lustre`, so `~/.netrc` from `wandb login` is invisible
inside the container. Configure one of:
- **Online**: put your key (from https://wandb.ai/authorize) in
  `${REPO_DIR}/.wandb_key` (git-ignored). The script exports `WANDB_API_KEY` and sets
  `WANDB_MODE=online`.
- **Offline (default fallback)**: if `.wandb_key` is absent the script sets
  `WANDB_MODE=offline`; sync later from the login node:
  `wandb sync results/Checkpoints/<run_id>/wandb/offline-run-*`.

## 5. Re-launching after a code/config fix

The chain resubmits the **copy** of the script in the run's output dir (overwritten
by `cp "$0"` on each launch). After editing the source, cancel the in-flight chain
and resubmit from source:

```bash
scancel --name=general_sa-robotwin.train -u $USER
sbatch examples/Robotwin/train_files/run_robotwin_chain_eos.sh
```

## 6. Verified

- Dataloader builds over the full 100 task-splits; per-task statistics compute.
- 8-process ZeRO-2 training steps run with `action_loss` logged; eval `mse_score`
  computed; checkpoints saved.
- GC active and reducing memory (see [gradient_checkpointing_fix.md](gradient_checkpointing_fix.md)).
- Full-state chaining validated: time-budget checkpoint → exit → resume continues at
  the same step with optimizer state intact → `TRAINING_DONE` stops the chain.
