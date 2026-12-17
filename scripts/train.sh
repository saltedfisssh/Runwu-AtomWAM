#!/usr/bin/env bash
set -euo pipefail

# Standalone multi-node distributed WAM training launcher for Runwu-AtomWAM.
#
# Default configuration: 4 nodes x 8 GPUs (32 GPUs total, FSDP2), 100,000 steps.
#
# Usage:
#   RUNWU_DATA_DIR=/path/to/processed_data \
#   RUNWU_OUTPUT_DIR=/path/to/output_ckpt \
#   RUNWU_WEIGHTS_DIR=/path/to/weights \
#   RUNWU_NNODES=4 RUNWU_NODE_RANK=0 RUNWU_MASTER_ADDR=<master_ip> \
#     bash scripts/train.sh [extra train_wam args...]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${RUNWU_PYTHON:-python3}"
EXTRA_PYTHONPATH="${REPO_ROOT}"
if [[ -n "${XPOLICYLAB_ROOT:-}" ]]; then
    EXTRA_PYTHONPATH="${EXTRA_PYTHONPATH}:${XPOLICYLAB_ROOT}:$(cd "${XPOLICYLAB_ROOT}/.." && pwd)"
fi
export PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    exec "${PYTHON_BIN}" -m runwu_atomwam.train_wam --help
fi

DATA_DIR="${RUNWU_DATA_DIR:?Set RUNWU_DATA_DIR to the processed dataset directory (containing wam_index.pt & dataset_stats.json)}"
OUTPUT_DIR="${RUNWU_OUTPUT_DIR:?Set RUNWU_OUTPUT_DIR to the checkpoint output directory}"
WEIGHTS_DIR="${RUNWU_WEIGHTS_DIR:-${REPO_ROOT}/weights}"

NNODES="${RUNWU_NNODES:-4}"
NODE_RANK="${RUNWU_NODE_RANK:-0}"
NPROC_PER_NODE="${RUNWU_NPROC_PER_NODE:-8}"
MASTER_ADDR="${RUNWU_MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${RUNWU_MASTER_PORT:-29500}"

QWEN_PATH="${RUNWU_QWEN_VL_PATH:-${WEIGHTS_DIR}/Qwen3-VL-4B-Instruct}"
VAE_PATH="${RUNWU_VAE_PATH:-${WEIGHTS_DIR}/FLUX.2-klein-base-4B/vae}"
INIT_CKPT="${RUNWU_INIT_WAM_CHECKPOINT:-${WEIGHTS_DIR}/wam}"

wam_args=(
    --index "${DATA_DIR}/wam_index.pt"
    --dataset-stats "${DATA_DIR}/dataset_stats.json"
    --output-dir "${OUTPUT_DIR}"
    --qwen-path "${QWEN_PATH}"
    --vae-path "${VAE_PATH}"
    --steps "${RUNWU_WAM_STEPS:-100000}"
    --local-batch "${RUNWU_WAM_LOCAL_BATCH:-4}"
    --grad-accum "${RUNWU_WAM_GRAD_ACCUM:-2}"
    --lr "${RUNWU_WAM_LR:-2e-5}"
    --num-workers "${RUNWU_NUM_WORKERS:-4}"
    --seed "${RUNWU_SEED:-0}"
)

if [[ -n "${RUNWU_DIT_PATH:-}" ]]; then
    wam_args+=(--dit-path "${RUNWU_DIT_PATH}")
elif [[ -d "${INIT_CKPT}" ]]; then
    wam_args+=(--init-checkpoint "${INIT_CKPT}")
fi

if [[ "${RUNWU_ENABLE_VISUAL_AUG:-0}" == "1" ]]; then
    wam_args+=(--enable-visual-aug)
fi

exec "${PYTHON_BIN}" -m torch.distributed.run \
    --nnodes="${NNODES}" \
    --node_rank="${NODE_RANK}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    -m runwu_atomwam.train_wam "${wam_args[@]}" "$@"
