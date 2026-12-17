#!/usr/bin/env bash
set -euo pipefail

# Standalone evaluation launcher delegating to the XPolicyLab Runwu_AtomWAM adapter.
#
# Usage:
#   XPOLICYLAB_ROOT=/path/to/RoboDojo/XPolicyLab \
#     bash scripts/eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
#       <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

XPL_ROOT="${XPOLICYLAB_ROOT:?Set XPOLICYLAB_ROOT to your XPolicyLab checkout directory}"
ADAPTER_EVAL="${XPL_ROOT}/policy/Runwu_AtomWAM/eval.sh"

if [[ ! -x "${ADAPTER_EVAL}" ]]; then
    echo "[Runwu-AtomWAM] ERROR: missing executable adapter eval script at ${ADAPTER_EVAL}" >&2
    exit 1
fi

export RUNWU_ATOMWAM_REPO="${REPO_ROOT}"
exec bash "${ADAPTER_EVAL}" "$@"
