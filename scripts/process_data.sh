#!/usr/bin/env bash
set -euo pipefail

# Standalone RoboDojo HDF5 data processing entrypoint for Runwu-AtomWAM.
#
# Usage:
#   bash scripts/process_data.sh --input-dir <raw_dir> --output-dir <out_dir> [extra args...]
#   bash scripts/process_data.sh --raw-root <root> --bench-name RoboDojo --output-dir <out_dir>

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${RUNWU_PYTHON:-python3}"
EXTRA_PYTHONPATH="${REPO_ROOT}"
if [[ -n "${XPOLICYLAB_ROOT:-}" ]]; then
    EXTRA_PYTHONPATH="${EXTRA_PYTHONPATH}:${XPOLICYLAB_ROOT}:$(cd "${XPOLICYLAB_ROOT}/.." && pwd)"
fi
export PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON_BIN}" -m runwu_atomwam.data_processing "$@"
