#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ADAPTER_DIR="${REPO_ROOT}/xpolicylab_adapter/policy/Runwu_AtomWAM"
PKG_DIR="${REPO_ROOT}/runwu_atomwam"

FAIL=0
pass() { echo "[PASS] $*"; }
fail() { echo "[FAIL] $*" >&2; FAIL=1; }

echo "=== Runwu-AtomWAM Full PR Compliance Verification ==="
echo "Repo:    ${REPO_ROOT}"
echo "Adapter: ${ADAPTER_DIR}"

# 1. All 12 XPolicyLab CONTRIBUTING.md full-adapter files (including process_data.sh, train.sh, download_checkpoint.sh)
REQUIRED_FILES=(
    "README.md"
    "__init__.py"
    "install.sh"
    "download_checkpoint.sh"
    "process_data.sh"
    "train.sh"
    "eval.sh"
    "setup_eval_policy_server.sh"
    "setup_eval_env_client.sh"
    "deploy.yml"
    "deploy.py"
    "model.py"
)
missing_files=0
for f in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "${ADAPTER_DIR}/${f}" ]]; then
        fail "Missing required adapter file: ${f}"
        missing_files=1
    fi
done
for exe in \
    "${ADAPTER_DIR}/process_data.sh" \
    "${ADAPTER_DIR}/train.sh" \
    "${ADAPTER_DIR}/download_checkpoint.sh" \
    "${REPO_ROOT}/download_checkpoints.sh"; do
    if [[ ! -x "${exe}" ]]; then
        fail "Script must be executable: ${exe}"
        missing_files=1
    fi
done
if (( missing_files == 0 )); then
    pass "All ${#REQUIRED_FILES[@]} required XPolicyLab full-adapter files exist (process_data.sh, train.sh, download scripts executable)"
fi

# 2. Required deploy.yml keys & policy_name matching directory
missing_keys=0
for k in policy_name protocol host port bench_name task_name env_cfg_type seed action_type eval_batch; do
    if ! grep -q "^${k}:" "${ADAPTER_DIR}/deploy.yml"; then
        fail "Missing required deploy.yml key: ${k}"
        missing_keys=1
    fi
done
if ! grep -Eq '^policy_name:[[:space:]]*Runwu_AtomWAM([[:space:]]|$)' "${ADAPTER_DIR}/deploy.yml"; then
    fail "deploy.yml policy_name does not match Runwu_AtomWAM"
    missing_keys=1
fi
if ! grep -Eq '^protocol:[[:space:]]*ws([[:space:]]|$)' "${ADAPTER_DIR}/deploy.yml"; then
    fail "deploy.yml protocol must be ws"
    missing_keys=1
fi
if (( missing_keys == 0 )); then
    pass "deploy.yml contains all required keys with policy_name=Runwu_AtomWAM and protocol=ws"
fi

# 3. Verify train.sh delegates action-dim lookup to XPolicyLab utils/get_action_dim.sh
if grep -q 'get_action_dim\.sh' "${ADAPTER_DIR}/train.sh"; then
    pass "train.sh resolves action_dim via utils/get_action_dim.sh"
else
    fail "train.sh must call utils/get_action_dim.sh"
fi

# 4. Shell syntax checks (bash -n)
sh_err=0
while IFS= read -r -d '' sh_file; do
    if ! bash -n "${sh_file}"; then
        fail "bash -n failed: ${sh_file}"
        sh_err=1
    fi
done < <(find "${REPO_ROOT}" -maxdepth 4 -path "${REPO_ROOT}/_staging_test" -prune -o -name "*.sh" -print0)
if (( sh_err == 0 )); then
    pass "bash -n passed for all shell scripts"
fi

# 5. Python syntax checks (py_compile into temp dir so repo stays clean)
py_files=()
while IFS= read -r -d '' py_file; do
    py_files+=("${py_file}")
done < <(find "${PKG_DIR}" "${ADAPTER_DIR}" -name "*.py" -print0)
PYCACHE_TMP="$(mktemp -d)"
trap 'rm -rf "${PYCACHE_TMP}"' EXIT
if PYTHONPYCACHEPREFIX="${PYCACHE_TMP}" python3 -m py_compile "${py_files[@]}"; then
    pass "py_compile passed for all ${#py_files[@]} Python files"
else
    fail "py_compile failed"
fi

# 6. XPolicyLab image decode/encode/channel-swap compliance across adapter AND offline WAM training/data modules
DISALLOWED_IMG_RE='cv2\.imdecode|np\.frombuffer|Image\.open|cv2\.imencode|COLOR_BGR2RGB|COLOR_RGB2BGR|\.\.\., ::-1|:, :, ::-1'
OFFLINE_TRAIN_FILES=(
    "${PKG_DIR}/data_processing.py"
    "${PKG_DIR}/train_wam.py"
)
if [[ -e "${PKG_DIR}/train_planner.py" ]]; then
    fail "train_planner.py should not be present in the released package"
fi
if grep -rnE --exclude-dir=__pycache__ "${DISALLOWED_IMG_RE}" "${ADAPTER_DIR}/" "${OFFLINE_TRAIN_FILES[@]}"; then
    fail "Disallowed image decode/encode/channel-swap pattern found inside adapter or post-training modules"
else
    pass "Zero disallowed decode/encode/channel-swap patterns in adapter and offline WAM post-training modules"
fi

# Confirm offline post-training/data modules exclusively import decode_image_bit
missing_decode=0
for tf in "${OFFLINE_TRAIN_FILES[@]}"; do
    if ! grep -q 'decode_image_bit' "${tf}"; then
        fail "Missing decode_image_bit usage in ${tf}"
        missing_decode=1
    fi
done
if (( missing_decode == 0 )); then
    pass "All offline WAM data/training modules read HDF5 images via XPolicyLab decode_image_bit"
fi

# Audit runtime inference modules: zero cv2.imdecode / np.frombuffer / cv2.imencode / cv2 COLOR_* anywhere in package
if grep -rnE --exclude-dir=__pycache__ 'cv2\.imdecode|np\.frombuffer|cv2\.imencode|COLOR_BGR2RGB|COLOR_RGB2BGR' "${PKG_DIR}/"; then
    fail "Disallowed OpenCV/buffer decode or channel conversion found in runwu_atomwam package"
else
    pass "Zero cv2.imdecode / np.frombuffer / cv2.imencode / COLOR_* conversions across entire runwu_atomwam package"
fi

# 7. No private _robot_info.json open or hardcoded internal/research paths
if grep -rnE '_robot_info\.json' "${ADAPTER_DIR}/model.py" "${PKG_DIR}/data_processing.py"; then
    fail "Direct _robot_info.json access found in model.py or data_processing.py"
else
    pass "model.py and data_processing.py use XPolicyLab.utils.process_data without private robot-info lookup"
fi

if grep -rnE --exclude-dir=__pycache__ '(/kpfs_ssd|/kpfs_hdd|research/experiments|Awomo-0\.5/)' "${PKG_DIR}" "${ADAPTER_DIR}" "${REPO_ROOT}/README.md" "${REPO_ROOT}/download_checkpoints.sh" "${REPO_ROOT}/requirements.txt" "${REPO_ROOT}/pyproject.toml"; then
    fail "Internal filesystem or research/ reference leaked into public package/adapter"
else
    pass "Zero internal filesystem paths or research/ imports in public repo"
fi

# 8. Zero secrets, credentials, internal IPs, placeholders, or internal codenames
FORBIDDEN_RE='(AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY|\b10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\b|\b192\.168\.[0-9]{1,3}\.[0-9]{1,3}\b|<ORG>|<YOUR_ORG>|RoboDojo-Benchmark/XPolicyLab|internal_ceiling|off3500|tier3|vlm32_calm|vlm33|rb9b_evmem|P-0102|P-0103|P-0104|P-0105|P-0106|P-0107|P-0099|P-0011|p0102|p0103|p0105|p0011|p0099|datagen|chuanchenluo)'
if grep -rnE --exclude-dir=__pycache__ "${FORBIDDEN_RE}" "${PKG_DIR}" "${ADAPTER_DIR}" "${REPO_ROOT}/README.md" "${REPO_ROOT}/download_checkpoints.sh" "${REPO_ROOT}/requirements.txt" "${REPO_ROOT}/pyproject.toml"; then
    fail "Forbidden token, placeholder, internal codename, private IP, or credential pattern found in public files"
else
    pass "Zero secrets, placeholders, private IPs, or internal codenames in public files"
fi

# 9. Verify full post-training README declarations (no stale eval-only notices)
readme_err=0
if grep -qi "eval-only" "${ADAPTER_DIR}/README.md" "${REPO_ROOT}/README.md"; then
    fail "Stale eval-only declaration found in README"
    readme_err=1
fi
if ! grep -q "process_data.sh" "${ADAPTER_DIR}/README.md" || ! grep -q "train.sh" "${ADAPTER_DIR}/README.md"; then
    fail "Adapter README must document process_data.sh and train.sh"
    readme_err=1
fi
if (( readme_err == 0 )); then
    pass "READMEs document full post-training + evaluation (process_data.sh, train.sh, eval.sh)"
fi

if (( FAIL != 0 )); then
    echo "=== VERIFICATION FAILED ===" >&2
    exit 1
fi
echo "=== ALL PR COMPLIANCE CHECKS PASSED ==="
