#!/usr/bin/env bash

# P-MVARS Phase 1D-7C4BT-R1D v1.5
# Exact target-score formula binding and final controlled resume.
set -uo pipefail

ROOT="${1:-$PWD}"
PYTHON_BIN="${ROOT}/.venv_bq_frozen_replay_v1_0/bin/python"
CONTROLLER="${ROOT}/327_342_s01_bt_r1_exact_formula_final_resume_v1_5.py"
CHECKSUM_FILE="${ROOT}/phase1d7c4bt_r1_exact_formula_final_resume_v1_5_files.sha256"
AUTHORIZATION_TOKEN="AUTHORIZE_BT_R1D_EXACT_FORMULA_02c28b084672c6cae0df29e1"

LOG_DIR="${HOME}/pmvars_archive/pmvars_batch1_full_run_v1_0/execution_logs"
STAMP="$(date +%Y%m%dT%H%M%S)"
LOG="${LOG_DIR}/phase1d7c4bt_r1_exact_formula_final_resume_v1_5_${STAMP}.log"

cd "${ROOT}" || exit 2
mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG}") 2>&1

fail() {
    local rc="$1"
    shift
    echo
    echo "===================================================================================================="
    echo "BT-R1D EXACT-FORMULA FINAL RESUME: FAIL-CLOSED"
    echo "===================================================================================================="
    echo "$*"
    echo "Preserve this complete log and every partial output."
    echo "Do not delete or edit the BS/BT locks."
    echo "Do not rerun after TARGET_SCORE_FORMULA_RESUME_AUTHORIZED."
    echo "Scientific metrics were not computed by this stage."
    echo "Execution log: ${LOG}"
    echo "Terminal remains open."
    exit "${rc}"
}

echo "===================================================================================================="
echo "P-MVARS PHASE 1D-7C4BT-R1D v1.5"
echo "EXACT TARGET-SCORE FORMULA BINDING AND FINAL CONTROLLED RESUME"
echo "===================================================================================================="
echo "Project root               : ${ROOT}"
echo "Exact Python               : ${PYTHON_BIN}"
echo "Existing execution ID      : BTEXEC_02c28b084672c6cae0df29e1"
echo "Initial BT lock state      : ROLE_SCHEMA_RESUME_FAILED_AFTER_OPEN"
echo "New BT lock                : PROHIBITED"
echo "Frozen engine mutation     : PROHIBITED"
echo "Formula source             : frozen 04D amount_priority_component"
echo "Formula core               : frozen strictly causal core v1.0.2"
echo "Real-row formula parity    : REQUIRED ON 55,717 ROWS"
echo "Target replay              : REQUIRED ON 40 / 40 TARGETS"
echo "Ratio replay tolerance     : ULP-AWARE / RELATIVE-CAPPED"
echo "Score-driving features     : STRICT 1e-12"
echo "PMVARS registry prebuild   : REQUIRED TWICE BEFORE AUTHORIZATION"
echo "Runtime free-space gate    : >= 1 GiB"
echo "joint_score as TB00 score  : PROHIBITED"
echo "selection_score as TB00    : PROHIBITED"
echo "Confirmatory refit/tuning  : PROHIBITED"
echo "Confirmatory seed          : 41003"
echo "Shared-pool rows           : 22,413"
echo "Methods                    : TB00 / TB01 / TB02 / TB03 / TB04 / TB05"
echo "Expected scores/rankings   : 134,478 / 134,478"
echo "Run modes                  : PRIMARY_A / PRIMARY_B / REVERSED_INPUT"
echo "Scientific metrics         : NOT COMPUTED"
echo "Execution log              : ${LOG}"
echo

[[ -f "${PYTHON_BIN}" ]] \
    || fail 3 "Exact frozen Python runtime is missing."

[[ -f "${CONTROLLER}" ]] \
    || fail 4 "BT-R1D controller is missing."

[[ -f "${CHECKSUM_FILE}" ]] \
    || fail 5 "Internal checksum file is missing."

echo "===== 1/7 — BUNDLE INTEGRITY AND SYNTAX ====="
sha256sum -c "${CHECKSUM_FILE}" \
    || fail 6 "Internal checksum verification failed."

"${PYTHON_BIN}" -m py_compile "${CONTROLLER}" \
    || fail 7 "Python syntax compilation failed."

echo "Integrity / syntax: PASS"

echo
echo "===== 2/7 — SYNTHETIC FAIL-CLOSED SELF-TEST ====="
"${PYTHON_BIN}" -u "${CONTROLLER}" self-test \
    || fail 8 "Synthetic self-test failed."

echo
echo "===== 3/7 — REAL READ-ONLY LOCK / PACKAGE / SOURCE PREFLIGHT ====="
"${PYTHON_BIN}" -u "${CONTROLLER}" preflight \
    --root "${ROOT}" \
    || fail 9 "Read-only preflight failed. No final resume authorization was opened."

echo
echo "===== 4/7 — EXACT FORMULA + 40-TARGET REPLAY AUDIT — READ-ONLY ====="
echo "This stage proves the formula on real rows and replays every target before authorization."
"${PYTHON_BIN}" -u "${CONTROLLER}" formula-audit \
    --root "${ROOT}" \
    || fail 10 "Exact target-score formula audit failed. No final resume authorization was opened."

echo
echo "===== 5/7 — PREAUTHORIZATION PMVARS REGISTRY + RUNTIME AUDIT — READ-ONLY ====="
echo "This stage rebuilds the complete PMVARS registry and checks source labels, disk space, paths, and output collisions."
"${PYTHON_BIN}" -u "${CONTROLLER}" registry-audit \
    --root "${ROOT}" \
    || fail 11 "Preauthorization PMVARS registry or runtime audit failed. No final resume authorization was opened."

echo
echo "===== 6/7 — ENGINE-NATIVE DEVELOPMENT CANARY — READ-ONLY ====="
"${PYTHON_BIN}" -u "${CONTROLLER}" canary \
    --root "${ROOT}" \
    || fail 12 "Development canary failed. No final resume authorization was opened."

echo
echo "===== 7/7 — FINAL CONTROLLED RESUME ====="
echo "The controller repeats preflight, formula audit, full PMVARS registry build, runtime readiness, and canary before changing the BT lock."
"${PYTHON_BIN}" -u "${CONTROLLER}" run \
    --root "${ROOT}" \
    --authorization-token "${AUTHORIZATION_TOKEN}" \
    || fail 13 "Final controlled resume did not complete successfully."

echo
echo "===================================================================================================="
echo "P-MVARS BT-R1D FINAL RESUME RUN COMPLETE"
echo "===================================================================================================="
echo "Return code               : 0"
echo "Expected BT lock          : SUCCESS"
echo "Successful executions     : 1"
echo "Confirmatory methods      : EXECUTED"
echo "Scores / rankings         : 134,478 / 134,478"
echo "Scientific metrics        : NOT COMPUTED"
echo "Next stage                : BU REGISTERED METRICS + STATISTICAL FREEZE"
echo "Execution log             : ${LOG}"
echo "Terminal remains open."

exit 0
