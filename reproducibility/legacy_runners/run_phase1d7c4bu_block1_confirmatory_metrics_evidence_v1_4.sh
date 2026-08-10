#!/usr/bin/env bash

# P-MVARS Phase 1D-7C4BU Block 1 v1.4
# Safe child-shell runner: no direct exit and no set -e.
set -uo pipefail

ROOT="${1:-$PWD}"
PYTHON_BIN="${ROOT}/.venv_bq_frozen_replay_v1_0/bin/python"
CONTROLLER="${ROOT}/411_432_s01_bu_block1_confirmatory_metrics_evidence_v1_4.py"
CHECKSUM_FILE="${ROOT}/phase1d7c4bu_block1_confirmatory_metrics_evidence_v1_4_files.sha256"

LOG_DIR="${HOME}/pmvars_archive/pmvars_batch1_full_run_v1_0/execution_logs"
STAMP="$(date +%Y%m%dT%H%M%S)"
LOG="${LOG_DIR}/phase1d7c4bu_block1_confirmatory_metrics_evidence_v1_4_${STAMP}.log"

run_block() {
  local rc

  cd "${ROOT}" || {
    echo "ERROR: Cannot enter ${ROOT}"
    return 2
  }

  mkdir -p "${LOG_DIR}"

  echo "===================================================================================================="
  echo "P-MVARS PHASE 1D-7C4BU BLOCK 1 v1.4"
  echo "INPUT FREEZE + REGISTERED METRICS + TARGET/CONTROL EVIDENCE"
  echo "===================================================================================================="
  echo "Project root               : ${ROOT}"
  echo "Exact Python               : ${PYTHON_BIN}"
  echo "BT required state          : SUCCESS"
  echo "BT result archive SHA      : 5e9d151a89ef3244b631b60149fef1e5871fd507cb4ebafcbcb042c4ab539a6a"
  echo "Replicate                  : TB_CONFIRM_41003"
  echo "Methods                    : TB00 / TB01 / TB02 / TB03 / TB04 / TB05"
  echo "Targets / controls         : 40 / 20"
  echo "K values                   : 3 / 5 / 8 / 12"
  echo "Primary comparison         : TB00 vs TB04 at Recall@5"
  echo "Score semantic binding     : DIRECT ROUND-TRIP"
  echo "Ranking semantic binding   : PROJECTION + SCORE-METADATA LINEAGE"
  echo "Metadata binding           : REGISTRY / ROLE / IDENTITY EXACT PARITY"
  echo "Event-day contract         : FROZEN BUCKET / NOT TIMESTAMP-DERIVED"
  echo "Five-pass real preflight   : REQUIRED"
  echo "Bootstrap / p / Holm       : NOT COMPUTED"
  echo "Direct shell exit          : NOT USED"
  echo "Execution log              : ${LOG}"
  echo

  if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "ERROR: Exact frozen Python runtime is missing."
    return 3
  fi

  if [[ ! -f "${CONTROLLER}" ]]; then
    echo "ERROR: BU Block 1 v1.4 controller is missing."
    return 4
  fi

  if [[ ! -f "${CHECKSUM_FILE}" ]]; then
    echo "ERROR: BU Block 1 v1.4 checksum file is missing."
    return 5
  fi

  echo "===== PRE-1 — BUNDLE INTEGRITY AND SYNTAX ====="

  sha256sum -c "${CHECKSUM_FILE}"
  rc=$?

  if [[ ${rc} -ne 0 ]]; then
    echo "ERROR: Internal checksum verification failed."
    return 6
  fi

  "${PYTHON_BIN}" -m py_compile "${CONTROLLER}"
  rc=$?

  if [[ ${rc} -ne 0 ]]; then
    echo "ERROR: Python compilation failed."
    return 7
  fi

  echo "Bundle integrity / syntax: PASS"
  echo

  echo "===== PRE-2 — SYNTHETIC REGRESSION, LINEAGE, SCHEMA, AND EVENT-DAY SUITE ====="

  "${PYTHON_BIN}" -u "${CONTROLLER}" self-test
  rc=$?

  if [[ ${rc} -ne 0 ]]; then
    echo "ERROR: Synthetic regression suite failed."
    return 8
  fi

  echo
  echo "===== PRE-3 — REAL FIVE-PASS READ-ONLY PREFLIGHT ====="

  "${PYTHON_BIN}" -u "${CONTROLLER}" preflight \
    --root "${ROOT}"
  rc=$?

  if [[ ${rc} -ne 0 ]]; then
    echo "ERROR: Real read-only preflight failed."
    echo "No BU output was published."
    return 9
  fi

  echo "Real five-pass preflight: PASS"
  echo

  echo "===== EXECUTE THREE-STEP BU BLOCK 1 ====="

  "${PYTHON_BIN}" -u "${CONTROLLER}" execute \
    --root "${ROOT}"
  rc=$?

  echo
  echo "===================================================================================================="
  echo "BU BLOCK 1 v1.4 RETURN CODE: ${rc}"

  if [[ ${rc} -eq 0 ]]; then
    echo "BU-0 / BU-1 / BU-2: PASS"
    echo "Bootstrap / p-values / Holm: NOT COMPUTED"
    echo "Do not rerun BU Block 1."
  else
    echo "BU Block 1 v1.4: FAIL-CLOSED"
    echo "BT outputs and package were not modified."
  fi

  echo "Terminal remains open."
  return "${rc}"
}

run_block 2>&1 | tee -a "${LOG}"
RUN_RC=${PIPESTATUS[0]}

echo
echo "Runner child-shell status: ${RUN_RC}"
echo "Interactive terminal remains open."

[[ ${RUN_RC} -eq 0 ]]
