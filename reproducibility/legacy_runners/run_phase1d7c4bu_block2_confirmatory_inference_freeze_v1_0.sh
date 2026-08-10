#!/usr/bin/env bash

# Safe runner: intentionally no "set -e".
set -uo pipefail

ROOT="${1:-$PWD}"
PYTHON_BIN="${ROOT}/.venv_bq_frozen_replay_v1_0/bin/python"
CONTROLLER="${ROOT}/433_458_s01_bu_block2_confirmatory_inference_freeze_v1_0.py"
PROTOCOL_SNAPSHOT="${ROOT}/phase1d7c4bu_block2_frozen_protocol_snapshot_v1_0.json"
CHECKSUM_FILE="${ROOT}/phase1d7c4bu_block2_confirmatory_inference_freeze_v1_0_files.sha256"
SOURCE_ARCHIVE="${ROOT}/phase1d7c4bu_block1_registered_metrics_result_20260730T004543.tar.gz"
OUTPUT_DIR="${ROOT}/journal_v1_0/confirmatory_metrics/phase1d7c4bu_block2_confirmatory_inference_v1_0"
EXPECTED_SOURCE_SHA="c0941a628f6fe0732c8a23ce3bd7ee64860214ad47284144862277dde2015990"
LOG_DIR="${HOME}/pmvars_archive/pmvars_batch1_full_run_v1_0/execution_logs"
STAMP="$(date +%Y%m%dT%H%M%S)"
LOG="${LOG_DIR}/phase1d7c4bu_block2_confirmatory_inference_freeze_v1_0_${STAMP}.log"

bu_block2_main() {
  local rc=0
  local actual_source_sha=""

  cd "${ROOT}" || {
    echo "ERROR: Cannot enter project root: ${ROOT}"
    echo "Terminal remains open."
    return 2
  }

  mkdir -p "${LOG_DIR}" || {
    echo "ERROR: Cannot create log directory: ${LOG_DIR}"
    echo "Terminal remains open."
    return 3
  }

  {
    echo "===================================================================================================="
    echo "P-MVARS PHASE 1D-7C4BU BLOCK 2 v1.0"
    echo "THREE-STEP CONFIRMATORY STATISTICAL INFERENCE AND FREEZE"
    echo "===================================================================================================="
    echo "Project root               : ${ROOT}"
    echo "Exact Python               : ${PYTHON_BIN}"
    echo "Block-1 archive            : ${SOURCE_ARCHIVE}"
    echo "Required Block-1 SHA       : ${EXPECTED_SOURCE_SHA}"
    echo "BU-3                       : exact statistical input/protocol freeze"
    echo "BU-4                       : 2,000 paired event-day bootstrap + plus-one p"
    echo "BU-5                       : Holm-15 + supportive sensitivity + decision/claim freeze"
    echo "Primary comparison         : TB00 minus TB04 Recall@5"
    echo "Primary success rule       : estimate > 0 and 95% CI lower bound > 0"
    echo "Registered family          : 15 contrasts"
    echo "Bootstrap seed             : 20260730"
    echo "Source cluster seed        : 20260731"
    echo "Witness cluster seed       : 20260801"
    echo "Post-confirmatory tuning   : PROHIBITED"
    echo "Global superiority claim  : PROHIBITED"
    echo "Execution log              : ${LOG}"
    echo

    if [[ ! -x "${PYTHON_BIN}" ]]; then
      echo "ERROR: Exact frozen Python runtime is missing: ${PYTHON_BIN}"
      return 4
    fi
    if [[ ! -f "${CONTROLLER}" ]]; then
      echo "ERROR: Controller is missing: ${CONTROLLER}"
      return 5
    fi
    if [[ ! -f "${PROTOCOL_SNAPSHOT}" ]]; then
      echo "ERROR: Protocol snapshot is missing: ${PROTOCOL_SNAPSHOT}"
      return 6
    fi
    if [[ ! -f "${CHECKSUM_FILE}" ]]; then
      echo "ERROR: Bundle checksum manifest is missing: ${CHECKSUM_FILE}"
      return 7
    fi
    if [[ ! -f "${SOURCE_ARCHIVE}" ]]; then
      echo "ERROR: BU Block-1 result archive is missing: ${SOURCE_ARCHIVE}"
      return 8
    fi
    if [[ -e "${OUTPUT_DIR}" ]]; then
      echo "ERROR: BU Block-2 final output already exists."
      echo "Do not rerun. Inspect the existing output first:"
      echo "${OUTPUT_DIR}"
      return 9
    fi

    actual_source_sha="$(sha256sum "${SOURCE_ARCHIVE}" | awk '{print $1}')"
    echo "Observed Block-1 SHA       : ${actual_source_sha}"
    if [[ "${actual_source_sha}" != "${EXPECTED_SOURCE_SHA}" ]]; then
      echo "ERROR: BU Block-1 source archive SHA-256 mismatch."
      return 10
    fi
    echo "Block-1 archive SHA-256    : PASS"
    echo

    echo "===== PRE-1 — BUNDLE INTEGRITY AND SYNTAX ====="
    sha256sum -c "${CHECKSUM_FILE}"
    rc=$?
    if [[ ${rc} -ne 0 ]]; then
      echo "ERROR: Bundle checksum verification failed."
      return 11
    fi
    "${PYTHON_BIN}" -m py_compile "${CONTROLLER}"
    rc=$?
    if [[ ${rc} -ne 0 ]]; then
      echo "ERROR: Python compilation failed."
      return 12
    fi
    bash -n "${ROOT}/run_phase1d7c4bu_block2_confirmatory_inference_freeze_v1_0.sh"
    rc=$?
    if [[ ${rc} -ne 0 ]]; then
      echo "ERROR: Bash syntax validation failed."
      return 13
    fi
    echo "Bundle integrity / syntax : PASS"
    echo

    echo "===== PRE-2 — SYNTHETIC REGRESSION SUITE ====="
    "${PYTHON_BIN}" -u "${CONTROLLER}" self-test
    rc=$?
    if [[ ${rc} -ne 0 ]]; then
      echo "ERROR: BU Block-2 synthetic self-test failed."
      return 14
    fi
    echo

    echo "===== PRE-3 — REAL READ-ONLY ARCHIVE / PROTOCOL PREFLIGHT ====="
    "${PYTHON_BIN}" -u "${CONTROLLER}" preflight \
      --root "${ROOT}" \
      --source-archive "${SOURCE_ARCHIVE}"
    rc=$?
    if [[ ${rc} -ne 0 ]]; then
      echo "ERROR: Real read-only preflight failed."
      echo "No BU Block-2 final output was published."
      return 15
    fi
    echo "Real read-only preflight  : PASS"
    echo

    echo "===== EXECUTE BU-3 / BU-4 / BU-5 ====="
    "${PYTHON_BIN}" -u "${CONTROLLER}" execute \
      --root "${ROOT}" \
      --source-archive "${SOURCE_ARCHIVE}"
    rc=$?
    if [[ ${rc} -ne 0 ]]; then
      echo "ERROR: BU Block-2 execution failed closed."
      echo "Preserve this log and any .failed_staging directory."
      return 16
    fi
    echo

    echo "===== POST — INDEPENDENT OUTPUT VERIFICATION ====="
    "${PYTHON_BIN}" -u "${CONTROLLER}" verify \
      --root "${ROOT}" \
      --output-directory "${OUTPUT_DIR}"
    rc=$?
    if [[ ${rc} -ne 0 ]]; then
      echo "ERROR: Post-publication output verification failed."
      echo "Do not rerun. Preserve all outputs and this log for forensic review."
      return 17
    fi

    echo
    echo "===================================================================================================="
    echo "P-MVARS BU BLOCK 2 RUNNER: PASS"
    echo "===================================================================================================="
    echo "BU-3 / BU-4 / BU-5       : PASS"
    echo "Final output              : ${OUTPUT_DIR}"
    echo "Next stage                : BV FINAL PAPER TABLES / FIGURES / MANUSCRIPT FREEZE"
    echo "Do not rerun BU Block 2."
    echo "Terminal remains open."
    return 0
  } 2>&1 | tee "${LOG}"

  rc=${PIPESTATUS[0]}
  echo
  echo "===================================================================================================="
  echo "BU Block 2 runner return code: ${rc}"
  echo "Execution log: ${LOG}"
  echo "Interactive terminal remains open."
  return "${rc}"
}

bu_block2_main
BU_BLOCK2_SHELL_RC=$?

echo
echo "Final shell-visible code: ${BU_BLOCK2_SHELL_RC}"
echo "The interactive terminal is still open."
exit "${BU_BLOCK2_SHELL_RC}"
