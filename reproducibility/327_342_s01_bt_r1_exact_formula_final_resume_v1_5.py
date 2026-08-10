#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

PHASE = "Phase 1D-7C4BT-R1D-v1.5"
AUTHORIZATION_TOKEN = "AUTHORIZE_BT_R1D_EXACT_FORMULA_02c28b084672c6cae0df29e1"
EXPECTED_EXECUTION_ID = "BTEXEC_02c28b084672c6cae0df29e1"
EXPECTED_REPLICATE = "TB_CONFIRM_41003"
EXPECTED_SEED = 41003
EXPECTED_METHODS = ["TB00", "TB01", "TB02", "TB03", "TB04", "TB05"]
METHOD_NAMES = {
    "TB00": "P_MVARS_PROSPECTIVE_REFERENCE",
    "TB01": "ROBUST_PERSONALIZED_AMOUNT",
    "TB02": "ISOLATION_FOREST",
    "TB03": "LOCAL_OUTLIER_FACTOR",
    "TB04": "ECOD",
    "TB05": "COPOD",
}
CAPACITIES = [3, 5, 8, 12]
RUN_MODES = ["PRIMARY_A", "PRIMARY_B", "REVERSED_INPUT"]
EXPECTED_USERS = 100
EXPECTED_BACKGROUND = 22_353
EXPECTED_TARGETS = 40
EXPECTED_HARD = 20
EXPECTED_MODERATE = 20
EXPECTED_CONTROLS = 20
EXPECTED_POOL_ROWS = 22_413
EXPECTED_FEATURES = 14
EXPECTED_EFFECTIVE_DIMENSION = 16
EXPECTED_STRUCTURAL_NAN = 35_938
EXPECTED_OUTPUT_ROWS = EXPECTED_POOL_ROWS * len(EXPECTED_METHODS)

EXPECTED_ENGINE_SHA256 = "d8c803c97239330f947dbc2991857d6bb15566cf20b719b1c672228b8868da02"
EXPECTED_PACKAGE_MANIFEST_SHA256 = "04e621dc1823c84b766a8ec0ed0cca17703dcee68593e4e32c254c22f3bbf348"
EXPECTED_PARTITION_SHA256 = "e6bc777644c71481df2f84bc74c4ab6c994e5d2cbfbabe4864953d134b10405b"
EXPECTED_RELEASE_ID = "BR_b1ec34a31b272adaf22bd753"
EXPECTED_FIT_SHA256 = "54d9c94ae60cadd33cfe348644cca41671bdf20358a5f33ce2503277f6b0cb24"
EXPECTED_DEV_SHARED_SHA256 = "3795bb107fca40fd14d6bbb267558d4ef93efe6f4254b032fea14e4544e90c3c"
EXPECTED_BD_RANKINGS_SHA256 = "7c138654887479798f0dc74c400ff4b342e80492167acd483d55ce19b0f0f239"
EXPECTED_PMVARS_SOURCE_AUDIT_SHA256 = "4d581c67581214f13c223a0347012f4f4d81b67b8453443329af87cfe85f324a"
EXPECTED_DEV_PMVARS_REGISTRY_SHA256 = "b1eb65f1c83eb6852f761adadfef915b55254c01aade0dbc2cafc63af92d8e10"
EXPECTED_CONFIRM_SHARED_SHA256 = "31e0e30c771620cfc5c18e30cbdc2cc36cb9281be5acac45212fa7a4c9d31d6a"
EXPECTED_CONFIRM_ROLE_SHA256 = "2603c62d9ce072b81fe72f0609069a627edf49800d5f9834319a91c9f1ef63df"
EXPECTED_CONFIRM_IDENTITY_SHA256 = "3e4fcc02c45cfd14a9c799551ef39a3f34fe9600333ea0ff4ffcbd4502980acf"
EXPECTED_TARGET_REGISTRY_SHA256 = "87073fb6aa7fa9a771b2144d22647c538078e612ed3eb0c2af3097caa47244ab"
EXPECTED_CONTROL_REGISTRY_SHA256 = "083158232b821081b4ce58ce5b715cf065a78d0b64d9db807ddd506152597209"
EXPECTED_FEATURE_SCHEMA_SHA256 = "2f157060812c75bc7f1f1e4f9ee2de53d231e315fbb879f4678b243a17ef40a2"
EXPECTED_PREPROCESSING_SHA256 = None  # Bound by content and source inventory; no guess.
EXPECTED_PYTHON = "3.13.7"
EXPECTED_DEPENDENCIES = {
    "numpy": "2.4.6",
    "pandas": "3.0.3",
    "scikit-learn": "1.9.0",
    "pyod": "3.6.1",
}

# Numeric contracts. Only matrix reconstruction tolerance changes.
PREPROCESSING_PARAMETER_ATOL = 1e-12
PREPROCESSING_MATRIX_ATOL = 1e-11
SCORE_PARITY_ATOL = 1e-12

ENGINE_NATIVE_REPLAY_ATOL = 1e-12
PREPROCESSING_EXECUTION_POLICY = (
    "ENGINE_NATIVE_FIT_PREPROCESSOR_ON_EXACT_FROZEN_542_ROW_REFERENCE"
)
FROZEN_REGISTRY_ROLE = (
    "INDEPENDENT_PARAMETER_CONTRACT_AND_SERIALIZATION_AUDIT_ONLY"
)
NUMERIC_INPUT_PARSER = "PANDAS_DEFAULT_MATCHING_FROZEN_ENGINE_READ"

NATIVE_ROLE_COUNTS = {
    "ELIGIBLE_BACKGROUND": EXPECTED_BACKGROUND,
    "REGISTERED_TARGET": EXPECTED_TARGETS,
    "MATCHED_CONTROL": EXPECTED_CONTROLS,
}
NATIVE_TO_SEMANTIC_ROLE = {
    "ELIGIBLE_BACKGROUND": "ORIGINAL_REAL_EVALUATION_BACKGROUND",
    "REGISTERED_TARGET": "REGISTERED_S01_TARGET",
    "MATCHED_CONTROL": "MATCHED_FAIL_CLOSED_CONTROL",
}
ROLE_SCHEMA_RESUME_REASON = "CONFIRMATORY_NATIVE_ROLE_LABEL_BINDING_MISMATCH"
ROLE_SCHEMA_FAILURE_SIGNATURE = "CONFIRM_ROLE_COUNTS_MISMATCH"
ROLE_SCHEMA_RESUME_AUTHORIZATION_NAME = (
    "P-MVARS S01 BT-R1 Native Role-Schema Resume Authorization"
)
ROLE_SCHEMA_RESUME_AUTHORIZATION_VERSION = "1.0.0"

TARGET_SCORE_FORMULA_RESUME_REASON = (
    "EXACT_FROZEN_AMOUNT_PRIORITY_COMPONENT_FORMULA_BINDING"
)
TARGET_SCORE_FORMULA_RESUME_AUTHORIZATION_NAME = (
    "P-MVARS S01 BT-R1 Exact Target-Score Formula Final Resume Authorization"
)
TARGET_SCORE_FORMULA_RESUME_AUTHORIZATION_VERSION = "1.0.0"

EXPECTED_CORE_SHA256 = (
    "d69a58d49c86a026681226896243a2522d952ee1debbeec5eb3056c7b79de7a8"
)
EXPECTED_BG_MATERIALIZER_SHA256 = (
    "c0e0db9ffcc17eb58fc45594206208183ba8c9af318bca772c3c4752944b5414"
)
EXPECTED_PMVARS_GENERATOR_SHA256 = (
    "25f5153013d3594f97893a347b4453e6e3250f6d77e286db95f5e23de0049e5c"
)
EXPECTED_STAGE03_SHA256 = (
    "e868f5e79b2c161fed4ab4ba07d782987bf54ef7b7aa3dd7436a5f4816945e37"
)
EXPECTED_PMVARS_OUTPUT_SHA256 = (
    "15683e06ea469864f2fbd9d7388ebe079a37c9175226506795c12eb5e195f7cb"
)
EXPECTED_SELECTED_POPULATION_SHA256 = (
    "67841bb5ca0037294e8040602527e5222136e25fe2814ae5161597f65abd70f6"
)
EXPECTED_CANDIDATE_SOURCE_SHA256 = (
    "2cf88c90a5dc2f5796ae4b1713c1fb3d24c6acdcf5bc93b5c362e6c7af8c728d"
)
EXPECTED_DERIVED_PARTITION_SHA256 = (
    "e99bf3bdb0f37ee9eb4d277719bc1549d0f44816ca0d4c8c953c288d18ea2e84"
)
EXPECTED_DERIVED_MANIFEST_SHA256 = (
    "0ff5ad32f8dab8092f528ff869e8a7eb6d306de8a000ca5be54566816577ddf1"
)
AMOUNT_VIEW_SCORE_THRESHOLD = 0.75
AMOUNT_PRIORITY_WEIGHT = 0.40
FORMULA_PARITY_ATOL = 1e-12
TARGET_REPLAY_ATOL = 1e-12
TARGET_SCORE_SOURCE_LABEL = (
    "EXACT_FROZEN_04D_AMOUNT_PRIORITY_FORMULA"
)
STRICT_SCORE_DRIVING_FEATURES = {
    "amount_abs_robust_z",
    "amount_prior_percentile",
}
EXACT_INTEGER_REPLAY_FEATURES = {
    "prior_user_tx_count_15m",
    "prior_user_tx_count_1h",
    "prior_user_tx_count_24h",
}
ULP_AWARE_REPLAY_FEATURES = {
    "hours_since_prior_user_tx",
    "hour_frequency_smoothed_45d",
    "dow_frequency_smoothed_45d",
    "type_frequency_smoothed_45d",
    "transition_probability_smoothed_45d",
    "current_outflow_to_prior_inflow_ratio_1h",
    "current_outflow_to_prior_inflow_ratio_24h",
}
STRUCTURAL_MISSING_FEATURES = {
    "is_new_counterparty_45d",
    "prior_user_counterparty_count_45d",
}
FEATURE_REPLAY_ULP_MULTIPLIER = 8.0
FEATURE_REPLAY_RELATIVE_CAP = 5e-15
MIN_RUNTIME_FREE_BYTES = 1_073_741_824
TARGET_FORMULA_NAME = (
    "FROZEN_04D_AMOUNT_PRIORITY_COMPONENT_FROM_STRICTLY_CAUSAL_AMOUNT_VIEW"
)
TARGET_FORMULA_EXPRESSION = (
    "0.40 * clip(0.70*(1-exp(-max(amount_abs_robust_z,0)/3))"
    "+0.30*clip(2*abs(amount_prior_percentile-0.5),0,1),0,1)"
)
TRUE_VALUES = {"true", "1", "yes", "y", "t"}
LABEL_PATTERNS = (
    "verified_fraud", "verified_legitimate", "fraud_label", "legitimate_label",
    "ground_truth", "class_label", "target_label", "is_fraud", "fraud_flag",
)
PROHIBITED_METRIC_TOKENS = (
    "recall_at_", "mean_reciprocal_rank", "micro_ndcg", "holm_adjusted",
    "p_value", "pvalue", "false_positive_rate", "fraud_accuracy",
)


class RecoveryError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RecoveryError(f"JSON_OBJECT_REQUIRED:{path}")
    return payload


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_csv_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    compression: Any = None
    if path.name.endswith(".csv.gz"):
        compression = {"method": "gzip", "compresslevel": 6, "mtime": 0}
    frame.to_csv(
        temporary,
        index=False,
        compression=compression,
        na_rep="",
        float_format="%.17g",
        date_format="%Y-%m-%d %H:%M:%S",
    )
    os.replace(temporary, path)


def copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def require_files(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise RecoveryError("REQUIRED_FILE_MISSING:" + json.dumps(missing))


def text(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip()


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def scalar_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in TRUE_VALUES


def as_bool(series: pd.Series) -> pd.Series:
    return text(series).str.lower().isin(TRUE_VALUES)


def require_columns(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise RecoveryError(f"{name}_MISSING_COLUMNS:{missing}")


def label_like_columns(columns: Iterable[str]) -> list[str]:
    output = []
    for column in columns:
        compact = str(column).strip().lower().replace("-", "_").replace(" ", "_")
        if any(pattern in compact for pattern in LABEL_PATTERNS):
            output.append(str(column))
    return sorted(set(output))


def metric_like_columns(columns: Iterable[str]) -> list[str]:
    output = []
    for column in columns:
        compact = str(column).strip().lower().replace("-", "_").replace(" ", "_")
        if any(pattern in compact for pattern in PROHIBITED_METRIC_TOKENS):
            output.append(str(column))
    return sorted(set(output))


def canonical_frame_hash(frame: pd.DataFrame, keys: list[str]) -> str:
    ordered = frame.sort_values(keys, kind="mergesort").reset_index(drop=True)
    payload = ordered.to_csv(index=False, float_format="%.17g").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def import_module_from_path(name: str, path: Path, root: Path) -> Any:
    os.environ["PMVARS_PROJECT_ROOT"] = str(root)
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise RecoveryError(f"IMPORT_SPEC_FAILURE:{path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def paths_for(root: Path) -> dict[str, Path]:
    journal = root / "journal_v1_0"
    package = journal / "packages" / "phase1d7c4bs_confirmatory_input_package_v1_0"
    tables = journal / "tables"
    return {
        "root": root,
        "journal": journal,
        "package": package,
        "tables": tables,
        "reports": journal / "reports",
        "protocols": journal / "protocols",
        "manifests": journal / "manifests",
        "checksums": journal / "checksums",
        "locks": journal / "locks",
        "engine": journal / "scripts" / "166_167_s01_track_b_model_execution_pipeline_v1_0.py",
        "bt_lock": journal / "locks" / "phase1d7c4bt_confirmatory_execution_lock_v1_0.json",
        "bs_lock": journal / "locks" / "phase1d7c4bs_one_time_confirmatory_materialization_lock_v1_0.json",
        "fit": tables / "phase1d7c4bg_a_real_only_fit_reference_feature_matrix_v1_0.csv.gz",
        "dev_shared": tables / "phase1d7c4bg_a_shared_pool_feature_matrix_v1_0.csv.gz",
        "dev_pmvars": tables / "phase1d7c4bh_a_pmvars_reference_score_registry_v1_0.csv.gz",
        "dev_scores": tables / "phase1d7c4bh_a_primary_method_scores_v1_0.csv.gz",
        "dev_rankings": tables / "phase1d7c4bh_a_primary_method_rankings_v1_0.csv.gz",
        "bh_checksum": journal / "checksums" / "phase1d7c4bh_track_b_model_execution_v1_0.sha256",
        "bh_certificate": journal / "protocols" / "benchmark_v3_s01_track_b_model_execution_validation_v1_0.json",
        "pmvars_source_audit": tables / "phase1d7c4bh_a_pmvars_reference_source_audit_v1_0.csv",
        "bd_rankings": tables / "phase1d7c4bd_a_direct_method_rankings_v1_0.csv.gz",
        "bk_methods": tables / "phase1d7c4bk_a_confirmatory_method_registry_v1_0.csv",
        "bk_features": tables / "phase1d7c4bk_a_confirmatory_feature_schema_v1_0.csv",
        "bk_preprocessing": tables / "phase1d7c4bk_a_confirmatory_preprocessing_registry_v1_0.csv",
        "bk_output_schema": tables / "phase1d7c4bk_a_confirmatory_output_schema_registry_v1_0.csv",
        "bs_validation": journal / "reports" / "phase1d7c4bs_c_confirmatory_package_validation_v1_0.json",
        "bs_certificate": journal / "protocols" / "benchmark_v3_s01_confirmatory_package_materialization_validation_v1_0.json",
        "r5_validation": journal / "reports" / "phase1d7c4bs_r5r1_d_validation_and_freeze_v1_1.json",
        "bt_readiness": journal / "reports" / "phase1d7c4bt_0_locked_execution_readiness_v1_0.json",
        "failed_output": journal / "confirmatory_execution" / "phase1d7c4bt_locked_live_execution_v1_0",
        "output": journal / "confirmatory_execution" / "phase1d7c4bt_r1_controlled_recovery_v1_0",
        "authorization": journal / "protocols" / "benchmark_v3_s01_bt_r1_controlled_recovery_authorization_v1_0.json",
        "resume_authorization": journal / "protocols" / "benchmark_v3_s01_bt_r1_role_schema_resume_authorization_v1_0.json",
        "formula_resume_authorization": journal / "protocols" / "benchmark_v3_s01_bt_r1_exact_target_score_formula_resume_authorization_v1_0.json",
        "core": journal / "scripts" / "25_build_shared_strictly_causal_solver_core_v1_0_2.py",
        "bg_materializer": journal / "scripts" / "164_165_s01_track_b_shared_pool_materialization_pipeline_v1_0.py",
        "pmvars_generator": root / "04d_build_pmvars_v2_operational_queue.py",
        "pmvars_generator_frozen": journal / "frozen" / "conference_v2_5" / "scripts" / "04d_build_pmvars_v2_operational_queue.py",
        "stage03": root / "outputs" / "03_view_scores" / "transactions_view_scores.csv.gz",
        "pmvars_output": root / "outputs" / "04d_pmvars_v2" / "transactions_pmvars_v2.csv.gz",
        "selected_population": journal / "recovery" / "phase1d7c4bs_r5r1_confirmatory_materialization_v1_1" / "selection" / "confirmatory_selected_population_v1_0.csv.gz",
        "candidate_source": journal / "recovery" / "phase1d7c4bs_r5r1_confirmatory_materialization_v1_1" / "selection" / "confirmatory_materializer_source_v1_0.csv.gz",
        "derived_partition": journal / "recovery" / "phase1d7c4bs_r5r1_confirmatory_materialization_v1_1" / "derived_partition_adapter" / "active_confirmatory_as_solver_development_adapter_v1_0.csv",
        "derived_manifest": journal / "recovery" / "phase1d7c4bs_r5r1_confirmatory_materialization_v1_1" / "derived_partition_adapter" / "active_confirmatory_partition_adapter_manifest_v1_0.json",
        "report": journal / "reports" / "phase1d7c4bt_r1_controlled_recovery_execution_v1_0.json",
        "certificate": journal / "protocols" / "benchmark_v3_s01_track_b_confirmatory_execution_recovery_validation_v1_0.json",
        "manifest": journal / "manifests" / "phase1d7c4bt_r1_controlled_recovery_evidence_manifest_v1_0.json",
        "evidence_checksums": journal / "checksums" / "phase1d7c4bt_r1_controlled_recovery_evidence_v1_0.sha256",
    }


def validate_dependencies() -> dict[str, str]:
    observed = {name: importlib.metadata.version(name) for name in EXPECTED_DEPENDENCIES}
    if observed != EXPECTED_DEPENDENCIES:
        raise RecoveryError("DEPENDENCY_VERSION_MISMATCH:" + json.dumps({"expected": EXPECTED_DEPENDENCIES, "observed": observed}, sort_keys=True))
    version = sys.version.split()[0]
    if version != EXPECTED_PYTHON:
        raise RecoveryError(f"PYTHON_VERSION_MISMATCH:expected={EXPECTED_PYTHON}:observed={version}")
    return observed


def verify_package_checksums(package: Path) -> dict[str, Any]:
    checksum = package / "materializer_checksums.sha256"
    require_files([checksum])
    checked = 0
    failures = []
    for line_number, raw in enumerate(checksum.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise RecoveryError(f"INVALID_PACKAGE_CHECKSUM_LINE:{line_number}:{raw}")
        expected, raw_name = parts
        name = raw_name.lstrip("*").strip()
        candidate = (package / name).resolve()
        try:
            candidate.relative_to(package.resolve())
        except ValueError as exc:
            raise RecoveryError(f"PACKAGE_CHECKSUM_PATH_ESCAPE:{name}") from exc
        if not candidate.is_file():
            failures.append({"file": name, "reason": "missing"})
        elif sha256_file(candidate) != expected:
            failures.append({"file": name, "reason": "sha256_mismatch"})
        checked += 1
    if checked == 0 or failures:
        raise RecoveryError("PACKAGE_CHECKSUM_FAILURE:" + json.dumps(failures[:20]))
    return {"status": "PASS", "checked_files": checked}


def validate_independent_chain(paths: dict[str, Path], manifest_sha: str) -> dict[str, Any]:
    require_files([paths["bs_validation"], paths["bs_certificate"], paths["r5_validation"], paths["bt_readiness"]])
    bs = read_json(paths["bs_validation"])
    cert = read_json(paths["bs_certificate"])
    r5 = read_json(paths["r5_validation"])
    bt0 = read_json(paths["bt_readiness"])
    if bs.get("validation_status") != "PASS" or int(bs.get("check_count", -1)) != 28 or int(bs.get("passed_check_count", -1)) != 28 or bs.get("critical_failures") != []:
        raise RecoveryError("BS_C_28_OF_28_FAILURE")
    if bs.get("package_manifest_sha256") != manifest_sha:
        raise RecoveryError("BS_C_MANIFEST_HASH_MISMATCH")
    if cert.get("validation_status") != "VALIDATED" or cert.get("package_manifest_sha256") != manifest_sha:
        raise RecoveryError("BS_C_CERTIFICATE_FAILURE")
    if r5.get("execution_status") != "PASS":
        raise RecoveryError("R5_D_NOT_PASS")
    nested = r5.get("validation", {})
    if nested.get("validation_status") != "PASS" or int(nested.get("check_count", -1)) != 28 or int(nested.get("passed_check_count", -1)) != 28 or nested.get("critical_failures") != []:
        raise RecoveryError("R5_D_NESTED_28_OF_28_FAILURE")
    if bt0.get("readiness_status") != "PASS":
        raise RecoveryError("BT_0_NOT_PASS")
    checks = bt0.get("checks")
    if not isinstance(checks, dict) or len(checks) != 13 or not all(value is True for value in checks.values()) or bt0.get("failed_checks") != []:
        raise RecoveryError("BT_0_13_OF_13_FAILURE")
    return {"status": "PASS", "bs_checks": 28, "r5_checks": 28, "bt0_checks": 13}


def validate_target_formula_resume_state(
    paths: dict[str, Path],
) -> dict[str, Any]:
    lock = read_json(paths["bt_lock"])
    expected = {
        "status": "ROLE_SCHEMA_RESUME_FAILED_AFTER_OPEN",
        "execution_id": EXPECTED_EXECUTION_ID,
        "replicate_id": EXPECTED_REPLICATE,
        "confirmatory_seed": EXPECTED_SEED,
        "successful_executions": 0,
        "confirmatory_methods_executed": False,
        "scientific_metrics_computed": False,
        "engine_sha256": EXPECTED_ENGINE_SHA256,
        "package_manifest_sha256": EXPECTED_PACKAGE_MANIFEST_SHA256,
    }
    for key, value in expected.items():
        if lock.get(key) != value:
            raise RecoveryError(
                f"BT_FORMULA_RESUME_LOCK_MISMATCH:{key}:"
                f"expected={value!r}:observed={lock.get(key)!r}"
            )

    if [str(value) for value in lock.get("methods", [])] != EXPECTED_METHODS:
        raise RecoveryError("BT_FORMULA_RESUME_METHODS_MISMATCH")

    states = [
        str(item.get("state"))
        for item in lock.get("state_history", [])
        if isinstance(item, dict)
    ]
    expected_states = [
        "STARTED",
        "EXECUTING",
        "FAILED_AFTER_OPEN",
        "RECOVERY_AUTHORIZED",
        "RECOVERY_EXECUTING",
        "RECOVERY_FAILED_AFTER_OPEN",
        "ROLE_SCHEMA_RESUME_AUTHORIZED",
        "ROLE_SCHEMA_RESUME_EXECUTING",
        "ROLE_SCHEMA_RESUME_FAILED_AFTER_OPEN",
    ]
    if states != expected_states:
        raise RecoveryError(
            "BT_FORMULA_RESUME_HISTORY_MISMATCH:"
            f"expected={expected_states}:observed={states}"
        )

    failure = str(
        lock.get("role_schema_resume_failure_message", "")
    )
    required_tokens = [
        "REGISTERED_TARGET_LACKS_BD_REF00",
        "TB_TARGET_",
    ]
    missing = [token for token in required_tokens if token not in failure]
    if missing:
        raise RecoveryError(
            "BT_FORMULA_RESUME_FAILURE_SIGNATURE_MISMATCH:"
            + json.dumps(missing)
        )

    require_files(
        [
            paths["authorization"],
            paths["resume_authorization"],
        ]
    )
    original_sha = sha256_file(paths["authorization"])
    role_resume_sha = sha256_file(paths["resume_authorization"])
    if lock.get("recovery_authorization_sha256") != original_sha:
        raise RecoveryError(
            "ORIGINAL_RECOVERY_AUTHORIZATION_HASH_MISMATCH"
        )
    if (
        lock.get("role_schema_resume_authorization_sha256")
        != role_resume_sha
    ):
        raise RecoveryError(
            "ROLE_SCHEMA_RESUME_AUTHORIZATION_HASH_MISMATCH"
        )
    if str(lock.get("recovery_authorization_path")) != str(
        paths["authorization"]
    ):
        raise RecoveryError(
            "ORIGINAL_RECOVERY_AUTHORIZATION_PATH_MISMATCH"
        )
    if str(
        lock.get("role_schema_resume_authorization_path")
    ) != str(paths["resume_authorization"]):
        raise RecoveryError(
            "ROLE_SCHEMA_RESUME_AUTHORIZATION_PATH_MISMATCH"
        )

    original = read_json(paths["authorization"])
    role_resume = read_json(paths["resume_authorization"])
    if (
        original.get("status") != "AUTHORIZED"
        or original.get("execution_id") != EXPECTED_EXECUTION_ID
        or original.get("hashes", {}).get("engine_sha256")
        != EXPECTED_ENGINE_SHA256
        or original.get("development_canary", {}).get("status")
        != "PASS"
    ):
        raise RecoveryError(
            "ORIGINAL_RECOVERY_AUTHORIZATION_CONTRACT_FAILURE"
        )
    if (
        role_resume.get("status") != "AUTHORIZED"
        or role_resume.get("execution_id") != EXPECTED_EXECUTION_ID
        or role_resume.get("hashes", {}).get("engine_sha256")
        != EXPECTED_ENGINE_SHA256
        or role_resume.get("development_canary", {}).get("status")
        != "PASS"
        or role_resume.get("role_schema_adapter", {}).get("status")
        != "PASS"
    ):
        raise RecoveryError(
            "ROLE_SCHEMA_RESUME_AUTHORIZATION_CONTRACT_FAILURE"
        )

    failed_stage_raw = str(
        lock.get("role_schema_resume_stage_or_output_path", "")
    ).strip()
    original_stage_raw = str(
        lock.get("role_schema_resume_stage_path", "")
    ).strip()
    if not failed_stage_raw or failed_stage_raw != original_stage_raw:
        raise RecoveryError(
            "ROLE_SCHEMA_FAILED_STAGE_PATH_BINDING_MISMATCH:"
            f"failed={failed_stage_raw!r}:"
            f"original={original_stage_raw!r}"
        )
    failed_stage = Path(failed_stage_raw).expanduser().resolve()
    stage_parent = (
        paths["journal"]
        / "confirmatory_execution"
        / ".recovery_staging"
    ).resolve()
    try:
        failed_stage.relative_to(stage_parent)
    except ValueError as exc:
        raise RecoveryError(
            f"ROLE_SCHEMA_FAILED_STAGE_OUTSIDE_STAGING:{failed_stage}"
        ) from exc
    if not failed_stage.is_dir():
        raise RecoveryError(
            f"ROLE_SCHEMA_FAILED_STAGE_MISSING:{failed_stage}"
        )
    files = sorted(
        str(path.relative_to(failed_stage))
        for path in failed_stage.rglob("*")
        if path.is_file()
    )
    if files:
        raise RecoveryError(
            "ROLE_SCHEMA_FAILED_STAGE_UNEXPECTED_FILES:"
            + json.dumps(files[:50])
        )

    if paths["output"].exists():
        raise RecoveryError(
            f"FINAL_RECOVERY_OUTPUT_ALREADY_EXISTS:{paths['output']}"
        )
    for role in [
        "report",
        "certificate",
        "manifest",
        "evidence_checksums",
        "formula_resume_authorization",
    ]:
        if paths[role].exists():
            raise RecoveryError(
                f"FINAL_FORMULA_RESUME_EVIDENCE_ALREADY_EXISTS:"
                f"{role}:{paths[role]}"
            )

    return {
        "status": "PASS",
        "state_history": states,
        "failure_signature": (
            "CONFIRMATORY_TARGET_HAS_NO_LEGACY_BD_REF00_ID"
        ),
        "original_authorization_sha256": original_sha,
        "role_schema_resume_authorization_sha256": role_resume_sha,
        "failed_stage_path": str(failed_stage),
        "failed_stage_file_count": 0,
        "successful_executions": 0,
        "methods_executed": False,
        "metrics_computed": False,
        "same_execution_id_required": True,
        "new_bt_lock_prohibited": True,
        "prior_authorizations_preserved": True,
        "prior_failed_stages_preserved": True,
    }



def validate_bs_lock(path: Path) -> dict[str, Any]:
    lock = read_json(path)
    expected = {
        "status": "SUCCESS",
        "successful_materializations": 1,
        "confirmatory_seed": EXPECTED_SEED,
        "partition_sha256": EXPECTED_PARTITION_SHA256,
        "package_manifest_sha256": EXPECTED_PACKAGE_MANIFEST_SHA256,
        "package_validated": True,
        "real_package_materialized": True,
        "confirmatory_methods_executed": False,
        "scientific_metrics_computed": False,
        "release_id": EXPECTED_RELEASE_ID,
    }
    for key, value in expected.items():
        if lock.get(key) != value:
            raise RecoveryError(f"BS_LOCK_MISMATCH:{key}:expected={value!r}:observed={lock.get(key)!r}")
    return {"status": "PASS"}


def validate_hash(path: Path, expected: str, role: str) -> None:
    observed = sha256_file(path)
    if observed != expected:
        raise RecoveryError(f"{role}_HASH_MISMATCH:expected={expected}:observed={observed}")


def load_package(paths: dict[str, Path]) -> dict[str, Any]:
    package = paths["package"]
    required = [
        package / "input_package_manifest.json",
        package / "materializer_checksums.sha256",
        package / "shared_pool_feature_matrix.csv.gz",
        package / "shared_pool_role_registry.csv.gz",
        package / "shared_pool_identity_registry.csv.gz",
        package / "target_registry.csv",
        package / "control_registry.csv",
        package / "exact_causal_feature_schema.csv",
    ]
    require_files(required)
    validate_hash(package / "input_package_manifest.json", EXPECTED_PACKAGE_MANIFEST_SHA256, "PACKAGE_MANIFEST")
    validate_hash(package / "shared_pool_feature_matrix.csv.gz", EXPECTED_CONFIRM_SHARED_SHA256, "CONFIRM_SHARED")
    validate_hash(package / "shared_pool_role_registry.csv.gz", EXPECTED_CONFIRM_ROLE_SHA256, "CONFIRM_ROLE")
    validate_hash(package / "shared_pool_identity_registry.csv.gz", EXPECTED_CONFIRM_IDENTITY_SHA256, "CONFIRM_IDENTITY")
    validate_hash(package / "target_registry.csv", EXPECTED_TARGET_REGISTRY_SHA256, "TARGET_REGISTRY")
    validate_hash(package / "control_registry.csv", EXPECTED_CONTROL_REGISTRY_SHA256, "CONTROL_REGISTRY")
    validate_hash(package / "exact_causal_feature_schema.csv", EXPECTED_FEATURE_SCHEMA_SHA256, "FEATURE_SCHEMA")
    checksum_audit = verify_package_checksums(package)
    # Match the frozen engine's read() semantics exactly. ECOD/COPOD use
    # empirical tail probabilities and can react to parser-level changes
    # around equal or nearly equal values.
    pool = pd.read_csv(
        package / "shared_pool_feature_matrix.csv.gz",
        compression="infer",
        low_memory=False,
    )
    roles = pd.read_csv(package / "shared_pool_role_registry.csv.gz", compression="infer", low_memory=False, dtype=str, keep_default_na=False)
    identity = pd.read_csv(package / "shared_pool_identity_registry.csv.gz", compression="infer", low_memory=False, dtype=str, keep_default_na=False)
    targets = pd.read_csv(package / "target_registry.csv", low_memory=False, dtype=str, keep_default_na=False)
    controls = pd.read_csv(package / "control_registry.csv", low_memory=False, dtype=str, keep_default_na=False)
    schema = pd.read_csv(package / "exact_causal_feature_schema.csv", low_memory=False, dtype=str, keep_default_na=False)
    if len(pool) != EXPECTED_POOL_ROWS or len(roles) != EXPECTED_POOL_ROWS or len(identity) != EXPECTED_POOL_ROWS:
        raise RecoveryError("CONFIRM_POOL_ACCOUNTING_MISMATCH")
    if len(targets) != EXPECTED_TARGETS or len(controls) != EXPECTED_CONTROLS or len(schema) != EXPECTED_FEATURES:
        raise RecoveryError("CONFIRM_REGISTRY_ACCOUNTING_MISMATCH")
    if set(text(pool["replicate_id"])) != {EXPECTED_REPLICATE}:
        raise RecoveryError("CONFIRM_REPLICATE_MISMATCH")
    ids = text(pool["evaluation_item_id"])
    if ids.duplicated().any():
        raise RecoveryError("CONFIRM_POOL_DUPLICATE_ITEM_ID")
    for frame, name in [(roles, "ROLES"), (identity, "IDENTITY")]:
        require_columns(frame, {"evaluation_item_id"}, name)
        if set(text(frame["evaluation_item_id"])) != set(ids):
            raise RecoveryError(f"CONFIRM_{name}_ITEM_SET_MISMATCH")
    if set(text(targets["evaluation_item_id"])) & set(text(controls["evaluation_item_id"])):
        raise RecoveryError("TARGET_CONTROL_OVERLAP")
    structural_nan = int(pool[[str(value) for value in schema.sort_values("feature_order")["feature_name"]]].isna().sum().sum())
    if structural_nan != EXPECTED_STRUCTURAL_NAN:
        raise RecoveryError(f"STRUCTURAL_NAN_MISMATCH:expected={EXPECTED_STRUCTURAL_NAN}:observed={structural_nan}")
    return {
        "pool": pool,
        "roles": roles,
        "identity": identity,
        "targets": targets,
        "controls": controls,
        "schema": schema,
        "checksum_audit": checksum_audit,
        "structural_nan": structural_nan,
    }


def feature_specs_from_schema(schema: pd.DataFrame) -> list[tuple[str, str]]:
    local = schema.copy()
    local["feature_order"] = pd.to_numeric(local["feature_order"], errors="raise").astype(int)
    if "model_input" in local.columns:
        local = local.loc[as_bool(local["model_input"])].copy()
    local = local.sort_values("feature_order", kind="mergesort")
    specs = list(zip(text(local["feature_name"]), text(local["transform"])))
    if len(specs) != EXPECTED_FEATURES or len({name for name, _ in specs}) != EXPECTED_FEATURES:
        raise RecoveryError("FEATURE_SPEC_COUNT_OR_UNIQUENESS_FAILURE")
    return [(str(name), str(transform)) for name, transform in specs]


def preprocessing_rows(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path, low_memory=False)
    required = {
        "parameter_order", "source_feature", "transform", "fit_missing_count",
        "fit_median_after_transform", "missing_indicator_appended", "robust_scaler_center",
        "robust_scaler_scale", "effective_model_dimension", "source_feature_count", "fit_rows",
        "post_freeze_edit_allowed", "confirmatory_retuning_allowed",
    }
    require_columns(frame, required, "FROZEN_PREPROCESSING")
    frame["parameter_order"] = pd.to_numeric(frame["parameter_order"], errors="raise").astype(int)
    frame = frame.sort_values("parameter_order", kind="mergesort")
    if len(frame) != EXPECTED_FEATURES:
        raise RecoveryError("PREPROCESSING_ROW_COUNT_MISMATCH")
    if not pd.to_numeric(frame["fit_rows"], errors="raise").eq(542).all():
        raise RecoveryError("PREPROCESSING_FIT_ROWS_MISMATCH")
    if not pd.to_numeric(frame["effective_model_dimension"], errors="raise").eq(EXPECTED_EFFECTIVE_DIMENSION).all():
        raise RecoveryError("PREPROCESSING_EFFECTIVE_DIMENSION_MISMATCH")
    if as_bool(frame["post_freeze_edit_allowed"]).any() or as_bool(frame["confirmatory_retuning_allowed"]).any():
        raise RecoveryError("PREPROCESSING_RETUNING_BOUNDARY_FAILURE")
    rows = []
    for _, row in frame.iterrows():
        rows.append({
            "parameter_order": int(row["parameter_order"]),
            "source_feature": str(row["source_feature"]),
            "transform": str(row["transform"]),
            "fit_missing_count": int(row["fit_missing_count"]),
            "fit_median_after_transform": float(row["fit_median_after_transform"]),
            "missing_indicator_appended": scalar_bool(row["missing_indicator_appended"]),
            "robust_scaler_center": float(row["robust_scaler_center"]),
            "robust_scaler_scale": float(row["robust_scaler_scale"]),
            "effective_model_dimension": int(row["effective_model_dimension"]),
        })
    return rows


def validate_preprocessing(engine: Any, fit: pd.DataFrame, specs: list[tuple[str, str]], frozen_rows: list[dict[str, Any]]) -> dict[str, Any]:
    fit_x_recomputed, observed_rows, names = engine.fit_preprocessor(fit, specs)
    if len(names) != EXPECTED_EFFECTIVE_DIMENSION:
        raise RecoveryError("RECOMPUTED_EFFECTIVE_DIMENSION_MISMATCH")
    observed = {str(row["source_feature"]): row for row in observed_rows}
    frozen = {str(row["source_feature"]): row for row in frozen_rows}
    if set(observed) != set(frozen):
        raise RecoveryError("PREPROCESSING_FEATURE_SET_MISMATCH")
    numeric_fields = ["fit_median_after_transform", "robust_scaler_center", "robust_scaler_scale"]
    exact_fields = ["parameter_order", "transform", "fit_missing_count", "missing_indicator_appended", "effective_model_dimension"]
    max_abs = 0.0
    for name in frozen:
        for field in exact_fields:
            left = observed[name][field]
            right = frozen[name][field]
            if field == "missing_indicator_appended":
                if scalar_bool(left) != scalar_bool(right):
                    raise RecoveryError(f"PREPROCESSING_EXACT_PARITY_FAILURE:{name}:{field}")
            elif left != right:
                raise RecoveryError(f"PREPROCESSING_EXACT_PARITY_FAILURE:{name}:{field}:{left!r}!={right!r}")
        for field in numeric_fields:
            delta = abs(float(observed[name][field]) - float(frozen[name][field]))
            max_abs = max(max_abs, delta)
            if delta > PREPROCESSING_PARAMETER_ATOL:
                raise RecoveryError(f"PREPROCESSING_NUMERIC_PARITY_FAILURE:{name}:{field}:{delta}")
    fit_x_frozen = engine.apply_preprocessor(fit, specs, frozen_rows)
    if fit_x_frozen.shape != (542, EXPECTED_EFFECTIVE_DIMENSION):
        raise RecoveryError(f"FROZEN_FIT_MATRIX_SHAPE_FAILURE:{fit_x_frozen.shape}")
    matrix_delta = float(np.max(np.abs(fit_x_frozen - fit_x_recomputed)))
    if matrix_delta > PREPROCESSING_MATRIX_ATOL:
        raise RecoveryError(
            "FROZEN_RECOMPUTED_FIT_MATRIX_PARITY_FAILURE:"
            f"observed={matrix_delta}:allowed={PREPROCESSING_MATRIX_ATOL}"
        )
    return {
        "status": "PASS",
        "fit_rows": len(fit),
        "source_feature_count": len(specs),
        "effective_model_dimension": fit_x_frozen.shape[1],
        "parameter_max_abs_difference": max_abs,
        "parameter_parity_atol": PREPROCESSING_PARAMETER_ATOL,
        "fit_matrix_max_abs_difference": matrix_delta,
        "fit_matrix_parity_atol": PREPROCESSING_MATRIX_ATOL,
        "fit_matrix_parity_interpretation": (
            "PASS_DECIMAL_SERIALIZATION_ROUNDOFF_ONLY"
            if matrix_delta > PREPROCESSING_PARAMETER_ATOL
            else "PASS_WITHIN_PARAMETER_TOLERANCE"
        ),
    }



def engine_native_preprocessing(
    engine: Any,
    fit: pd.DataFrame,
    specs: list[tuple[str, str]],
    frozen_rows: list[dict[str, Any]],
) -> tuple[np.ndarray, list[dict[str, Any]], list[str], dict[str, Any]]:
    """
    Reproduce the exact preprocessing path used by the frozen BH worker.

    The CSV registry is independently checked against the recomputed
    parameters, but it is not substituted for engine.fit_preprocessor().
    This distinction matters for empirical-CDF methods when decimal
    serialization or a different CSV float parser changes boundary ranks.
    """
    frozen_audit = validate_preprocessing(
        engine,
        fit,
        specs,
        frozen_rows,
    )
    fit_x, execution_rows, effective_names = engine.fit_preprocessor(
        fit,
        specs,
    )
    if fit_x.shape != (542, EXPECTED_EFFECTIVE_DIMENSION):
        raise RecoveryError(
            "ENGINE_NATIVE_FIT_MATRIX_SHAPE_FAILURE:"
            f"{fit_x.shape}"
        )
    if len(execution_rows) != EXPECTED_FEATURES:
        raise RecoveryError(
            "ENGINE_NATIVE_PARAMETER_ROW_COUNT_FAILURE:"
            f"{len(execution_rows)}"
        )
    if len(effective_names) != EXPECTED_EFFECTIVE_DIMENSION:
        raise RecoveryError(
            "ENGINE_NATIVE_EFFECTIVE_NAME_COUNT_FAILURE:"
            f"{len(effective_names)}"
        )

    replayed_fit_x = engine.apply_preprocessor(
        fit,
        specs,
        execution_rows,
    )
    replay_delta = float(
        np.max(np.abs(replayed_fit_x - fit_x))
    )
    if replay_delta > ENGINE_NATIVE_REPLAY_ATOL:
        raise RecoveryError(
            "ENGINE_NATIVE_PREPROCESSOR_SELF_REPLAY_FAILURE:"
            f"observed={replay_delta}:"
            f"allowed={ENGINE_NATIVE_REPLAY_ATOL}"
        )

    parameter_hash = canonical_json_sha256(execution_rows)
    audit = {
        **frozen_audit,
        "execution_policy": PREPROCESSING_EXECUTION_POLICY,
        "frozen_registry_role": FROZEN_REGISTRY_ROLE,
        "numeric_input_parser": NUMERIC_INPUT_PARSER,
        "engine_native_self_replay_max_abs_difference": replay_delta,
        "engine_native_self_replay_atol": ENGINE_NATIVE_REPLAY_ATOL,
        "execution_parameter_semantic_sha256": parameter_hash,
        "execution_parameter_rows": len(execution_rows),
        "effective_feature_names": [
            str(value) for value in effective_names
        ],
    }
    return fit_x, execution_rows, effective_names, audit


def verify_bh_checksum(paths: dict[str, Path]) -> dict[str, Any]:
    require_files([paths["bh_checksum"], paths["bh_certificate"]])
    cert = read_json(paths["bh_certificate"])
    if cert.get("validation_status") != "VALIDATED":
        raise RecoveryError("BH_CERTIFICATE_NOT_VALIDATED")
    entries = {}
    for raw in paths["bh_checksum"].read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        expected, relative = line.split(maxsplit=1)
        entries[relative.strip().lstrip("*")] = expected
    required = [paths["dev_scores"], paths["dev_rankings"], paths["dev_pmvars"]]
    for path in required:
        relative = str(path.relative_to(paths["journal"]))
        expected = entries.get(relative)
        if expected is None:
            raise RecoveryError(f"BH_CHECKSUM_ENTRY_MISSING:{relative}")
        if sha256_file(path) != expected:
            raise RecoveryError(f"BH_OUTPUT_HASH_MISMATCH:{relative}")
    validate_hash(paths["dev_pmvars"], EXPECTED_DEV_PMVARS_REGISTRY_SHA256, "DEV_PMVARS_REGISTRY")
    return {"status": "PASS", "validated_entries": len(required)}


def selected_pmvars_source(paths: dict[str, Path]) -> dict[str, Any]:
    validate_hash(paths["pmvars_source_audit"], EXPECTED_PMVARS_SOURCE_AUDIT_SHA256, "PMVARS_SOURCE_AUDIT")
    audit = pd.read_csv(paths["pmvars_source_audit"], low_memory=False, dtype=str, keep_default_na=False)
    require_columns(audit, {"candidate_path", "candidate_sha256", "record_column", "score_column", "gate_column", "selected"}, "PMVARS_SOURCE_AUDIT")
    selected = audit.loc[as_bool(audit["selected"])].copy()
    if len(selected) != 1:
        raise RecoveryError(f"PMVARS_SELECTED_SOURCE_COUNT_MISMATCH:{len(selected)}")
    row = selected.iloc[0]
    source = Path(str(row["candidate_path"])).expanduser().resolve()
    require_files([source])
    expected_sha = str(row["candidate_sha256"])
    observed_sha = sha256_file(source)
    if observed_sha != expected_sha:
        raise RecoveryError(f"PMVARS_SELECTED_SOURCE_HASH_MISMATCH:expected={expected_sha}:observed={observed_sha}")
    return {
        "path": source,
        "sha256": observed_sha,
        "record_column": str(row["record_column"]),
        "score_column": str(row["score_column"]),
        "gate_column": str(row["gate_column"]),
        "audit": audit,
    }


def validate_exact_formula_sources(
    paths: dict[str, Path],
) -> dict[str, Any]:
    bindings = {
        "core": (paths["core"], EXPECTED_CORE_SHA256),
        "bg_materializer": (
            paths["bg_materializer"],
            EXPECTED_BG_MATERIALIZER_SHA256,
        ),
        "pmvars_generator": (
            paths["pmvars_generator"],
            EXPECTED_PMVARS_GENERATOR_SHA256,
        ),
        "pmvars_generator_frozen": (
            paths["pmvars_generator_frozen"],
            EXPECTED_PMVARS_GENERATOR_SHA256,
        ),
        "stage03": (paths["stage03"], EXPECTED_STAGE03_SHA256),
        "pmvars_output": (
            paths["pmvars_output"],
            EXPECTED_PMVARS_OUTPUT_SHA256,
        ),
        "selected_population": (
            paths["selected_population"],
            EXPECTED_SELECTED_POPULATION_SHA256,
        ),
        "candidate_source": (
            paths["candidate_source"],
            EXPECTED_CANDIDATE_SOURCE_SHA256,
        ),
        "derived_partition": (
            paths["derived_partition"],
            EXPECTED_DERIVED_PARTITION_SHA256,
        ),
        "derived_manifest": (
            paths["derived_manifest"],
            EXPECTED_DERIVED_MANIFEST_SHA256,
        ),
    }
    require_files(path for path, _ in bindings.values())
    observed = {}
    for role, (path, expected) in bindings.items():
        actual = sha256_file(path)
        if actual != expected:
            raise RecoveryError(
                f"FORMULA_SOURCE_HASH_MISMATCH:{role}:"
                f"expected={expected}:observed={actual}"
            )
        observed[role] = {
            "path": str(path),
            "sha256": actual,
        }

    generator_source = paths["pmvars_generator"].read_text(
        encoding="utf-8"
    )
    core_source = paths["core"].read_text(encoding="utf-8")
    generator_contracts = [
        'df["amount_priority_component"] = np.where(',
        'df["amount_primary_flag"]',
        '0.40 * df["amount_view_score"].fillna(0.0)',
    ]
    core_contracts = [
        "def amount_score_from_reference(",
        "0.70 * z_component",
        "0.30 * tail_distance",
        "SCORE_THRESHOLD = 0.75",
        "def formula_parity(",
    ]
    missing_generator = [
        token for token in generator_contracts
        if token not in generator_source
    ]
    missing_core = [
        token for token in core_contracts
        if token not in core_source
    ]
    if missing_generator or missing_core:
        raise RecoveryError(
            "FORMULA_SOURCE_TEXT_CONTRACT_FAILURE:"
            + json.dumps(
                {
                    "generator": missing_generator,
                    "core": missing_core,
                }
            )
        )

    return {
        "status": "PASS",
        "formula_name": TARGET_FORMULA_NAME,
        "formula_expression": TARGET_FORMULA_EXPRESSION,
        "amount_priority_weight": AMOUNT_PRIORITY_WEIGHT,
        "amount_view_score_threshold": (
            AMOUNT_VIEW_SCORE_THRESHOLD
        ),
        "bindings": observed,
        "root_frozen_generator_byte_parity": True,
        "joint_score_used_as_tb00_score": False,
        "selection_score_used_as_tb00_score": False,
    }


def finite_float_ulp(value: float) -> float:
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        return math.inf
    return float(math.ulp(numeric_value))


def numeric_replay_contract(
    feature_name: str,
    package_value: float,
    replay_value: float,
) -> dict[str, Any]:
    left = float(package_value)
    right = float(replay_value)
    if not math.isfinite(left) or not math.isfinite(right):
        return {
            "pass": False,
            "mode": "NONFINITE_REJECT",
            "package_value": left,
            "replay_value": right,
            "absolute_difference": math.inf,
            "relative_difference": math.inf,
            "allowed_absolute_difference": 0.0,
            "ulp_scale": math.inf,
            "ulp_distance_estimate": math.inf,
        }

    delta = abs(left - right)
    scale = max(abs(left), abs(right), 1.0)
    relative = delta / scale

    if feature_name in STRICT_SCORE_DRIVING_FEATURES:
        allowed = TARGET_REPLAY_ATOL
        mode = "STRICT_SCORE_DRIVING_ABSOLUTE"
        passed = delta <= allowed
    elif feature_name in EXACT_INTEGER_REPLAY_FEATURES:
        allowed = 0.0
        mode = "EXACT_INTEGER"
        passed = (
            left.is_integer()
            and right.is_integer()
            and left == right
        )
    elif feature_name in ULP_AWARE_REPLAY_FEATURES:
        ulp_scale = max(
            finite_float_ulp(left),
            finite_float_ulp(right),
        )
        allowed = max(
            TARGET_REPLAY_ATOL,
            FEATURE_REPLAY_ULP_MULTIPLIER * ulp_scale,
        )
        mode = "ULP_AWARE_FLOAT_REPLAY"
        passed = (
            delta <= allowed
            and (
                delta <= TARGET_REPLAY_ATOL
                or relative <= FEATURE_REPLAY_RELATIVE_CAP
            )
        )
    else:
        ulp_scale = max(
            finite_float_ulp(left),
            finite_float_ulp(right),
        )
        allowed = max(
            TARGET_REPLAY_ATOL,
            FEATURE_REPLAY_ULP_MULTIPLIER * ulp_scale,
        )
        mode = "DEFAULT_ULP_AWARE_FLOAT_REPLAY"
        passed = (
            delta <= allowed
            and (
                delta <= TARGET_REPLAY_ATOL
                or relative <= FEATURE_REPLAY_RELATIVE_CAP
            )
        )

    ulp_scale = max(
        finite_float_ulp(left),
        finite_float_ulp(right),
    )
    ulp_distance = (
        delta / ulp_scale
        if math.isfinite(ulp_scale) and ulp_scale > 0.0
        else 0.0
    )

    return {
        "pass": bool(passed),
        "mode": mode,
        "package_value": left,
        "replay_value": right,
        "absolute_difference": float(delta),
        "relative_difference": float(relative),
        "allowed_absolute_difference": float(allowed),
        "ulp_scale": float(ulp_scale),
        "ulp_distance_estimate": float(ulp_distance),
    }


def diagnostic_float_parity(
    left: float,
    right: float,
) -> dict[str, Any]:
    left_value = float(left)
    right_value = float(right)
    delta = abs(left_value - right_value)
    scale = max(abs(left_value), abs(right_value), 1.0)
    relative = delta / scale
    ulp_scale = max(
        finite_float_ulp(left_value),
        finite_float_ulp(right_value),
    )
    allowed = max(
        TARGET_REPLAY_ATOL,
        FEATURE_REPLAY_ULP_MULTIPLIER * ulp_scale,
    )
    passed = (
        delta <= allowed
        and (
            delta <= TARGET_REPLAY_ATOL
            or relative <= FEATURE_REPLAY_RELATIVE_CAP
        )
    )
    return {
        "pass": bool(passed),
        "absolute_difference": float(delta),
        "relative_difference": float(relative),
        "allowed_absolute_difference": float(allowed),
        "ulp_scale": float(ulp_scale),
        "ulp_distance_estimate": float(
            delta / ulp_scale
            if math.isfinite(ulp_scale) and ulp_scale > 0.0
            else 0.0
        ),
    }


def amount_view_score_from_features(
    amount_abs_robust_z: pd.Series,
    amount_prior_percentile: pd.Series,
) -> pd.Series:
    abs_z = pd.to_numeric(
        amount_abs_robust_z,
        errors="coerce",
    )
    percentile = pd.to_numeric(
        amount_prior_percentile,
        errors="coerce",
    )
    tail = (
        2.0 * (percentile - 0.5).abs()
    ).clip(lower=0.0, upper=1.0)
    z_component = (
        1.0
        - np.exp(
            -abs_z.clip(lower=0.0)
            / 3.0
        )
    ).clip(lower=0.0, upper=1.0)
    score = (
        0.70 * z_component
        + 0.30 * tail
    ).where(z_component.notna(), tail)
    return score.clip(lower=0.0, upper=1.0)


def exact_real_row_formula_parity(
    paths: dict[str, Path],
) -> dict[str, Any]:
    stage_columns = [
        "record_id",
        "event_time",
        "event_day",
        "model_eligible_flag",
        "amount_view_available",
        "amount_view_high_score_flag",
        "amount_view_score",
        "amount_abs_robust_z",
        "amount_prior_percentile",
    ]
    output_columns = [
        "record_id",
        "event_time",
        "event_day",
        "amount_view_score",
        "amount_primary_flag",
        "amount_priority_component",
    ]
    stage = pd.read_csv(
        paths["stage03"],
        compression="infer",
        usecols=stage_columns,
        low_memory=False,
    )
    output = pd.read_csv(
        paths["pmvars_output"],
        compression="infer",
        usecols=output_columns,
        low_memory=False,
    )
    stage["record_id"] = text(stage["record_id"])
    output["record_id"] = text(output["record_id"])
    if (
        stage["record_id"].duplicated().any()
        or output["record_id"].duplicated().any()
    ):
        raise RecoveryError(
            "REAL_FORMULA_PARITY_DUPLICATE_RECORD_ID"
        )
    if len(stage) != 55_717 or len(output) != 55_717:
        raise RecoveryError(
            "REAL_FORMULA_PARITY_ROW_COUNT_MISMATCH:"
            f"stage03={len(stage)}:pmvars={len(output)}"
        )
    if set(stage["record_id"]) != set(output["record_id"]):
        raise RecoveryError(
            "REAL_FORMULA_PARITY_RECORD_SET_MISMATCH"
        )

    merged = stage.merge(
        output,
        on="record_id",
        how="inner",
        suffixes=("_stage03", "_pmvars"),
        validate="one_to_one",
    )
    calculated_score = amount_view_score_from_features(
        merged["amount_abs_robust_z"],
        merged["amount_prior_percentile"],
    )
    observed_stage_score = numeric(
        merged["amount_view_score_stage03"]
    )
    eligible = as_bool(
        merged["model_eligible_flag"]
    )
    available = as_bool(
        merged["amount_view_available"]
    )
    compare_mask = eligible & available
    score_delta = (
        calculated_score - observed_stage_score
    ).abs().where(compare_mask)
    score_max = (
        float(score_delta.max())
        if score_delta.notna().any()
        else 0.0
    )
    if score_max > FORMULA_PARITY_ATOL:
        raise RecoveryError(
            "REAL_AMOUNT_VIEW_SCORE_FORMULA_PARITY_FAILURE:"
            f"observed={score_max}:allowed={FORMULA_PARITY_ATOL}"
        )

    expected_primary = (
        eligible
        & as_bool(
            merged["amount_view_high_score_flag"]
        )
    )
    observed_primary = as_bool(
        merged["amount_primary_flag"]
    )
    if not expected_primary.equals(observed_primary):
        mismatch = int((expected_primary != observed_primary).sum())
        raise RecoveryError(
            f"REAL_AMOUNT_PRIMARY_FLAG_PARITY_FAILURE:{mismatch}"
        )

    output_score_delta = (
        observed_stage_score
        - numeric(merged["amount_view_score_pmvars"])
    ).abs()
    output_score_max = float(output_score_delta.max())
    if output_score_max > FORMULA_PARITY_ATOL:
        raise RecoveryError(
            "STAGE03_TO_PMVARS_AMOUNT_SCORE_PARITY_FAILURE:"
            f"{output_score_max}"
        )

    expected_component_observed = pd.Series(
        np.where(
            expected_primary,
            AMOUNT_PRIORITY_WEIGHT
            * observed_stage_score.fillna(0.0),
            0.0,
        ),
        index=merged.index,
        dtype=float,
    )
    expected_component_formula = pd.Series(
        np.where(
            expected_primary,
            AMOUNT_PRIORITY_WEIGHT
            * calculated_score.fillna(0.0),
            0.0,
        ),
        index=merged.index,
        dtype=float,
    )
    actual_component = numeric(
        merged["amount_priority_component"]
    )
    observed_delta = (
        expected_component_observed - actual_component
    ).abs()
    formula_delta = (
        expected_component_formula - actual_component
    ).abs()
    observed_max = float(observed_delta.max())
    formula_max = float(formula_delta.max())
    if observed_max > FORMULA_PARITY_ATOL:
        raise RecoveryError(
            "REAL_AMOUNT_COMPONENT_OBSERVED_SCORE_PARITY_FAILURE:"
            f"{observed_max}"
        )
    if formula_max > FORMULA_PARITY_ATOL:
        raise RecoveryError(
            "REAL_AMOUNT_COMPONENT_FORMULA_PARITY_FAILURE:"
            f"{formula_max}"
        )

    rank_source = pd.DataFrame(
        {
            "record_id": merged["record_id"],
            "event_time": pd.to_datetime(
                merged["event_time_pmvars"],
                errors="raise",
            ),
            "event_day": text(
                merged["event_day_pmvars"]
            ),
            # Scores have already passed the 1e-12 numeric gate.
            # Quantization prevents machine-roundoff-only differences
            # from manufacturing an artificial order mismatch at ties.
            "expected": expected_component_formula.round(12),
            "observed": actual_component.round(12),
        }
    )
    expected_order = (
        rank_source.sort_values(
            [
                "event_day",
                "expected",
                "event_time",
                "record_id",
            ],
            ascending=[True, False, True, True],
            kind="mergesort",
        )["record_id"]
        .tolist()
    )
    observed_order = (
        rank_source.sort_values(
            [
                "event_day",
                "observed",
                "event_time",
                "record_id",
            ],
            ascending=[True, False, True, True],
            kind="mergesort",
        )["record_id"]
        .tolist()
    )
    if expected_order != observed_order:
        raise RecoveryError(
            "REAL_AMOUNT_COMPONENT_RANK_PARITY_FAILURE"
        )

    return {
        "status": "PASS",
        "rows": len(merged),
        "eligible_available_score_rows": int(
            compare_mask.sum()
        ),
        "amount_view_score_formula_max_abs_difference": score_max,
        "stage03_to_pmvars_amount_score_max_abs_difference": (
            output_score_max
        ),
        "amount_primary_flag_exact_parity": True,
        "amount_component_observed_score_max_abs_difference": (
            observed_max
        ),
        "amount_component_formula_max_abs_difference": (
            formula_max
        ),
        "daily_rank_order_parity_at_12_decimals": True,
        "formula_atol": FORMULA_PARITY_ATOL,
        "formula_name": TARGET_FORMULA_NAME,
        "joint_score_used": False,
        "selection_score_used": False,
    }


def build_exact_target_score_bridge(
    paths: dict[str, Path],
    package: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    core = import_module_from_path(
        "pmvars_bt_r1_final_formula_core",
        paths["core"],
        paths["root"],
    )
    core.PARTITION = paths["derived_partition"]
    core.PARTITION_MANIFEST = paths["derived_manifest"]
    context = core.load_development_context()

    partition = pd.read_csv(
        paths["derived_partition"],
        low_memory=False,
    )
    require_columns(
        partition,
        {"user_token", "partition"},
        "DERIVED_PARTITION",
    )
    active_users = set(
        text(
            partition.loc[
                text(partition["partition"])
                .str.lower()
                .eq("development"),
                "user_token",
            ]
        )
    )
    if (
        len(active_users) != EXPECTED_USERS
        or set(context.development_users) != active_users
        or set(context.user_histories) != active_users
        or len(context.eligible_dates) != 28
    ):
        raise RecoveryError(
            "TARGET_REPLAY_DERIVED_CONTEXT_CONTRACT_FAILURE"
        )

    bg = import_module_from_path(
        "pmvars_bt_r1_final_formula_bg",
        paths["bg_materializer"],
        paths["root"],
    )
    stage06 = bg.resolve_first(
        bg.STAGE06_CANDIDATES,
        "Stage-06 baseline source",
    )
    specs = bg.extract_feature_specs(stage06)
    feature_names = [name for name, _ in specs]
    package_names = [
        name
        for name, _ in feature_specs_from_schema(
            package["schema"]
        )
    ]
    if feature_names != package_names:
        raise RecoveryError(
            "TARGET_REPLAY_FEATURE_SCHEMA_MISMATCH"
        )

    selected = pd.read_csv(
        paths["selected_population"],
        compression="infer",
        low_memory=False,
        float_precision="round_trip",
    )
    require_columns(
        selected,
        {
            "comparison_item_id",
            "population_role",
            "user_token",
            "target_event_time",
            "target_type_label",
            "target_transaction_group",
            "target_direction",
            "target_amount_abs",
            "evaluation_sha256",
            "joint_score",
            "difficulty_band",
        },
        "SELECTED_POPULATION",
    )
    selected["comparison_item_id"] = text(
        selected["comparison_item_id"]
    )
    selected_targets = selected.loc[
        text(selected["population_role"]).eq(
            "REGISTERED_S01_TARGET"
        )
    ].copy()
    if (
        len(selected_targets) != EXPECTED_TARGETS
        or selected_targets["comparison_item_id"].duplicated().any()
    ):
        raise RecoveryError(
            "TARGET_REPLAY_SELECTED_TARGET_ACCOUNTING_FAILURE"
        )
    selected_targets = selected_targets.set_index(
        "comparison_item_id",
        drop=False,
    )

    targets = package["targets"].copy()
    pool = package["pool"].copy()
    targets["evaluation_item_id"] = text(
        targets["evaluation_item_id"]
    )
    targets["source_comparison_item_id"] = text(
        targets["source_comparison_item_id"]
    )
    pool["evaluation_item_id"] = text(
        pool["evaluation_item_id"]
    )
    target_pool = targets.merge(
        pool,
        on="evaluation_item_id",
        how="left",
        suffixes=("_registry", ""),
        validate="one_to_one",
    )
    if len(target_pool) != EXPECTED_TARGETS:
        raise RecoveryError(
            "TARGET_REPLAY_PACKAGE_TARGET_MERGE_FAILURE"
        )
    if set(
        target_pool["source_comparison_item_id"]
    ) != set(selected_targets.index):
        raise RecoveryError(
            "TARGET_REPLAY_SELECTED_SOURCE_ID_SET_MISMATCH"
        )

    rows = []
    replay_diagnostics = []
    for item in target_pool.itertuples(index=False):
        source_id = str(item.source_comparison_item_id)
        selected_row = selected_targets.loc[source_id]
        plan = core.PlanSpec(
            scenario_id="S01",
            user_token=str(selected_row["user_token"]),
            target_event_time=pd.Timestamp(
                selected_row["target_event_time"]
            ),
            target_type_label=str(
                selected_row["target_type_label"]
            ),
            target_transaction_group=str(
                selected_row["target_transaction_group"]
            ),
            target_direction=str(
                selected_row["target_direction"]
            ),
            target_amount_abs=float(
                selected_row["target_amount_abs"]
            ),
            precursors=tuple(),
        )
        evaluation = core.evaluate_plan(context, plan)
        if (
            evaluation.get("valid_uncensored_state") is not True
            or evaluation.get("candidate_rule_pass") is not True
            or str(evaluation.get("evaluation_sha256", ""))
            != str(selected_row["evaluation_sha256"])
        ):
            raise RecoveryError(
                "TARGET_REPLAY_EVALUATION_CONTRACT_FAILURE:"
                + source_id
            )
        amount_state = evaluation["amount_state"]
        type_state = evaluation["type_state"]
        flow_state = evaluation["flow_state"]
        temporal_state = evaluation["temporal_state"]
        if (
            amount_state.get("high") is not True
            or type_state.get("high") is not True
            or flow_state.get("high") is True
            or temporal_state.get("strong") is True
            or flow_state.get("rapid_cashout") is True
        ):
            raise RecoveryError(
                "TARGET_REPLAY_S01_VIEW_GATE_FAILURE:"
                + source_id
            )

        amount_score = float(amount_state["score"])
        if (
            not np.isfinite(amount_score)
            or amount_score < AMOUNT_VIEW_SCORE_THRESHOLD
            - TARGET_REPLAY_ATOL
        ):
            raise RecoveryError(
                "TARGET_REPLAY_AMOUNT_SCORE_OR_HIGH_FAILURE:"
                + source_id
            )

        package_formula_score = float(
            amount_view_score_from_features(
                pd.Series(
                    [getattr(item, "amount_abs_robust_z")]
                ),
                pd.Series(
                    [getattr(item, "amount_prior_percentile")]
                ),
            ).iloc[0]
        )
        formula_delta = abs(
            package_formula_score - amount_score
        )
        if formula_delta > TARGET_REPLAY_ATOL:
            raise RecoveryError(
                "TARGET_REPLAY_PACKAGE_FORMULA_PARITY_FAILURE:"
                f"{source_id}:{formula_delta}"
            )

        material = bg.materialize_plan_features(
            core,
            context,
            selected_row,
            specs,
        )
        if str(material["evaluation_sha256"]) != str(
            selected_row["evaluation_sha256"]
        ):
            raise RecoveryError(
                "TARGET_REPLAY_MATERIALIZER_HASH_FAILURE:"
                + source_id
            )
        feature_deltas = {}
        feature_contracts = {}
        for name in feature_names:
            package_value = getattr(item, name)
            replay_value = material[name]

            if name in STRUCTURAL_MISSING_FEATURES:
                if not (
                    pd.isna(package_value)
                    and pd.isna(replay_value)
                ):
                    raise RecoveryError(
                        "TARGET_REPLAY_STRUCTURAL_MISSINGNESS_FAILURE:"
                        f"{source_id}:{name}:"
                        f"package={package_value!r}:"
                        f"replay={replay_value!r}"
                    )
                contract = {
                    "pass": True,
                    "mode": "EXACT_STRUCTURAL_MISSINGNESS",
                    "package_value": None,
                    "replay_value": None,
                    "absolute_difference": 0.0,
                    "relative_difference": 0.0,
                    "allowed_absolute_difference": 0.0,
                    "ulp_scale": 0.0,
                    "ulp_distance_estimate": 0.0,
                }
            elif pd.isna(package_value) and pd.isna(replay_value):
                contract = {
                    "pass": True,
                    "mode": "EXACT_MATCHED_MISSINGNESS",
                    "package_value": None,
                    "replay_value": None,
                    "absolute_difference": 0.0,
                    "relative_difference": 0.0,
                    "allowed_absolute_difference": 0.0,
                    "ulp_scale": 0.0,
                    "ulp_distance_estimate": 0.0,
                }
            elif pd.isna(package_value) or pd.isna(replay_value):
                raise RecoveryError(
                    "TARGET_REPLAY_FEATURE_MISSINGNESS_MISMATCH:"
                    f"{source_id}:{name}:"
                    f"package={package_value!r}:"
                    f"replay={replay_value!r}"
                )
            else:
                contract = numeric_replay_contract(
                    name,
                    float(package_value),
                    float(replay_value),
                )

            feature_contracts[name] = contract
            feature_deltas[name] = float(
                contract["absolute_difference"]
            )
            if contract["pass"] is not True:
                raise RecoveryError(
                    "TARGET_REPLAY_FEATURE_PARITY_FAILURE:"
                    f"{source_id}:{name}:"
                    + json.dumps(
                        contract,
                        sort_keys=True,
                        default=str,
                    )
                )

        target_score = (
            AMOUNT_PRIORITY_WEIGHT * amount_score
        )
        selected_joint = float(selected_row["joint_score"])
        observed_joint = float(evaluation["joint_score"])
        joint_contract = diagnostic_float_parity(
            selected_joint,
            observed_joint,
        )
        joint_delta = float(
            joint_contract["absolute_difference"]
        )
        if joint_contract["pass"] is not True:
            raise RecoveryError(
                "TARGET_REPLAY_JOINT_DIAGNOSTIC_PARITY_FAILURE:"
                f"{source_id}:"
                + json.dumps(
                    joint_contract,
                    sort_keys=True,
                )
            )

        rows.append(
            {
                "evaluation_item_id": str(
                    item.evaluation_item_id
                ),
                "source_comparison_item_id": source_id,
                "pmvars_target_formula_score": target_score,
                "amount_view_score": amount_score,
                "amount_primary_flag": True,
                "formula_name": TARGET_FORMULA_NAME,
                "formula_source_generator_sha256": (
                    EXPECTED_PMVARS_GENERATOR_SHA256
                ),
                "formula_source_core_sha256": (
                    EXPECTED_CORE_SHA256
                ),
                "evaluation_sha256": str(
                    selected_row["evaluation_sha256"]
                ),
                "difficulty_band": str(
                    selected_row["difficulty_band"]
                ),
            }
        )
        replay_diagnostics.append(
            {
                "evaluation_item_id": str(
                    item.evaluation_item_id
                ),
                "source_comparison_item_id": source_id,
                "evaluation_hash_parity": True,
                "amount_high": True,
                "type_high": True,
                "flow_high": False,
                "temporal_strong": False,
                "rapid_cashout": False,
                "amount_view_score": amount_score,
                "target_formula_score": target_score,
                "package_formula_max_abs_difference": (
                    formula_delta
                ),
                "feature_max_abs_difference": max(
                    feature_deltas.values()
                ),
                "feature_max_relative_difference": max(
                    float(contract["relative_difference"])
                    for contract in feature_contracts.values()
                ),
                "feature_max_ulp_distance_estimate": max(
                    float(contract["ulp_distance_estimate"])
                    for contract in feature_contracts.values()
                ),
                "ulp_aware_feature_count": int(
                    sum(
                        str(contract["mode"]).endswith(
                            "ULP_AWARE_FLOAT_REPLAY"
                        )
                        for contract in feature_contracts.values()
                    )
                ),
                "feature_contracts": feature_contracts,
                "joint_score_diagnostic_difference": (
                    joint_delta
                ),
                "joint_score_diagnostic_contract": (
                    joint_contract
                ),
                "joint_score_used_as_tb00_score": False,
                "selection_score_used_as_tb00_score": False,
            }
        )

    bridge = pd.DataFrame(rows).sort_values(
        "evaluation_item_id",
        kind="mergesort",
    ).reset_index(drop=True)
    if (
        len(bridge) != EXPECTED_TARGETS
        or bridge["evaluation_item_id"].duplicated().any()
        or not np.isfinite(
            bridge["pmvars_target_formula_score"]
            .to_numpy(dtype=float)
        ).all()
    ):
        raise RecoveryError(
            "TARGET_FORMULA_BRIDGE_ACCOUNTING_FAILURE"
        )
    hard = int(
        bridge["difficulty_band"].eq("HARD").sum()
    )
    moderate = int(
        bridge["difficulty_band"].eq("MODERATE").sum()
    )
    if hard != EXPECTED_HARD or moderate != EXPECTED_MODERATE:
        raise RecoveryError(
            "TARGET_FORMULA_BRIDGE_DIFFICULTY_COUNT_FAILURE"
        )

    diagnostic = pd.DataFrame(replay_diagnostics)
    return bridge, {
        "status": "PASS",
        "target_rows": len(bridge),
        "hard_targets": hard,
        "moderate_targets": moderate,
        "evaluation_hash_parity_rows": len(bridge),
        "amount_high_rows": len(bridge),
        "type_high_rows": len(bridge),
        "forbidden_flow_high_rows": 0,
        "forbidden_temporal_strong_rows": 0,
        "rapid_cashout_rows": 0,
        "formula_name": TARGET_FORMULA_NAME,
        "formula_expression": TARGET_FORMULA_EXPRESSION,
        "amount_priority_weight": AMOUNT_PRIORITY_WEIGHT,
        "maximum_package_formula_difference": float(
            diagnostic[
                "package_formula_max_abs_difference"
            ].max()
        ),
        "maximum_feature_difference": float(
            diagnostic["feature_max_abs_difference"].max()
        ),
        "maximum_feature_relative_difference": float(
            diagnostic[
                "feature_max_relative_difference"
            ].max()
        ),
        "maximum_feature_ulp_distance_estimate": float(
            diagnostic[
                "feature_max_ulp_distance_estimate"
            ].max()
        ),
        "ulp_aware_feature_contract": {
            "absolute_floor": TARGET_REPLAY_ATOL,
            "ulp_multiplier": FEATURE_REPLAY_ULP_MULTIPLIER,
            "relative_cap": FEATURE_REPLAY_RELATIVE_CAP,
            "strict_score_driving_features": sorted(
                STRICT_SCORE_DRIVING_FEATURES
            ),
            "exact_integer_features": sorted(
                EXACT_INTEGER_REPLAY_FEATURES
            ),
            "ulp_aware_features": sorted(
                ULP_AWARE_REPLAY_FEATURES
            ),
            "structural_missing_features": sorted(
                STRUCTURAL_MISSING_FEATURES
            ),
        },
        "maximum_joint_diagnostic_difference": float(
            diagnostic[
                "joint_score_diagnostic_difference"
            ].max()
        ),
        "target_score_min": float(
            bridge["pmvars_target_formula_score"].min()
        ),
        "target_score_max": float(
            bridge["pmvars_target_formula_score"].max()
        ),
        "target_score_semantic_sha256": canonical_frame_hash(
            bridge,
            ["evaluation_item_id"],
        ),
        "diagnostic_rows": replay_diagnostics,
        "joint_score_used_as_tb00_score": False,
        "selection_score_used_as_tb00_score": False,
        "confirmatory_refit_performed": False,
        "post_freeze_tuning_performed": False,
    }


def validate_confirmatory_role_schema(
    package: dict[str, Any],
) -> dict[str, Any]:
    roles = package["roles"].copy()
    targets = package["targets"].copy()
    controls = package["controls"].copy()

    for frame in [roles, targets, controls]:
        frame["evaluation_item_id"] = text(
            frame["evaluation_item_id"]
        )

    require_columns(
        roles,
        {
            "replicate_id",
            "evaluation_item_id",
            "record_id",
            "source_comparison_item_id",
            "population_role",
        },
        "CONFIRM_ROLE_REGISTRY",
    )
    if roles["evaluation_item_id"].duplicated().any():
        raise RecoveryError(
            "CONFIRM_ROLE_REGISTRY_DUPLICATE_ITEM_ID"
        )

    observed_counts = {
        str(key): int(value)
        for key, value in roles["population_role"]
        .value_counts(dropna=False)
        .to_dict()
        .items()
    }
    if observed_counts != NATIVE_ROLE_COUNTS:
        raise RecoveryError(
            "CONFIRM_NATIVE_ROLE_COUNTS_MISMATCH:"
            f"expected={NATIVE_ROLE_COUNTS}:"
            f"observed={observed_counts}"
        )

    unknown = sorted(
        set(text(roles["population_role"]))
        - set(NATIVE_TO_SEMANTIC_ROLE)
    )
    if unknown:
        raise RecoveryError(
            "CONFIRM_NATIVE_ROLE_UNKNOWN_LABELS:"
            + json.dumps(unknown)
        )

    target_ids = set(text(targets["evaluation_item_id"]))
    control_ids = set(text(controls["evaluation_item_id"]))
    if target_ids & control_ids:
        raise RecoveryError(
            "CONFIRM_TARGET_CONTROL_ID_OVERLAP"
        )

    role_target_ids = set(
        text(
            roles.loc[
                roles["population_role"].eq(
                    "REGISTERED_TARGET"
                ),
                "evaluation_item_id",
            ]
        )
    )
    role_control_ids = set(
        text(
            roles.loc[
                roles["population_role"].eq(
                    "MATCHED_CONTROL"
                ),
                "evaluation_item_id",
            ]
        )
    )
    role_background_ids = set(
        text(
            roles.loc[
                roles["population_role"].eq(
                    "ELIGIBLE_BACKGROUND"
                ),
                "evaluation_item_id",
            ]
        )
    )

    if target_ids != role_target_ids:
        raise RecoveryError(
            "CONFIRM_TARGET_ROLE_MEMBERSHIP_MISMATCH"
        )
    if control_ids != role_control_ids:
        raise RecoveryError(
            "CONFIRM_CONTROL_ROLE_MEMBERSHIP_MISMATCH"
        )
    if (
        role_background_ids & target_ids
        or role_background_ids & control_ids
    ):
        raise RecoveryError(
            "CONFIRM_BACKGROUND_TARGET_CONTROL_OVERLAP"
        )

    all_role_ids = set(text(roles["evaluation_item_id"]))
    if (
        role_background_ids | target_ids | control_ids
    ) != all_role_ids:
        raise RecoveryError(
            "CONFIRM_ROLE_PARTITION_COVERAGE_FAILURE"
        )

    target_sources = text(
        roles.loc[
            roles["population_role"].eq("REGISTERED_TARGET"),
            "source_comparison_item_id",
        ]
    )
    control_sources = text(
        roles.loc[
            roles["population_role"].eq("MATCHED_CONTROL"),
            "source_comparison_item_id",
        ]
    )
    if target_sources.eq("").any() or control_sources.eq("").any():
        raise RecoveryError(
            "CONFIRM_TARGET_CONTROL_SOURCE_ID_MISSING"
        )

    semantic = roles["population_role"].map(
        NATIVE_TO_SEMANTIC_ROLE
    )
    if semantic.isna().any():
        raise RecoveryError(
            "CONFIRM_ROLE_SEMANTIC_MAPPING_FAILURE"
        )
    semantic_counts = {
        str(key): int(value)
        for key, value in semantic.value_counts().to_dict().items()
    }
    expected_semantic_counts = {
        NATIVE_TO_SEMANTIC_ROLE[key]: value
        for key, value in NATIVE_ROLE_COUNTS.items()
    }
    if semantic_counts != expected_semantic_counts:
        raise RecoveryError(
            "CONFIRM_SEMANTIC_ROLE_COUNTS_MISMATCH:"
            f"expected={expected_semantic_counts}:"
            f"observed={semantic_counts}"
        )

    mapping_rows = [
        {
            "native_population_role": native,
            "semantic_execution_role": semantic_role,
            "row_count": NATIVE_ROLE_COUNTS[native],
            "mapping_scope": "TEMPORARY_EXECUTION_VIEW_ONLY",
            "package_modified": False,
        }
        for native, semantic_role in (
            NATIVE_TO_SEMANTIC_ROLE.items()
        )
    ]

    return {
        "status": "PASS",
        "native_role_counts": observed_counts,
        "semantic_role_counts": semantic_counts,
        "target_membership_exact": True,
        "control_membership_exact": True,
        "role_partition_complete": True,
        "source_comparison_ids_present": True,
        "package_modified": False,
        "mapping_scope": "TEMPORARY_EXECUTION_VIEW_ONLY",
        "mapping_rows": mapping_rows,
        "target_item_set_sha256": canonical_json_sha256(
            sorted(target_ids)
        ),
        "control_item_set_sha256": canonical_json_sha256(
            sorted(control_ids)
        ),
        "background_item_set_sha256": canonical_json_sha256(
            sorted(role_background_ids)
        ),
    }


def build_confirmatory_pmvars(
    paths: dict[str, Path],
    package: dict[str, Any],
    target_bridge: pd.DataFrame | None = None,
    target_bridge_audit: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    pool = package["pool"].copy()
    roles = package["roles"].copy()
    targets = package["targets"].copy()
    controls = package["controls"].copy()

    role_schema = validate_confirmatory_role_schema(package)
    if target_bridge is None or target_bridge_audit is None:
        target_bridge, target_bridge_audit = (
            build_exact_target_score_bridge(paths, package)
        )

    for frame in [pool, roles, targets, controls]:
        frame["evaluation_item_id"] = text(
            frame["evaluation_item_id"]
        )

    roles["semantic_execution_role"] = (
        roles["population_role"].map(
            NATIVE_TO_SEMANTIC_ROLE
        )
    )
    if roles["semantic_execution_role"].isna().any():
        raise RecoveryError(
            "CONFIRM_ROLE_SEMANTIC_VIEW_MISSING"
        )

    source_binding = selected_pmvars_source(paths)
    source_path = source_binding["path"]
    record_column = source_binding["record_column"]
    score_column = source_binding["score_column"]
    gate_column = source_binding["gate_column"]
    if score_column != "amount_priority_component":
        raise RecoveryError(
            "FROZEN_PMVARS_SOURCE_SCORE_COLUMN_NOT_AMOUNT_COMPONENT:"
            + score_column
        )
    usecols = [record_column, score_column] + (
        [gate_column] if gate_column else []
    )
    source = pd.read_csv(
        source_path,
        compression="infer",
        usecols=usecols,
        low_memory=False,
    )
    source["record_id"] = text(source[record_column])
    source["reference_score_raw"] = pd.to_numeric(
        source[score_column],
        errors="coerce",
    )
    source["reference_admitted"] = (
        source[gate_column].map(scalar_bool)
        if gate_column
        else source["reference_score_raw"].notna()
    )

    background = roles.loc[
        roles["population_role"].eq(
            "ELIGIBLE_BACKGROUND"
        )
    ].copy()
    background_ids = set(text(background["record_id"]))
    source = source.loc[
        source["record_id"].isin(background_ids)
    ].copy()
    source = (
        source.sort_values(
            [
                "record_id",
                "reference_admitted",
                "reference_score_raw",
            ],
            ascending=[True, False, False],
            kind="mergesort",
        )
        .drop_duplicates("record_id")
    )
    if not source["reference_score_raw"].notna().any():
        raise RecoveryError(
            "CONFIRM_PMVARS_SOURCE_HAS_NO_OVERLAPPING_FINITE_SCORES"
        )

    validate_hash(
        paths["bd_rankings"],
        EXPECTED_BD_RANKINGS_SHA256,
        "BD_RANKINGS",
    )
    bd = pd.read_csv(
        paths["bd_rankings"],
        compression="infer",
        low_memory=False,
    )
    require_columns(
        bd,
        {"method_id", "comparison_item_id", "method_score"},
        "BD_RANKINGS",
    )
    bd = bd.loc[
        text(bd["method_id"]).eq("REF00"),
        ["comparison_item_id", "method_score"],
    ].copy()
    bd["method_score"] = pd.to_numeric(
        bd["method_score"],
        errors="raise",
    )
    if len(bd) != 86:
        raise RecoveryError(
            "BD_REF00_FLOOR_SCALE_ACCOUNTING_MISMATCH"
        )

    target_bridge = target_bridge.copy()
    target_bridge["evaluation_item_id"] = text(
        target_bridge["evaluation_item_id"]
    )
    target_map = target_bridge.set_index(
        "evaluation_item_id"
    )["pmvars_target_formula_score"].to_dict()

    finite = (
        source["reference_score_raw"]
        .dropna()
        .astype(float)
        .tolist()
        + bd["method_score"].astype(float).tolist()
    )
    minimum = min(finite)
    floor = minimum - max(1.0, abs(minimum) * 0.01)

    role_view = roles[
        [
            "replicate_id",
            "evaluation_item_id",
            "record_id",
            "source_comparison_item_id",
            "population_role",
            "semantic_execution_role",
        ]
    ].copy()
    role_view["record_id"] = text(role_view["record_id"])
    role_view["source_comparison_item_id"] = text(
        role_view["source_comparison_item_id"]
    )
    role_view["expected_admission"] = (
        role_view["population_role"].eq(
            "REGISTERED_TARGET"
        )
    )
    merged = role_view.merge(
        source[
            [
                "record_id",
                "reference_score_raw",
                "reference_admitted",
            ]
        ],
        on="record_id",
        how="left",
        validate="many_to_one",
    )

    scores = []
    admitted = []
    score_source = []
    target_formula_name = []
    for _, row in merged.iterrows():
        native_role = str(row["population_role"])
        evaluation_item_id = str(row["evaluation_item_id"])
        if native_role == "ELIGIBLE_BACKGROUND":
            valid = (
                scalar_bool(row["reference_admitted"])
                and pd.notna(row["reference_score_raw"])
            )
            scores.append(
                float(row["reference_score_raw"])
                if valid
                else float(floor)
            )
            admitted.append(bool(valid))
            score_source.append(
                "REAL_AUTHORITATIVE_AMOUNT_PRIORITY_COMPONENT"
                if valid
                else "REAL_NON_ADMITTED_OR_UNSCORED_FLOOR"
            )
            target_formula_name.append("")
        elif native_role == "REGISTERED_TARGET":
            if evaluation_item_id not in target_map:
                raise RecoveryError(
                    "REGISTERED_TARGET_LACKS_EXACT_FORMULA_SCORE:"
                    + evaluation_item_id
                )
            scores.append(float(target_map[evaluation_item_id]))
            admitted.append(True)
            score_source.append(
                TARGET_SCORE_SOURCE_LABEL
            )
            target_formula_name.append(TARGET_FORMULA_NAME)
        elif native_role == "MATCHED_CONTROL":
            scores.append(float(floor))
            admitted.append(False)
            score_source.append(
                "REGISTERED_FAIL_CLOSED_CONTROL"
            )
            target_formula_name.append("")
        else:
            raise RecoveryError(
                f"UNKNOWN_CONFIRMATORY_NATIVE_ROLE:{native_role}"
            )

    registry = pd.DataFrame(
        {
            "replicate_id": text(merged["replicate_id"]),
            "evaluation_item_id": text(
                merged["evaluation_item_id"]
            ),
            "pmvars_reference_score": scores,
            "pmvars_reference_admitted": admitted,
            "pmvars_score_source": score_source,
            "native_population_role": text(
                merged["population_role"]
            ),
            "semantic_execution_role": text(
                merged["semantic_execution_role"]
            ),
            "target_formula_name": target_formula_name,
        }
    ).sort_values(
        ["replicate_id", "evaluation_item_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    if (
        len(registry) != EXPECTED_POOL_ROWS
        or registry["evaluation_item_id"].duplicated().any()
    ):
        raise RecoveryError(
            "CONFIRM_PMVARS_REGISTRY_ACCOUNTING_FAILURE"
        )
    if not np.isfinite(
        pd.to_numeric(
            registry["pmvars_reference_score"],
            errors="raise",
        ).to_numpy(dtype=float)
    ).all():
        raise RecoveryError(
            "CONFIRM_PMVARS_REGISTRY_NONFINITE_SCORE"
        )

    target_rows = registry.loc[
        registry["native_population_role"].eq(
            "REGISTERED_TARGET"
        )
    ]
    control_rows = registry.loc[
        registry["native_population_role"].eq(
            "MATCHED_CONTROL"
        )
    ]
    if (
        len(target_rows) != EXPECTED_TARGETS
        or not target_rows[
            "pmvars_reference_admitted"
        ].map(scalar_bool).all()
        or set(target_rows["pmvars_score_source"])
        != {TARGET_SCORE_SOURCE_LABEL}
        or set(target_rows["target_formula_name"])
        != {TARGET_FORMULA_NAME}
    ):
        raise RecoveryError(
            "CONFIRM_PMVARS_TARGET_FORMULA_CONTRACT_FAILURE"
        )
    if (
        len(control_rows) != EXPECTED_CONTROLS
        or control_rows[
            "pmvars_reference_admitted"
        ].map(scalar_bool).any()
        or set(control_rows["pmvars_score_source"])
        != {"REGISTERED_FAIL_CLOSED_CONTROL"}
        or not np.allclose(
            pd.to_numeric(
                control_rows["pmvars_reference_score"],
                errors="raise",
            ).to_numpy(dtype=float),
            float(floor),
            rtol=0.0,
            atol=0.0,
        )
    ):
        raise RecoveryError(
            "CONFIRM_PMVARS_CONTROL_CONTRACT_FAILURE"
        )

    source_audit = source_binding["audit"].copy()
    source_audit["selected_floor_score"] = floor
    source_audit[
        "confirmatory_background_unique_ids"
    ] = len(background_ids)
    source_audit[
        "confirmatory_reference_scored_ids"
    ] = int(source["reference_score_raw"].notna().sum())
    source_audit[
        "confirmatory_reference_admitted_ids"
    ] = int(
        source["reference_admitted"].map(scalar_bool).sum()
    )
    source_audit[
        "confirmatory_target_formula_name"
    ] = TARGET_FORMULA_NAME
    source_audit[
        "confirmatory_target_formula_generator_sha256"
    ] = EXPECTED_PMVARS_GENERATOR_SHA256
    source_audit[
        "confirmatory_target_formula_core_sha256"
    ] = EXPECTED_CORE_SHA256

    audit = {
        "status": "PASS",
        "floor_score": float(floor),
        "background_rows": EXPECTED_BACKGROUND,
        "target_rows": EXPECTED_TARGETS,
        "control_rows": EXPECTED_CONTROLS,
        "selected_source_path": str(source_path),
        "selected_source_sha256": source_binding["sha256"],
        "selected_score_column": score_column,
        "target_score_formula": target_bridge_audit,
        "role_schema_adapter": role_schema,
        "package_modified": False,
        "role_mapping_scope": (
            "TEMPORARY_EXECUTION_VIEW_ONLY"
        ),
        "joint_score_used_as_tb00_score": False,
        "selection_score_used_as_tb00_score": False,
        "confirmatory_refit_performed": False,
        "post_freeze_tuning_performed": False,
        "target_score_source_label": TARGET_SCORE_SOURCE_LABEL,
        "registry_rows": len(registry),
        "registry_semantic_sha256": canonical_frame_hash(
            registry,
            [
                "replicate_id",
                "evaluation_item_id",
            ],
        ),
        "target_formula_source_rows": int(
            registry["pmvars_score_source"]
            .eq(TARGET_SCORE_SOURCE_LABEL)
            .sum()
        ),
        "legacy_bd_target_source_rows": int(
            registry["pmvars_score_source"]
            .eq("BD_REF00_CONTROLLED_SCORE")
            .sum()
        ),
    }
    if (
        audit["target_formula_source_rows"]
        != EXPECTED_TARGETS
        or audit["legacy_bd_target_source_rows"] != 0
    ):
        raise RecoveryError(
            "CONFIRM_PMVARS_TARGET_SOURCE_ACCOUNTING_FAILURE:"
            + json.dumps(audit, sort_keys=True, default=str)
        )
    return registry, source_audit, audit



def make_score_frame(frame: pd.DataFrame, method_id: str, values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "replicate_id": EXPECTED_REPLICATE,
        "method_id": method_id,
        "method_name": METHOD_NAMES[method_id],
        "evaluation_item_id": text(frame["evaluation_item_id"]),
        "record_id": text(frame["record_id"]),
        "user_token": text(frame["user_token"]),
        "event_time": pd.to_datetime(frame["event_time"], errors="raise"),
        "event_day": text(frame["event_day"]),
        "method_score": np.asarray(values, dtype=float),
    })


def run_worker(
    root: Path,
    mode: str,
    pmvars_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    paths = paths_for(root)
    package = load_package(paths)
    engine = import_module_from_path(
        f"pmvars_bt_r1_worker_{mode.lower()}",
        paths["engine"],
        root,
    )

    schema = package["schema"]
    specs = feature_specs_from_schema(schema)
    engine_specs = engine.feature_specs()
    if specs != engine_specs:
        raise RecoveryError(
            "ENGINE_CONFIRM_FEATURE_SPEC_PARITY_FAILURE:"
            f"{engine_specs}!={specs}"
        )

    # Exact frozen-engine read semantics. Do not use float_precision=round_trip.
    fit = engine.read(paths["fit"])
    frozen_rows = preprocessing_rows(paths["bk_preprocessing"])
    (
        fit_x,
        execution_rows,
        effective_names,
        preprocessing_audit,
    ) = engine_native_preprocessing(
        engine,
        fit,
        specs,
        frozen_rows,
    )

    evaluation = package["pool"].copy()
    pmvars = engine.read(pmvars_path)
    evaluation["evaluation_item_id"] = text(
        evaluation["evaluation_item_id"]
    )
    pmvars["evaluation_item_id"] = text(
        pmvars["evaluation_item_id"]
    )
    evaluation = evaluation.merge(
        pmvars[
            [
                "evaluation_item_id",
                "pmvars_reference_score",
                "pmvars_reference_admitted",
            ]
        ],
        on="evaluation_item_id",
        how="left",
        validate="one_to_one",
    )
    if evaluation[
        ["pmvars_reference_score", "pmvars_reference_admitted"]
    ].isna().any().any():
        raise RecoveryError("WORKER_PMVARS_MERGE_MISSING")

    eval_x = engine.apply_preprocessor(
        evaluation,
        specs,
        execution_rows,
    )
    if (
        fit_x.shape != (542, EXPECTED_EFFECTIVE_DIMENSION)
        or eval_x.shape
        != (EXPECTED_POOL_ROWS, EXPECTED_EFFECTIVE_DIMENSION)
    ):
        raise RecoveryError(
            "WORKER_MATRIX_SHAPE_FAILURE:"
            f"fit={fit_x.shape}:eval={eval_x.shape}"
        )

    if mode == "REVERSED_INPUT":
        order = np.arange(len(evaluation) - 1, -1, -1)
        evaluation = evaluation.iloc[order].reset_index(drop=True)
        eval_x = eval_x[order]
    elif mode not in {"PRIMARY_A", "PRIMARY_B"}:
        raise RecoveryError(f"UNKNOWN_WORKER_MODE:{mode}")

    score_parts = []
    run_rows = []
    for method_id in EXPECTED_METHODS:
        values, run = engine.score_method(
            method_id,
            fit_x,
            eval_x,
            evaluation,
            evaluation["pmvars_reference_score"],
            EXPECTED_SEED,
        )
        score_parts.append(
            make_score_frame(evaluation, method_id, values)
        )
        run_rows.append(
            {
                "replicate_id": EXPECTED_REPLICATE,
                "run_mode": mode,
                "method_id": method_id,
                "method_name": METHOD_NAMES[method_id],
                "fit_rows": len(fit),
                "evaluation_rows": len(evaluation),
                "source_feature_count": EXPECTED_FEATURES,
                "effective_model_dimension": (
                    EXPECTED_EFFECTIVE_DIMENSION
                ),
                "runtime_seconds": float(run["runtime_seconds"]),
                "peak_memory_mb": float(run["peak_memory_mb"]),
                "parameters_json": str(run["parameters_json"]),
                "network_attempt_count": int(
                    len(engine.NETWORK_ATTEMPTS)
                ),
                "preprocessing_execution_policy": (
                    PREPROCESSING_EXECUTION_POLICY
                ),
                "preprocessing_parameter_semantic_sha256": (
                    preprocessing_audit[
                        "execution_parameter_semantic_sha256"
                    ]
                ),
                "numeric_input_parser": NUMERIC_INPUT_PARSER,
            }
        )

    scores = (
        pd.concat(score_parts, ignore_index=True)
        .sort_values(
            ["method_id", "evaluation_item_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    rankings = (
        engine.rank_scores(scores)
        .sort_values(
            ["method_id", "evaluation_item_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv_atomic(
        output_dir / f"{mode}_scores.csv.gz",
        scores,
    )
    write_csv_atomic(
        output_dir / f"{mode}_rankings.csv.gz",
        rankings,
    )
    write_csv_atomic(
        output_dir / f"{mode}_runs.csv",
        pd.DataFrame(run_rows),
    )
    write_csv_atomic(
        output_dir / f"{mode}_execution_preprocessing_parameters.csv",
        pd.DataFrame(execution_rows),
    )
    write_json_atomic(
        output_dir / f"{mode}_execution_preprocessing_audit.json",
        preprocessing_audit,
    )

    report = {
        "status": "PASS",
        "mode": mode,
        "score_rows": len(scores),
        "ranking_rows": len(rankings),
        "network_attempt_count": int(
            len(engine.NETWORK_ATTEMPTS)
        ),
        "engine_sha256": sha256_file(paths["engine"]),
        "preprocessing_execution_policy": (
            PREPROCESSING_EXECUTION_POLICY
        ),
        "preprocessing_parameter_semantic_sha256": (
            preprocessing_audit[
                "execution_parameter_semantic_sha256"
            ]
        ),
        "numeric_input_parser": NUMERIC_INPUT_PARSER,
        "effective_feature_names": effective_names,
    }
    write_json_atomic(
        output_dir / f"{mode}_worker.json",
        report,
    )
    return report


def worker_command(script: Path, root: Path, mode: str, pmvars_path: Path, output_dir: Path) -> list[str]:
    return [
        sys.executable,
        str(script),
        "worker",
        "--root", str(root),
        "--mode", mode,
        "--pmvars-registry", str(pmvars_path),
        "--output-dir", str(output_dir),
    ]


def launch_worker(script: Path, root: Path, mode: str, pmvars_path: Path, output_dir: Path, log_path: Path) -> dict[str, Any]:
    environment = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PMVARS_PROJECT_ROOT": str(root),
    }
    command = worker_command(script, root, mode, pmvars_path, output_dir)
    start = time.perf_counter()
    process = subprocess.run(command, cwd=root, env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    elapsed = time.perf_counter() - start
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(process.stdout, encoding="utf-8")
    if process.returncode != 0:
        raise RecoveryError(f"RECOVERY_WORKER_FAILED:{mode}:rc={process.returncode}\n{process.stdout[-16000:]}")
    return {"mode": mode, "return_code": process.returncode, "elapsed_seconds": elapsed, "command": command, "log_sha256": sha256_file(log_path)}


def parity(left_scores: pd.DataFrame, left_rankings: pd.DataFrame, right_scores: pd.DataFrame, right_rankings: pd.DataFrame, method_id: str) -> dict[str, Any]:
    key = ["evaluation_item_id"]
    left = left_scores.loc[text(left_scores["method_id"]).eq(method_id)].sort_values(key, kind="mergesort").reset_index(drop=True)
    right = right_scores.loc[text(right_scores["method_id"]).eq(method_id)].sort_values(key, kind="mergesort").reset_index(drop=True)
    if not text(left["evaluation_item_id"]).equals(text(right["evaluation_item_id"])):
        return {"score_parity": False, "rank_parity": False, "selection_parity": False, "max_abs_score_difference": None}
    delta = np.abs(numeric(left["method_score"]).to_numpy(float) - numeric(right["method_score"]).to_numpy(float))
    score_ok = bool(np.all(delta <= SCORE_PARITY_ATOL))
    columns = ["evaluation_item_id", "daily_rank", *[f"selected_budget_{k}" for k in CAPACITIES]]
    lr = left_rankings.loc[text(left_rankings["method_id"]).eq(method_id), columns].sort_values("evaluation_item_id", kind="mergesort").reset_index(drop=True)
    rr = right_rankings.loc[text(right_rankings["method_id"]).eq(method_id), columns].sort_values("evaluation_item_id", kind="mergesort").reset_index(drop=True)
    rank_ok = text(lr["evaluation_item_id"]).equals(text(rr["evaluation_item_id"])) and numeric(lr["daily_rank"]).astype(int).equals(numeric(rr["daily_rank"]).astype(int))
    selection_ok = all(as_bool(lr[f"selected_budget_{k}"]).equals(as_bool(rr[f"selected_budget_{k}"])) for k in CAPACITIES)
    return {
        "score_parity": score_ok,
        "rank_parity": bool(rank_ok),
        "selection_parity": bool(selection_ok),
        "max_abs_score_difference": float(delta.max()) if len(delta) else 0.0,
    }


def validate_output(scores: pd.DataFrame, rankings: pd.DataFrame, pool: pd.DataFrame) -> dict[str, Any]:
    score_required = {"replicate_id", "method_id", "method_name", "evaluation_item_id", "record_id", "user_token", "event_time", "event_day", "method_score"}
    rank_required = score_required | {"daily_rank", *[f"selected_budget_{k}" for k in CAPACITIES]}
    require_columns(scores, score_required, "CONFIRM_SCORES")
    require_columns(rankings, rank_required, "CONFIRM_RANKINGS_INTERNAL")
    if label_like_columns(scores.columns) or label_like_columns(rankings.columns):
        raise RecoveryError("OUTPUT_LABEL_FIREWALL_VIOLATION")
    if metric_like_columns(scores.columns) or metric_like_columns(rankings.columns):
        raise RecoveryError("OUTPUT_METRIC_FIREWALL_VIOLATION")
    if len(scores) != EXPECTED_OUTPUT_ROWS or len(rankings) != EXPECTED_OUTPUT_ROWS:
        raise RecoveryError(f"OUTPUT_ROW_COUNT_MISMATCH:{len(scores)}/{len(rankings)}/{EXPECTED_OUTPUT_ROWS}")
    key = ["replicate_id", "method_id", "evaluation_item_id"]
    if scores.duplicated(key).any() or rankings.duplicated(key).any():
        raise RecoveryError("OUTPUT_DUPLICATE_METHOD_ITEM_KEY")
    if set(text(scores["replicate_id"])) != {EXPECTED_REPLICATE} or set(text(rankings["replicate_id"])) != {EXPECTED_REPLICATE}:
        raise RecoveryError("OUTPUT_REPLICATE_MISMATCH")
    if sorted(text(scores["method_id"]).unique()) != EXPECTED_METHODS or sorted(text(rankings["method_id"]).unique()) != EXPECTED_METHODS:
        raise RecoveryError("OUTPUT_METHOD_SET_MISMATCH")
    if not np.isfinite(numeric(scores["method_score"]).to_numpy(float)).all() or not np.isfinite(numeric(rankings["method_score"]).to_numpy(float)).all():
        raise RecoveryError("OUTPUT_NONFINITE_SCORE")
    pool_ids = set(text(pool["evaluation_item_id"]))
    for method_id in EXPECTED_METHODS:
        if set(text(scores.loc[text(scores["method_id"]).eq(method_id), "evaluation_item_id"])) != pool_ids:
            raise RecoveryError(f"SCORE_COMMON_POOL_FAILURE:{method_id}")
        if set(text(rankings.loc[text(rankings["method_id"]).eq(method_id), "evaluation_item_id"])) != pool_ids:
            raise RecoveryError(f"RANK_COMMON_POOL_FAILURE:{method_id}")
    score_sorted = scores.sort_values(key, kind="mergesort").reset_index(drop=True)
    rank_sorted = rankings.sort_values(key, kind="mergesort").reset_index(drop=True)
    for column in ["replicate_id", "method_id", "method_name", "evaluation_item_id", "record_id", "user_token", "event_time", "event_day"]:
        if not text(score_sorted[column]).equals(text(rank_sorted[column])):
            raise RecoveryError(f"SCORE_RANK_TEXT_PARITY_FAILURE:{column}")
    if not np.allclose(numeric(score_sorted["method_score"]).to_numpy(float), numeric(rank_sorted["method_score"]).to_numpy(float), rtol=0.0, atol=0.0, equal_nan=False):
        raise RecoveryError("SCORE_RANK_NUMERIC_PARITY_FAILURE")
    expected = scores.copy()
    expected["event_time"] = pd.to_datetime(expected["event_time"], errors="raise")
    expected = expected.sort_values(
        ["method_id", "replicate_id", "event_day", "method_score", "event_time", "evaluation_item_id"],
        ascending=[True, True, True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    expected["daily_rank"] = expected.groupby(["method_id", "replicate_id", "event_day"], sort=False).cumcount() + 1
    expected_map = expected.set_index(key)["daily_rank"]
    observed_map = pd.to_numeric(rankings.set_index(key)["daily_rank"], errors="coerce").reindex(expected_map.index)
    if observed_map.isna().any() or not np.array_equal(observed_map.to_numpy(np.int64), expected_map.to_numpy(np.int64)):
        raise RecoveryError("CORRECT_EVENT_TIME_TIE_BREAK_RANK_FAILURE")
    for capacity in CAPACITIES:
        if not as_bool(rankings[f"selected_budget_{capacity}"]).equals(pd.to_numeric(rankings["daily_rank"], errors="raise").le(capacity)):
            raise RecoveryError(f"CAPACITY_FLAG_FAILURE:{capacity}")
    return {
        "status": "PASS",
        "score_rows": len(scores),
        "ranking_rows": len(rankings),
        "method_count": len(EXPECTED_METHODS),
        "pool_rows": len(pool),
        "score_semantic_sha256": canonical_frame_hash(scores, key),
        "ranking_semantic_sha256": canonical_frame_hash(rankings, key),
        "deterministic_tie_break": "METHOD_SCORE_DESC_EVENT_TIME_ASC_EVALUATION_ITEM_ID_ASC",
        "capacities": CAPACITIES,
    }


def development_canary(root: Path) -> dict[str, Any]:
    paths = paths_for(root)
    require_files(
        [
            paths["engine"],
            paths["fit"],
            paths["dev_shared"],
            paths["dev_pmvars"],
            paths["dev_scores"],
            paths["dev_rankings"],
            paths["bk_preprocessing"],
            paths["bk_features"],
        ]
    )
    validate_hash(
        paths["engine"],
        EXPECTED_ENGINE_SHA256,
        "ENGINE",
    )
    validate_hash(
        paths["fit"],
        EXPECTED_FIT_SHA256,
        "FIT",
    )
    validate_hash(
        paths["dev_shared"],
        EXPECTED_DEV_SHARED_SHA256,
        "DEV_SHARED",
    )
    checksum_audit = verify_bh_checksum(paths)
    engine_before = sha256_file(paths["engine"])
    engine = import_module_from_path(
        "pmvars_bt_r1_development_canary",
        paths["engine"],
        root,
    )

    # Reproduce the original BH worker byte-for-byte at the API level:
    # engine.read() + engine.fit_preprocessor().
    fit = engine.read(paths["fit"])
    schema = pd.read_csv(
        paths["bk_features"],
        low_memory=False,
        dtype=str,
        keep_default_na=False,
    )
    specs = feature_specs_from_schema(schema)
    if specs != engine.feature_specs():
        raise RecoveryError(
            "CANARY_FEATURE_SPEC_PARITY_FAILURE"
        )

    frozen_rows = preprocessing_rows(paths["bk_preprocessing"])
    (
        fit_x,
        execution_rows,
        effective_names,
        preproc_audit,
    ) = engine_native_preprocessing(
        engine,
        fit,
        specs,
        frozen_rows,
    )

    dev = engine.read(paths["dev_shared"])
    dev = dev.loc[
        text(dev["replicate_id"]).eq("TB_REP_1")
    ].copy()
    pmvars = engine.read(paths["dev_pmvars"])
    pmvars = pmvars.loc[
        text(pmvars["replicate_id"]).eq("TB_REP_1")
    ].copy()
    dev["evaluation_item_id"] = text(
        dev["evaluation_item_id"]
    )
    pmvars["evaluation_item_id"] = text(
        pmvars["evaluation_item_id"]
    )
    dev = dev.merge(
        pmvars[
            [
                "evaluation_item_id",
                "pmvars_reference_score",
                "pmvars_reference_admitted",
            ]
        ],
        on="evaluation_item_id",
        validate="one_to_one",
    )
    if len(dev) != 22_420:
        raise RecoveryError(
            f"CANARY_DEV_REP_ROW_COUNT_MISMATCH:{len(dev)}"
        )

    eval_x = engine.apply_preprocessor(
        dev,
        specs,
        execution_rows,
    )
    score_parts = []
    for method_id in EXPECTED_METHODS:
        values, _ = engine.score_method(
            method_id,
            fit_x,
            eval_x,
            dev,
            dev["pmvars_reference_score"],
            20260721,
        )
        score_parts.append(
            pd.DataFrame(
                {
                    "replicate_id": "TB_REP_1",
                    "method_id": method_id,
                    "method_name": METHOD_NAMES[method_id],
                    "evaluation_item_id": text(
                        dev["evaluation_item_id"]
                    ),
                    "record_id": text(dev["record_id"]),
                    "user_token": text(dev["user_token"]),
                    "event_time": pd.to_datetime(
                        dev["event_time"],
                        errors="raise",
                    ),
                    "event_day": text(dev["event_day"]),
                    "method_score": values,
                }
            )
        )

    scores = (
        pd.concat(score_parts, ignore_index=True)
        .sort_values(
            ["method_id", "evaluation_item_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    rankings = (
        engine.rank_scores(scores)
        .sort_values(
            ["method_id", "evaluation_item_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    observed_scores = engine.read(paths["dev_scores"])
    observed_rankings = engine.read(paths["dev_rankings"])
    observed_scores = observed_scores.loc[
        text(observed_scores["replicate_id"]).eq("TB_REP_1")
    ].copy()
    observed_rankings = observed_rankings.loc[
        text(observed_rankings["replicate_id"]).eq("TB_REP_1")
    ].copy()

    rows = []
    for method_id in EXPECTED_METHODS:
        result = parity(
            scores,
            rankings,
            observed_scores,
            observed_rankings,
            method_id,
        )
        rows.append(
            {
                "method_id": method_id,
                **result,
                "full_parity": all(
                    result[key]
                    for key in [
                        "score_parity",
                        "rank_parity",
                        "selection_parity",
                    ]
                ),
            }
        )
    if not all(row["full_parity"] for row in rows):
        raise RecoveryError(
            "ENGINE_NATIVE_DEVELOPMENT_CANARY_PARITY_FAILURE:"
            + json.dumps(rows)
        )

    # Diagnostic only: document why the v1.1 canary diverged for
    # empirical-CDF methods. It cannot authorize or block execution.
    serialized_fit_x = engine.apply_preprocessor(
        fit,
        specs,
        frozen_rows,
    )
    serialized_eval_x = engine.apply_preprocessor(
        dev,
        specs,
        frozen_rows,
    )
    serialized_rows = []
    for method_id in ["TB04", "TB05"]:
        values, _ = engine.score_method(
            method_id,
            serialized_fit_x,
            serialized_eval_x,
            dev,
            dev["pmvars_reference_score"],
            20260721,
        )
        serialized_scores = pd.DataFrame(
            {
                "replicate_id": "TB_REP_1",
                "method_id": method_id,
                "method_name": METHOD_NAMES[method_id],
                "evaluation_item_id": text(
                    dev["evaluation_item_id"]
                ),
                "record_id": text(dev["record_id"]),
                "user_token": text(dev["user_token"]),
                "event_time": pd.to_datetime(
                    dev["event_time"],
                    errors="raise",
                ),
                "event_day": text(dev["event_day"]),
                "method_score": values,
            }
        )
        serialized_rankings = engine.rank_scores(
            serialized_scores
        )
        result = parity(
            serialized_scores,
            serialized_rankings,
            observed_scores,
            observed_rankings,
            method_id,
        )
        serialized_rows.append(
            {
                "method_id": method_id,
                **result,
                "diagnostic_only": True,
            }
        )

    if sha256_file(paths["engine"]) != engine_before:
        raise RecoveryError("ENGINE_CHANGED_DURING_CANARY")

    return {
        "status": "PASS",
        "replicate": "TB_REP_1",
        "seed": 20260721,
        "rows": 22_420,
        "method_parity": rows,
        "preprocessing": preproc_audit,
        "preprocessing_execution_policy": (
            PREPROCESSING_EXECUTION_POLICY
        ),
        "numeric_input_parser": NUMERIC_INPUT_PARSER,
        "effective_feature_names": effective_names,
        "serialized_registry_sensitivity_audit": (
            serialized_rows
        ),
        "serialized_registry_sensitivity_is_authoritative": False,
        "bh_checksum": checksum_audit,
        "engine_unchanged": True,
    }


def validate_preauthorization_runtime_readiness(
    paths: dict[str, Path],
) -> dict[str, Any]:
    exact_python = (
        paths["root"]
        / ".venv_bq_frozen_replay_v1_0"
        / "bin"
        / "python"
    ).resolve()
    observed_python = Path(sys.executable).resolve()
    if observed_python != exact_python:
        raise RecoveryError(
            "EXACT_PYTHON_RUNTIME_MISMATCH:"
            f"expected={exact_python}:"
            f"observed={observed_python}"
        )

    required_directories = [
        paths["journal"],
        paths["protocols"],
        paths["reports"],
        paths["manifests"],
        paths["checksums"],
        paths["locks"],
        paths["journal"] / "confirmatory_execution",
    ]
    directory_audit = []
    for directory in required_directories:
        if not directory.is_dir():
            raise RecoveryError(
                f"RUNTIME_REQUIRED_DIRECTORY_MISSING:{directory}"
            )
        writable = os.access(directory, os.W_OK | os.X_OK)
        directory_audit.append(
            {
                "path": str(directory),
                "writable": bool(writable),
            }
        )
        if not writable:
            raise RecoveryError(
                f"RUNTIME_DIRECTORY_NOT_WRITABLE:{directory}"
            )

    free_bytes = int(
        shutil.disk_usage(paths["root"]).free
    )
    if free_bytes < MIN_RUNTIME_FREE_BYTES:
        raise RecoveryError(
            "INSUFFICIENT_RUNTIME_FREE_SPACE:"
            f"required={MIN_RUNTIME_FREE_BYTES}:"
            f"observed={free_bytes}"
        )

    prohibited_existing = {
        "final_output": paths["output"],
        "formula_resume_authorization": (
            paths["formula_resume_authorization"]
        ),
        "report": paths["report"],
        "certificate": paths["certificate"],
        "manifest": paths["manifest"],
        "evidence_checksums": paths["evidence_checksums"],
    }
    existing = {
        name: str(path)
        for name, path in prohibited_existing.items()
        if path.exists()
    }
    if existing:
        raise RecoveryError(
            "PREAUTHORIZATION_OUTPUT_COLLISION:"
            + json.dumps(existing, sort_keys=True)
        )

    return {
        "status": "PASS",
        "exact_python": str(exact_python),
        "observed_python": str(observed_python),
        "exact_python_match": True,
        "free_bytes": free_bytes,
        "minimum_required_free_bytes": MIN_RUNTIME_FREE_BYTES,
        "directory_audit": directory_audit,
        "output_collision_count": 0,
        "authorization_not_opened": True,
    }


def preflight(
    root: Path,
    run_canary: bool = False,
    run_formula_audit: bool = False,
) -> dict[str, Any]:
    paths = paths_for(root)
    require_files(
        [
            paths["engine"],
            paths["bt_lock"],
            paths["bs_lock"],
            paths["fit"],
            paths["bk_methods"],
            paths["bk_features"],
            paths["bk_preprocessing"],
            paths["bk_output_schema"],
            paths["pmvars_source_audit"],
            paths["bd_rankings"],
            paths["core"],
            paths["bg_materializer"],
            paths["pmvars_generator"],
            paths["pmvars_generator_frozen"],
            paths["stage03"],
            paths["pmvars_output"],
            paths["selected_population"],
            paths["candidate_source"],
            paths["derived_partition"],
            paths["derived_manifest"],
        ]
    )
    dependencies = validate_dependencies()
    validate_hash(
        paths["engine"],
        EXPECTED_ENGINE_SHA256,
        "ENGINE",
    )
    validate_hash(
        paths["fit"],
        EXPECTED_FIT_SHA256,
        "FIT",
    )
    bt_lock = validate_target_formula_resume_state(paths)
    bs_lock = validate_bs_lock(paths["bs_lock"])
    package = load_package(paths)
    independent = validate_independent_chain(
        paths,
        EXPECTED_PACKAGE_MANIFEST_SHA256,
    )
    role_schema = validate_confirmatory_role_schema(package)
    formula_sources = validate_exact_formula_sources(paths)

    method_registry = pd.read_csv(
        paths["bk_methods"],
        low_memory=False,
        dtype=str,
        keep_default_na=False,
    )
    if text(
        method_registry.sort_values(
            "confirmatory_order"
        )["method_id"]
    ).tolist() != EXPECTED_METHODS:
        raise RecoveryError(
            "CONFIRM_METHOD_REGISTRY_ORDER_MISMATCH"
        )
    if (
        as_bool(
            method_registry[
                "method_specific_item_exclusion_allowed"
            ]
        ).any()
        or as_bool(
            method_registry[
                "winner_reselection_allowed"
            ]
        ).any()
    ):
        raise RecoveryError(
            "METHOD_REGISTRY_POST_FREEZE_BOUNDARY_FAILURE"
        )

    schema = package["schema"]
    specs = feature_specs_from_schema(schema)
    engine = import_module_from_path(
        "pmvars_bt_r1_formula_preflight_engine",
        paths["engine"],
        root,
    )
    if specs != engine.feature_specs():
        raise RecoveryError(
            "PREOPEN_ENGINE_FEATURE_SPEC_MISMATCH"
        )
    fit = engine.read(paths["fit"])
    frozen_rows = preprocessing_rows(
        paths["bk_preprocessing"]
    )
    preprocessing = validate_preprocessing(
        engine,
        fit,
        specs,
        frozen_rows,
    )
    source = selected_pmvars_source(paths)
    if source["score_column"] != "amount_priority_component":
        raise RecoveryError(
            "FROZEN_SOURCE_SCORE_COLUMN_DRIFT:"
            + source["score_column"]
        )

    formula_parity = (
        exact_real_row_formula_parity(paths)
        if run_formula_audit
        else {"status": "NOT_RUN_IN_THIS_COMMAND"}
    )
    target_bridge_audit = {
        "status": "NOT_RUN_IN_THIS_COMMAND"
    }
    preauthorization_pmvars_registry = {
        "status": "NOT_RUN_IN_THIS_COMMAND"
    }
    runtime_readiness = (
        validate_preauthorization_runtime_readiness(paths)
        if run_formula_audit
        else {"status": "NOT_RUN_IN_THIS_COMMAND"}
    )
    if run_formula_audit:
        target_bridge, target_bridge_audit = (
            build_exact_target_score_bridge(paths, package)
        )
        (
            preauthorization_registry,
            preauthorization_source_audit,
            preauthorization_registry_audit,
        ) = build_confirmatory_pmvars(
            paths,
            package,
            target_bridge,
            target_bridge_audit,
        )
        preauthorization_pmvars_registry = {
            "status": "PASS",
            "registry_rows": len(
                preauthorization_registry
            ),
            "registry_semantic_sha256": (
                preauthorization_registry_audit[
                    "registry_semantic_sha256"
                ]
            ),
            "target_formula_source_rows": (
                preauthorization_registry_audit[
                    "target_formula_source_rows"
                ]
            ),
            "legacy_bd_target_source_rows": (
                preauthorization_registry_audit[
                    "legacy_bd_target_source_rows"
                ]
            ),
            "source_audit_rows": int(
                len(preauthorization_source_audit)
            ),
            "joint_score_used_as_tb00_score": False,
            "selection_score_used_as_tb00_score": False,
            "confirmatory_refit_performed": False,
            "post_freeze_tuning_performed": False,
        }

    canary = (
        development_canary(root)
        if run_canary
        else {"status": "NOT_RUN_IN_THIS_COMMAND"}
    )
    return {
        "status": "PASS",
        "phase": PHASE,
        "execution_id": EXPECTED_EXECUTION_ID,
        "bt_lock": bt_lock,
        "bs_lock": bs_lock,
        "package": {
            "manifest_sha256": (
                EXPECTED_PACKAGE_MANIFEST_SHA256
            ),
            "pool_rows": len(package["pool"]),
            "target_rows": len(package["targets"]),
            "control_rows": len(package["controls"]),
            "feature_rows": len(package["schema"]),
            "structural_nan": package["structural_nan"],
            "checksum_audit": package["checksum_audit"],
        },
        "independent_chain": independent,
        "role_schema_adapter": role_schema,
        "formula_sources": formula_sources,
        "real_row_formula_parity": formula_parity,
        "target_formula_bridge": target_bridge_audit,
        "preauthorization_pmvars_registry": (
            preauthorization_pmvars_registry
        ),
        "runtime_readiness": runtime_readiness,
        "engine_sha256": EXPECTED_ENGINE_SHA256,
        "fit_sha256": EXPECTED_FIT_SHA256,
        "dependencies": dependencies,
        "preprocessing": preprocessing,
        "preprocessing_execution_policy": (
            PREPROCESSING_EXECUTION_POLICY
        ),
        "frozen_preprocessing_registry_role": (
            FROZEN_REGISTRY_ROLE
        ),
        "numeric_input_parser": NUMERIC_INPUT_PARSER,
        "pmvars_selected_source": {
            "path": str(source["path"]),
            "sha256": source["sha256"],
            "record_column": source["record_column"],
            "score_column": source["score_column"],
            "gate_column": source["gate_column"],
        },
        "development_canary": canary,
        "joint_score_used_as_tb00_score": False,
        "selection_score_used_as_tb00_score": False,
        "confirmatory_refit_performed": False,
        "post_freeze_tuning_performed": False,
        "live_execution_performed": False,
        "scientific_metrics_computed": False,
    }



def transition_lock(path: Path, expected: str, new_state: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = read_json(path)
    if payload.get("status") != expected:
        raise RecoveryError(f"BT_LOCK_TRANSITION_MISMATCH:{expected}->{new_state}:observed={payload.get('status')}")
    previous_hash = canonical_json_sha256(payload)
    payload["status"] = new_state
    payload["updated_unix_ns"] = time.time_ns()
    if details:
        payload.update(details)
    history = list(payload.get("state_history", []))
    history.append({"state": new_state, "unix_ns": time.time_ns(), "previous_state_sha256": previous_hash})
    payload["state_history"] = history
    write_json_atomic(path, payload)
    return payload


def write_checksum_file(path: Path, files: Iterable[Path], base: Path) -> None:
    unique = sorted({file.resolve() for file in files if file.is_file()})
    lines = []
    for file in unique:
        try:
            relative = file.relative_to(base.resolve())
        except ValueError:
            relative = Path(file.name)
        lines.append(f"{sha256_file(file)}  {relative}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def build_result_archive(root: Path, paths: dict[str, Path]) -> tuple[Path, str]:
    stamp = time.strftime("%Y%m%dT%H%M%S")
    archive = root / f"phase1d7c4bt_r1_controlled_recovery_result_{stamp}.tar.gz"
    members = [
        paths["output"],
        paths["authorization"],
        paths["resume_authorization"],
        paths["formula_resume_authorization"],
        paths["report"],
        paths["certificate"],
        paths["manifest"],
        paths["evidence_checksums"],
    ]
    require_files([path for path in members if path.suffix])
    with tarfile.open(archive, "w:gz", compresslevel=6) as handle:
        for member in members:
            handle.add(member, arcname=str(member.relative_to(paths["journal"])))
    with tarfile.open(archive, "r:gz") as handle:
        if not handle.getmembers():
            raise RecoveryError("EMPTY_RESULT_ARCHIVE")
    return archive, sha256_file(archive)


def execute_recovery(
    root: Path,
    authorization_token: str,
) -> dict[str, Any]:
    if authorization_token != AUTHORIZATION_TOKEN:
        raise RecoveryError(
            "RECOVERY_AUTHORIZATION_TOKEN_MISMATCH"
        )
    root = root.resolve()
    paths = paths_for(root)

    preopen = preflight(
        root,
        run_canary=True,
        run_formula_audit=True,
    )
    if preopen["development_canary"]["status"] != "PASS":
        raise RecoveryError(
            "PREOPEN_DEVELOPMENT_CANARY_NOT_PASS"
        )
    if (
        preopen["role_schema_adapter"]["status"]
        != "PASS"
    ):
        raise RecoveryError(
            "PREOPEN_ROLE_SCHEMA_ADAPTER_NOT_PASS"
        )
    if (
        preopen["real_row_formula_parity"]["status"]
        != "PASS"
        or preopen["target_formula_bridge"]["status"]
        != "PASS"
    ):
        raise RecoveryError(
            "PREOPEN_EXACT_TARGET_FORMULA_NOT_PASS"
        )

    if (
        preopen[
            "preauthorization_pmvars_registry"
        ]["status"] != "PASS"
        or preopen["runtime_readiness"]["status"] != "PASS"
    ):
        raise RecoveryError(
            "PREOPEN_PMVARS_REGISTRY_OR_RUNTIME_NOT_PASS"
        )

    # Build and fully validate the PMVARS registry before opening the
    # final resume transition. This keeps formula/source/target failures
    # on the read-only side of the authorization boundary.
    preopen_package = load_package(paths)
    preopen_target_bridge, preopen_target_bridge_audit = (
        build_exact_target_score_bridge(
            paths,
            preopen_package,
        )
    )
    (
        preopen_pmvars_registry,
        preopen_pmvars_source_audit,
        preopen_pmvars_audit,
    ) = build_confirmatory_pmvars(
        paths,
        preopen_package,
        preopen_target_bridge,
        preopen_target_bridge_audit,
    )

    if (
        preopen_pmvars_audit[
            "registry_semantic_sha256"
        ]
        != preopen[
            "preauthorization_pmvars_registry"
        ]["registry_semantic_sha256"]
    ):
        raise RecoveryError(
            "PREAUTHORIZATION_PMVARS_REBUILD_HASH_MISMATCH:"
            f"first={preopen['preauthorization_pmvars_registry']['registry_semantic_sha256']}:"
            f"second={preopen_pmvars_audit['registry_semantic_sha256']}"
        )
    if (
        preopen_pmvars_audit[
            "target_formula_source_rows"
        ] != EXPECTED_TARGETS
        or preopen_pmvars_audit[
            "legacy_bd_target_source_rows"
        ] != 0
    ):
        raise RecoveryError(
            "PREAUTHORIZATION_PMVARS_SOURCE_LABEL_FAILURE"
        )

    print(
        "===== BT-R1D EXACT TARGET-SCORE FORMULA PREFLIGHT + "
        "DEVELOPMENT CANARY: PASS =====",
        flush=True,
    )
    print(
        f"Execution ID              : "
        f"{EXPECTED_EXECUTION_ID}",
        flush=True,
    )
    print(
        f"Confirmatory pool rows    : "
        f"{EXPECTED_POOL_ROWS}",
        flush=True,
    )
    print(
        f"Native roles              : "
        f"{NATIVE_ROLE_COUNTS}",
        flush=True,
    )
    print(
        f"Expected scores/rankings  : "
        f"{EXPECTED_OUTPUT_ROWS} / {EXPECTED_OUTPUT_ROWS}",
        flush=True,
    )

    print(
        f"Target formula            : {TARGET_FORMULA_NAME}",
        flush=True,
    )
    print(
        "Real-row formula parity   : PASS",
        flush=True,
    )
    print(
        "Target replay / hash gate : 40 / 40 PASS",
        flush=True,
    )
    print(
        "joint_score reused        : NO",
        flush=True,
    )

    engine_before = sha256_file(paths["engine"])
    bs_lock_before = sha256_file(paths["bs_lock"])
    package_manifest_before = sha256_file(
        paths["package"] / "input_package_manifest.json"
    )
    resume_failed_lock_before = sha256_file(
        paths["bt_lock"]
    )
    original_authorization_sha = sha256_file(
        paths["authorization"]
    )

    role_resume_authorization_sha = sha256_file(
        paths["resume_authorization"]
    )
    formula_resume_authorization = {
        "authorization_name": (
            TARGET_SCORE_FORMULA_RESUME_AUTHORIZATION_NAME
        ),
        "authorization_version": (
            TARGET_SCORE_FORMULA_RESUME_AUTHORIZATION_VERSION
        ),
        "phase": PHASE,
        "status": "AUTHORIZED",
        "execution_id": EXPECTED_EXECUTION_ID,
        "reason": (
            "The role-schema resume was authorized and then failed "
            "before PMVARS registry publication or any method worker "
            "execution because newly generated S01CONF target identifiers "
            "have no legacy BD REF00 identity bridge. The exact frozen "
            "04D amount_priority_component formula is now hash-bound, "
            "proven on 55,717 real rows, and replayed on all 40 targets "
            "through the frozen strictly causal core."
        ),
        "preconditions": {
            "bt_lock_state": (
                "ROLE_SCHEMA_RESUME_FAILED_AFTER_OPEN"
            ),
            "successful_executions": 0,
            "confirmatory_methods_executed": False,
            "scientific_metrics_computed": False,
            "development_canary": "PASS",
            "native_role_schema_adapter": "PASS",
            "real_row_formula_parity": "PASS",
            "target_replay_rows": EXPECTED_TARGETS,
            "prebuilt_pmvars_registry_rows": (
                len(preopen_pmvars_registry)
            ),
            "prebuilt_pmvars_registry_semantic_sha256": (
                preopen_pmvars_audit[
                    "registry_semantic_sha256"
                ]
            ),
            "preauthorization_registry_rebuild_parity": True,
            "runtime_readiness": "PASS",
        },
        "boundaries": {
            "same_execution_id_required": True,
            "new_bt_lock_created": False,
            "prior_authorizations_preserved": True,
            "prior_failed_stages_preserved": True,
            "package_modified": False,
            "frozen_engine_modified": False,
            "frozen_formula_sources_modified": False,
            "joint_score_used_as_tb00_score": False,
            "selection_score_used_as_tb00_score": False,
            "confirmatory_refit_performed": False,
            "post_freeze_tuning": False,
            "scientific_metrics_computed": False,
        },
        "hashes": {
            "engine_sha256": engine_before,
            "bt_formula_failed_lock_sha256": (
                resume_failed_lock_before
            ),
            "bs_lock_sha256": bs_lock_before,
            "package_manifest_sha256": (
                package_manifest_before
            ),
            "original_recovery_authorization_sha256": (
                original_authorization_sha
            ),
            "role_schema_resume_authorization_sha256": (
                role_resume_authorization_sha
            ),
            "core_sha256": EXPECTED_CORE_SHA256,
            "bg_materializer_sha256": (
                EXPECTED_BG_MATERIALIZER_SHA256
            ),
            "pmvars_generator_sha256": (
                EXPECTED_PMVARS_GENERATOR_SHA256
            ),
            "stage03_sha256": EXPECTED_STAGE03_SHA256,
            "pmvars_output_sha256": (
                EXPECTED_PMVARS_OUTPUT_SHA256
            ),
            "selected_population_sha256": (
                EXPECTED_SELECTED_POPULATION_SHA256
            ),
        },
        "formula_sources": preopen["formula_sources"],
        "real_row_formula_parity": (
            preopen["real_row_formula_parity"]
        ),
        "target_formula_bridge": (
            preopen_target_bridge_audit
        ),
        "pmvars_registry_audit": preopen_pmvars_audit,
        "role_schema_adapter": (
            preopen["role_schema_adapter"]
        ),
        "development_canary": (
            preopen["development_canary"]
        ),
    }
    write_json_atomic(
        paths["formula_resume_authorization"],
        formula_resume_authorization,
    )
    formula_resume_authorization_sha = sha256_file(
        paths["formula_resume_authorization"]
    )

    transition_lock(
        paths["bt_lock"],
        "ROLE_SCHEMA_RESUME_FAILED_AFTER_OPEN",
        "TARGET_SCORE_FORMULA_RESUME_AUTHORIZED",
        {
            "target_score_formula_resume_authorization_sha256": (
                formula_resume_authorization_sha
            ),
            "target_score_formula_resume_authorization_path": str(
                paths["formula_resume_authorization"]
            ),
            "target_score_formula_resume_reason": (
                TARGET_SCORE_FORMULA_RESUME_REASON
            ),
            "target_score_formula_name": TARGET_FORMULA_NAME,
            "target_score_formula_generator_sha256": (
                EXPECTED_PMVARS_GENERATOR_SHA256
            ),
            "target_score_formula_core_sha256": (
                EXPECTED_CORE_SHA256
            ),
            "target_score_formula_real_row_parity": True,
            "target_score_formula_target_replay_rows": (
                EXPECTED_TARGETS
            ),
            "joint_score_used_as_tb00_score": False,
            "selection_score_used_as_tb00_score": False,
            "target_score_formula_same_execution_id": True,
        },
    )

    stage_parent = paths["journal"] / "confirmatory_execution" / ".recovery_staging"
    stage = stage_parent / (
        f"bt_r1_exact_formula_final_resume_"
        f"{time.strftime('%Y%m%dT%H%M%S')}_"
        f"{uuid.uuid4().hex[:8]}"
    )
    workers = stage / "workers"
    published = False
    try:
        stage.mkdir(parents=True, exist_ok=False)
        transition_lock(
            paths["bt_lock"],
            "TARGET_SCORE_FORMULA_RESUME_AUTHORIZED",
            "TARGET_SCORE_FORMULA_RESUME_EXECUTING",
            {
                "target_score_formula_resume_started_unix_ns": (
                    time.time_ns()
                ),
                "target_score_formula_resume_stage_path": str(stage),
            },
        )
        package = preopen_package
        pmvars_registry = preopen_pmvars_registry.copy()
        pmvars_source_audit = preopen_pmvars_source_audit.copy()
        pmvars_audit = dict(preopen_pmvars_audit)
        target_bridge = preopen_target_bridge.copy()
        target_bridge_audit = dict(
            preopen_target_bridge_audit
        )
        pmvars_path = stage / "confirmatory_pmvars_reference_registry.csv.gz"
        write_csv_atomic(pmvars_path, pmvars_registry)
        write_csv_atomic(stage / "confirmatory_pmvars_source_audit.csv", pmvars_source_audit)
        write_json_atomic(stage / "confirmatory_pmvars_registry_audit.json", pmvars_audit)
        write_csv_atomic(
            stage / "confirmatory_target_score_formula_bridge.csv",
            target_bridge,
        )
        write_json_atomic(
            stage / "confirmatory_target_score_formula_bridge_audit.json",
            target_bridge_audit,
        )
        write_json_atomic(
            stage / "confirmatory_real_row_formula_parity.json",
            preopen["real_row_formula_parity"],
        )
        write_json_atomic(
            stage / "confirmatory_exact_formula_source_binding.json",
            preopen["formula_sources"],
        )
        write_csv_atomic(
            stage / "confirmatory_role_schema_adapter.csv",
            pd.DataFrame(
                pmvars_audit[
                    "role_schema_adapter"
                ]["mapping_rows"]
            ),
        )
        write_json_atomic(
            stage / "confirmatory_role_schema_adapter_audit.json",
            pmvars_audit["role_schema_adapter"],
        )

        script = Path(__file__).resolve()
        worker_registry = []
        for mode in RUN_MODES:
            output_dir = workers / mode
            log_path = stage / "logs" / f"worker_{mode}.log"
            result = launch_worker(script, root, mode, pmvars_path, output_dir, log_path)
            worker_registry.append(result)
            print(f"Worker {mode}: PASS | elapsed={result['elapsed_seconds']:.2f}s", flush=True)

        mode_scores = {}
        mode_rankings = {}
        run_frames = []
        for mode in RUN_MODES:
            output_dir = workers / mode
            mode_scores[mode] = pd.read_csv(output_dir / f"{mode}_scores.csv.gz", compression="infer", low_memory=False, float_precision="round_trip")
            mode_rankings[mode] = pd.read_csv(output_dir / f"{mode}_rankings.csv.gz", compression="infer", low_memory=False, float_precision="round_trip")
            run_frames.append(
                pd.read_csv(
                    output_dir / f"{mode}_runs.csv",
                    low_memory=False,
                )
            )

        preprocessing_mode_rows = []
        preprocessing_hashes = set()
        for mode in RUN_MODES:
            output_dir = workers / mode
            worker_preprocessing_audit = read_json(
                output_dir
                / f"{mode}_execution_preprocessing_audit.json"
            )
            parameter_hash = str(
                worker_preprocessing_audit[
                    "execution_parameter_semantic_sha256"
                ]
            )
            preprocessing_hashes.add(parameter_hash)
            preprocessing_mode_rows.append(
                {
                    "run_mode": mode,
                    "execution_policy": (
                        worker_preprocessing_audit[
                            "execution_policy"
                        ]
                    ),
                    "numeric_input_parser": (
                        worker_preprocessing_audit[
                            "numeric_input_parser"
                        ]
                    ),
                    "execution_parameter_semantic_sha256": (
                        parameter_hash
                    ),
                    "engine_native_self_replay_max_abs_difference": (
                        worker_preprocessing_audit[
                            "engine_native_self_replay_max_abs_difference"
                        ]
                    ),
                    "frozen_parameter_max_abs_difference": (
                        worker_preprocessing_audit[
                            "parameter_max_abs_difference"
                        ]
                    ),
                    "frozen_fit_matrix_max_abs_difference": (
                        worker_preprocessing_audit[
                            "fit_matrix_max_abs_difference"
                        ]
                    ),
                }
            )
        if len(preprocessing_hashes) != 1:
            raise RecoveryError(
                "CROSS_WORKER_PREPROCESSING_PARAMETER_HASH_MISMATCH:"
                + json.dumps(preprocessing_mode_rows)
            )

        parity_rows = []
        for method_id in EXPECTED_METHODS:
            repeat = parity(mode_scores["PRIMARY_A"], mode_rankings["PRIMARY_A"], mode_scores["PRIMARY_B"], mode_rankings["PRIMARY_B"], method_id)
            reversed_result = parity(mode_scores["PRIMARY_A"], mode_rankings["PRIMARY_A"], mode_scores["REVERSED_INPUT"], mode_rankings["REVERSED_INPUT"], method_id)
            row = {
                "method_id": method_id,
                "fresh_repeat_score_parity": repeat["score_parity"],
                "fresh_repeat_rank_parity": repeat["rank_parity"],
                "fresh_repeat_selection_parity": repeat["selection_parity"],
                "fresh_repeat_max_abs_score_difference": repeat["max_abs_score_difference"],
                "input_order_score_parity": reversed_result["score_parity"],
                "input_order_rank_parity": reversed_result["rank_parity"],
                "input_order_selection_parity": reversed_result["selection_parity"],
                "input_order_max_abs_score_difference": reversed_result["max_abs_score_difference"],
            }
            row["full_parity"] = all(bool(row[key]) for key in [
                "fresh_repeat_score_parity", "fresh_repeat_rank_parity", "fresh_repeat_selection_parity",
                "input_order_score_parity", "input_order_rank_parity", "input_order_selection_parity",
            ])
            parity_rows.append(row)
        parity_frame = pd.DataFrame(parity_rows)
        if not parity_frame["full_parity"].map(scalar_bool).all():
            raise RecoveryError("CONFIRMATORY_FRESH_REPEAT_OR_ORDER_PARITY_FAILURE:" + parity_frame.to_json(orient="records"))

        primary_scores = mode_scores["PRIMARY_A"].sort_values(["replicate_id", "method_id", "evaluation_item_id"], kind="mergesort").reset_index(drop=True)
        primary_rankings_internal = mode_rankings["PRIMARY_A"].sort_values(["replicate_id", "method_id", "evaluation_item_id"], kind="mergesort").reset_index(drop=True)
        validation = validate_output(primary_scores, primary_rankings_internal, package["pool"])

        scores_output = primary_scores[["replicate_id", "method_id", "method_name", "evaluation_item_id", "record_id", "user_token", "event_time", "event_day", "method_score"]].copy()
        rankings_output = primary_rankings_internal[["replicate_id", "method_id", "method_name", "evaluation_item_id", "record_id", "event_day", "method_score", "daily_rank", *[f"selected_budget_{k}" for k in CAPACITIES]]].copy()
        methods = pd.read_csv(paths["bk_methods"], low_memory=False)
        if "confirmatory_status" in methods.columns:
            methods["source_confirmatory_status"] = methods["confirmatory_status"]
            methods["confirmatory_status"] = "EXECUTED_AND_VALIDATED"
        methods["execution_status"] = "EXECUTED_AND_VALIDATED"
        methods["execution_id"] = EXPECTED_EXECUTION_ID
        runs = pd.concat(run_frames, ignore_index=True).sort_values(["run_mode", "method_id"], kind="mergesort").reset_index(drop=True)

        coverage_rows = []
        capacity_rows = []
        for method_id, group in primary_scores.groupby("method_id", sort=True):
            values = numeric(group["method_score"]).to_numpy(float)
            coverage_rows.append({
                "replicate_id": EXPECTED_REPLICATE,
                "method_id": method_id,
                "expected_rows": EXPECTED_POOL_ROWS,
                "observed_rows": len(group),
                "finite_score_rows": int(np.isfinite(values).sum()),
                "score_coverage_rate": float(np.isfinite(values).mean()),
                "duplicate_item_ids": int(text(group["evaluation_item_id"]).duplicated().sum()),
            })
        for method_id, group in primary_rankings_internal.groupby("method_id", sort=True):
            for capacity in CAPACITIES:
                selected = as_bool(group[f"selected_budget_{capacity}"])
                capacity_rows.append({
                    "replicate_id": EXPECTED_REPLICATE,
                    "method_id": method_id,
                    "daily_budget": capacity,
                    "case_count": len(group),
                    "in_budget_count": int(selected.sum()),
                    "queued_count": int((~selected).sum()),
                    "days_over_capacity": int(group.groupby("event_day").size().gt(capacity).sum()),
                })

        firewall = pd.DataFrame([
            {"audit_id": "FW01", "audit_name": "score_outputs_exclude_role_and_label_metadata", "pass": not any(column in scores_output.columns for column in ["population_role", "difficulty_band", "confirmatory_item", "expected_admission"])},
            {"audit_id": "FW02", "audit_name": "ranking_outputs_exclude_role_and_label_metadata", "pass": not any(column in rankings_output.columns for column in ["population_role", "difficulty_band", "confirmatory_item", "expected_admission"])},
            {"audit_id": "FW03", "audit_name": "retrieval_metrics_computed_in_bt", "expected": False, "observed": False, "pass": True},
            {"audit_id": "FW04", "audit_name": "tb00_controls_fail_closed", "expected": EXPECTED_CONTROLS, "observed": int((~pmvars_registry.loc[pmvars_registry["pmvars_score_source"].eq("REGISTERED_FAIL_CLOSED_CONTROL"), "pmvars_reference_admitted"].map(scalar_bool)).sum()), "pass": int((~pmvars_registry.loc[pmvars_registry["pmvars_score_source"].eq("REGISTERED_FAIL_CLOSED_CONTROL"), "pmvars_reference_admitted"].map(scalar_bool)).sum()) == EXPECTED_CONTROLS},
            {
                "audit_id": "FW05",
                "audit_name": "tb00_targets_exact_formula_admitted",
                "expected": EXPECTED_TARGETS,
                "observed": int(
                    pmvars_registry.loc[
                        pmvars_registry[
                            "pmvars_score_source"
                        ].eq(TARGET_SCORE_SOURCE_LABEL),
                        "pmvars_reference_admitted",
                    ].map(scalar_bool).sum()
                ),
                "pass": int(
                    pmvars_registry.loc[
                        pmvars_registry[
                            "pmvars_score_source"
                        ].eq(TARGET_SCORE_SOURCE_LABEL),
                        "pmvars_reference_admitted",
                    ].map(scalar_bool).sum()
                ) == EXPECTED_TARGETS,
            },
            {
                "audit_id": "FW06",
                "audit_name": "legacy_bd_target_source_absent",
                "expected": 0,
                "observed": int(
                    pmvars_registry[
                        "pmvars_score_source"
                    ].eq("BD_REF00_CONTROLLED_SCORE").sum()
                ),
                "pass": int(
                    pmvars_registry[
                        "pmvars_score_source"
                    ].eq("BD_REF00_CONTROLLED_SCORE").sum()
                ) == 0,
            },
            {
                "audit_id": "FW07",
                "audit_name": "joint_and_selection_scores_not_used",
                "expected": True,
                "observed": bool(
                    pmvars_audit[
                        "joint_score_used_as_tb00_score"
                    ] is False
                    and pmvars_audit[
                        "selection_score_used_as_tb00_score"
                    ] is False
                ),
                "pass": bool(
                    pmvars_audit[
                        "joint_score_used_as_tb00_score"
                    ] is False
                    and pmvars_audit[
                        "selection_score_used_as_tb00_score"
                    ] is False
                ),
            },
        ])
        if not firewall["pass"].map(scalar_bool).all():
            raise RecoveryError("CONFIRMATORY_FIREWALL_FAILURE")
        network_attempts = int(pd.to_numeric(runs["network_attempt_count"], errors="raise").sum())
        if network_attempts != 0:
            raise RecoveryError(f"NETWORK_ATTEMPT_DETECTED:{network_attempts}")

        write_csv_atomic(stage / "confirmatory_method_scores.csv.gz", scores_output)
        write_csv_atomic(stage / "confirmatory_method_rankings.csv.gz", rankings_output)
        write_csv_atomic(stage / "confirmatory_method_execution_registry.csv", methods)
        write_csv_atomic(stage / "confirmatory_method_run_registry.csv", runs)
        write_csv_atomic(stage / "confirmatory_reproducibility_parity.csv", parity_frame)
        primary_execution_parameters = pd.read_csv(
            workers
            / "PRIMARY_A"
            / "PRIMARY_A_execution_preprocessing_parameters.csv",
            low_memory=False,
        )
        write_csv_atomic(
            stage
            / "confirmatory_preprocessing_parameter_registry.csv",
            primary_execution_parameters,
        )
        write_csv_atomic(
            stage
            / "confirmatory_frozen_preprocessing_registry_audit.csv",
            pd.read_csv(
                paths["bk_preprocessing"],
                low_memory=False,
            ),
        )
        write_csv_atomic(
            stage
            / "confirmatory_preprocessing_cross_worker_audit.csv",
            pd.DataFrame(preprocessing_mode_rows),
        )
        write_json_atomic(
            stage
            / "confirmatory_preprocessing_execution_policy.json",
            {
                "status": "PASS",
                "execution_policy": PREPROCESSING_EXECUTION_POLICY,
                "frozen_registry_role": FROZEN_REGISTRY_ROLE,
                "numeric_input_parser": NUMERIC_INPUT_PARSER,
                "cross_worker_parameter_semantic_sha256": (
                    next(iter(preprocessing_hashes))
                ),
                "cross_worker_parameter_hash_parity": True,
                "confirmatory_refit_performed": False,
                "fit_reference_rows": 542,
                "fit_reference_sha256": EXPECTED_FIT_SHA256,
                "post_freeze_tuning_performed": False,
            },
        )
        write_csv_atomic(stage / "confirmatory_capacity_sweep.csv", pd.DataFrame(capacity_rows))
        write_csv_atomic(stage / "confirmatory_score_coverage_audit.csv", pd.DataFrame(coverage_rows))
        write_csv_atomic(stage / "confirmatory_firewall_audit.csv", firewall)
        write_csv_atomic(stage / "confirmatory_network_guard_audit.csv", pd.DataFrame([{"network_attempt_count": network_attempts, "pass": network_attempts == 0}]))
        write_json_atomic(stage / "worker_command_registry.json", worker_registry)
        write_json_atomic(stage / "preopen_validation_and_canary.json", preopen)

        source_binding = pd.DataFrame([
            {"source_role": "FROZEN_TRACK_B_ENGINE", "path": str(paths["engine"]), "sha256": sha256_file(paths["engine"])},
            {"source_role": "FROZEN_FIT_REFERENCE", "path": str(paths["fit"]), "sha256": sha256_file(paths["fit"])},
            {"source_role": "CONFIRMATORY_PACKAGE_MANIFEST", "path": str(paths["package"] / "input_package_manifest.json"), "sha256": sha256_file(paths["package"] / "input_package_manifest.json")},
            {"source_role": "CONFIRMATORY_SHARED_POOL", "path": str(paths["package"] / "shared_pool_feature_matrix.csv.gz"), "sha256": sha256_file(paths["package"] / "shared_pool_feature_matrix.csv.gz")},
            {"source_role": "CONFIRMATORY_ROLE_REGISTRY", "path": str(paths["package"] / "shared_pool_role_registry.csv.gz"), "sha256": sha256_file(paths["package"] / "shared_pool_role_registry.csv.gz")},
            {"source_role": "FROZEN_PREPROCESSING_REGISTRY", "path": str(paths["bk_preprocessing"]), "sha256": sha256_file(paths["bk_preprocessing"])},
            {"source_role": "FROZEN_PMVARS_SOURCE_AUDIT", "path": str(paths["pmvars_source_audit"]), "sha256": sha256_file(paths["pmvars_source_audit"])},
            {"source_role": "BD_REF00_RANKINGS", "path": str(paths["bd_rankings"]), "sha256": sha256_file(paths["bd_rankings"])},
            {
                "source_role": "ORIGINAL_RECOVERY_AUTHORIZATION",
                "path": str(paths["authorization"]),
                "sha256": original_authorization_sha,
            },
            {
                "source_role": "ROLE_SCHEMA_RESUME_AUTHORIZATION",
                "path": str(paths["resume_authorization"]),
                "sha256": role_resume_authorization_sha,
            },
            {
                "source_role": "TARGET_SCORE_FORMULA_RESUME_AUTHORIZATION",
                "path": str(paths["formula_resume_authorization"]),
                "sha256": formula_resume_authorization_sha,
            },
            {
                "source_role": "FROZEN_TARGET_SCORE_CORE",
                "path": str(paths["core"]),
                "sha256": EXPECTED_CORE_SHA256,
            },
            {
                "source_role": "FROZEN_PMVARS_GENERATOR",
                "path": str(paths["pmvars_generator"]),
                "sha256": EXPECTED_PMVARS_GENERATOR_SHA256,
            },
            {
                "source_role": "FROZEN_STAGE03_FORMULA_PARITY_SOURCE",
                "path": str(paths["stage03"]),
                "sha256": EXPECTED_STAGE03_SHA256,
            },
        ])
        write_csv_atomic(stage / "confirmatory_source_binding.csv", source_binding)

        transition_lock(
            paths["bt_lock"],
            "TARGET_SCORE_FORMULA_RESUME_EXECUTING",
            "SCORED",
            {
            "recovery_score_file_sha256": sha256_file(stage / "confirmatory_method_scores.csv.gz"),
            "recovery_ranking_file_sha256": sha256_file(stage / "confirmatory_method_rankings.csv.gz"),
            "score_rows": EXPECTED_OUTPUT_ROWS,
            "ranking_rows": EXPECTED_OUTPUT_ROWS,
            "recovery_preprocessing_execution_policy": (
                PREPROCESSING_EXECUTION_POLICY
            ),
            "recovery_preprocessing_parameter_semantic_sha256": (
                next(iter(preprocessing_hashes))
            ),
            "recovery_numeric_input_parser": NUMERIC_INPUT_PARSER,
        })

        engine_after_scoring = sha256_file(paths["engine"])
        bs_after_scoring = sha256_file(paths["bs_lock"])
        package_after_scoring = sha256_file(paths["package"] / "input_package_manifest.json")
        filesystem_audit = {
            "engine_unchanged": engine_after_scoring == engine_before,
            "bs_lock_unchanged": bs_after_scoring == bs_lock_before,
            "package_manifest_unchanged": package_after_scoring == package_manifest_before,
            "failed_output_preserved": paths["failed_output"].exists(),
        }
        if not all(filesystem_audit.values()):
            raise RecoveryError("FILESYSTEM_IMMUTABILITY_FAILURE:" + json.dumps(filesystem_audit))
        write_json_atomic(stage / "confirmatory_filesystem_guard_audit.json", filesystem_audit)

        stage_files = [path for path in stage.rglob("*") if path.is_file() and "workers" not in path.parts]
        write_checksum_file(stage / "confirmatory_execution_checksums.sha256", stage_files, stage)
        stage_files.append(stage / "confirmatory_execution_checksums.sha256")

        transition_lock(paths["bt_lock"], "SCORED", "VALIDATED", {
            "recovery_output_validation": validation,
            "recovery_full_reproducibility_parity": True,
            "recovery_network_attempts": 0,
        })

        paths["output"].parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, paths["output"])
        published = True

        report = {
            "phase": PHASE,
            "execution_status": "PASS",
            "scientific_decision": "S01_CONFIRMATORY_TRACK_B_RECOVERY_EXECUTION_VALIDATED_AND_FROZEN_PENDING_BU_STATISTICS",
            "execution_id": EXPECTED_EXECUTION_ID,
            "confirmatory_seed": EXPECTED_SEED,
            "replicate_id": EXPECTED_REPLICATE,
            "methods": EXPECTED_METHODS,
            "capacities": CAPACITIES,
            "recovery": {
                "original_failure": (
                    "DEVELOPMENT_WRAPPER_ACCOUNTING_MISMATCH"
                ),
                "first_recovery_failure": (
                    "CONFIRMATORY_NATIVE_ROLE_LABEL_BINDING_MISMATCH"
                ),
                "second_resume_failure": (
                    "CONFIRMATORY_TARGET_HAS_NO_LEGACY_BD_REF00_ID"
                ),
                "exact_target_score_formula_resume": True,
                "target_score_formula_name": TARGET_FORMULA_NAME,
                "real_row_formula_parity": True,
                "target_replay_rows": EXPECTED_TARGETS,
                "joint_score_used_as_tb00_score": False,
                "selection_score_used_as_tb00_score": False,
                "role_schema_resume": True,
                "native_role_counts": NATIVE_ROLE_COUNTS,
                "native_to_semantic_role_mapping": (
                    NATIVE_TO_SEMANTIC_ROLE
                ),
                "package_role_labels_modified": False,
                "temporary_execution_view_only": True,
                "same_execution_id": True,
                "new_lock_created": False,
                "development_execute_called": False,
                "development_preflight_called": False,
                "low_level_functions_used": ["feature_specs", "fit_preprocessor", "apply_preprocessor", "score_method", "rank_scores"],
                "run_modes": RUN_MODES,
                "method_runs": len(RUN_MODES) * len(EXPECTED_METHODS),
                "preprocessing_execution_policy": (
                    PREPROCESSING_EXECUTION_POLICY
                ),
                "frozen_preprocessing_registry_role": (
                    FROZEN_REGISTRY_ROLE
                ),
                "numeric_input_parser": NUMERIC_INPUT_PARSER,
                "preprocessing_parameter_semantic_sha256": (
                    next(iter(preprocessing_hashes))
                ),
            },
            "accounting": {
                "confirmatory_users": EXPECTED_USERS,
                "background_rows": EXPECTED_BACKGROUND,
                "target_rows": EXPECTED_TARGETS,
                "hard_targets": EXPECTED_HARD,
                "moderate_targets": EXPECTED_MODERATE,
                "control_rows": EXPECTED_CONTROLS,
                "shared_pool_rows": EXPECTED_POOL_ROWS,
                "feature_count": EXPECTED_FEATURES,
                "effective_dimension": EXPECTED_EFFECTIVE_DIMENSION,
                "score_rows": validation["score_rows"],
                "ranking_rows": validation["ranking_rows"],
            },
            "validation": validation,
            "parity": parity_frame.to_dict(orient="records"),
            "pmvars_registry_audit": pmvars_audit,
            "exact_formula_source_binding": (
                preopen["formula_sources"]
            ),
            "real_row_formula_parity": (
                preopen["real_row_formula_parity"]
            ),
            "target_formula_bridge_audit": (
                target_bridge_audit
            ),
            "role_schema_adapter_audit": (
                pmvars_audit["role_schema_adapter"]
            ),
            "filesystem_audit": filesystem_audit,
            "scientific_boundaries": {
                "contract_driven_behavioral_stress_test": True,
                "verified_fraud_labels_used": False,
                "verified_legitimate_labels_used": False,
                "fraud_accuracy_computed": False,
                "matched_controls_interpreted_as_false_positive_rate": False,
                "post_freeze_tuning_performed": False,
                "confirmatory_methods_executed": True,
                "scientific_metrics_computed": False,
            },
            "authorization_boundaries": {
                "bu_registered_metric_computation_authorized": True,
                "paper_result_claims_authorized": False,
                "confirmatory_reexecution_authorized": False,
            },
        }
        write_json_atomic(paths["report"], report)
        certificate = {
            "certificate_name": "P-MVARS S01 Confirmatory Track-B Exact-Formula Final Resume Validation",
            "certificate_version": "1.1.0",
            "phase": PHASE,
            "validation_status": "VALIDATED",
            "execution_id": EXPECTED_EXECUTION_ID,
            "confirmatory_seed": EXPECTED_SEED,
            "replicate_id": EXPECTED_REPLICATE,
            "score_rows": validation["score_rows"],
            "ranking_rows": validation["ranking_rows"],
            "score_semantic_sha256": validation["score_semantic_sha256"],
            "ranking_semantic_sha256": validation["ranking_semantic_sha256"],
            "method_count": len(EXPECTED_METHODS),
            "fresh_repeat_and_input_order_parity": True,
            "network_attempts": 0,
            "role_schema_adapter_status": "PASS",
            "target_score_formula_status": "PASS",
            "target_score_formula_name": TARGET_FORMULA_NAME,
            "real_row_formula_parity": True,
            "target_replay_rows": EXPECTED_TARGETS,
            "joint_score_used_as_tb00_score": False,
            "selection_score_used_as_tb00_score": False,
            "native_role_counts": NATIVE_ROLE_COUNTS,
            "package_role_labels_modified": False,
            "preprocessing_execution_policy": (
                PREPROCESSING_EXECUTION_POLICY
            ),
            "preprocessing_parameter_semantic_sha256": (
                next(iter(preprocessing_hashes))
            ),
            "numeric_input_parser": NUMERIC_INPUT_PARSER,
            "confirmatory_methods_executed": True,
            "scientific_metrics_computed": False,
            "authorization_boundaries": {
                "bu_registered_metric_computation_authorized": True,
                "bu_independent_metric_validation_authorized": True,
                "post_execution_model_tuning_authorized": False,
                "confirmatory_reexecution_authorized": False,
            },
        }
        write_json_atomic(paths["certificate"], certificate)

        evidence_files = [
            path
            for path in paths["output"].rglob("*")
            if path.is_file()
        ] + [
            paths["authorization"],
            paths["resume_authorization"],
            paths["formula_resume_authorization"],
            paths["report"],
            paths["certificate"],
        ]
        manifest = {
             "manifest_name": (
                "P-MVARS Phase 1D-7C4BT-R1D "
                "Exact Target-Score Formula Final Controlled Resume"
            ),
            "manifest_version": "1.2.0",
            "execution_status": "PASS",
            "execution_id": EXPECTED_EXECUTION_ID,
            "confirmatory_seed": EXPECTED_SEED,
            "artifact_sha256": {str(path.relative_to(paths["journal"])): sha256_file(path) for path in evidence_files},
            "scientific_metrics_computed": False,
            "next_stage": "BU_REGISTERED_METRICS_AND_STATISTICAL_FREEZE",
        }
        write_json_atomic(paths["manifest"], manifest)
        evidence_files.append(paths["manifest"])
        write_checksum_file(paths["evidence_checksums"], evidence_files, paths["journal"])

        archive, archive_hash = build_result_archive(root, paths)
        transition_lock(paths["bt_lock"], "VALIDATED", "SUCCESS", {
            "successful_executions": 1,
            "confirmatory_methods_executed": True,
            "scientific_metrics_computed": False,
            "recovery_completed": True,
            "role_schema_resume_completed": True,
            "target_score_formula_resume_completed": True,
            "target_score_formula_resume_authorization_sha256": (
                formula_resume_authorization_sha
            ),
            "target_score_formula_name": TARGET_FORMULA_NAME,
            "target_score_formula_real_row_parity": True,
            "target_score_formula_target_replay_rows": (
                EXPECTED_TARGETS
            ),
            "joint_score_used_as_tb00_score": False,
            "selection_score_used_as_tb00_score": False,
            "role_schema_resume_authorization_sha256": (
                role_resume_authorization_sha
            ),
            "role_schema_adapter_status": "PASS",
            "role_schema_native_counts": NATIVE_ROLE_COUNTS,
            "package_role_labels_modified": False,
            "recovery_output_path": str(paths["output"]),
            "recovery_report_sha256": sha256_file(paths["report"]),
            "recovery_certificate_sha256": sha256_file(paths["certificate"]),
            "recovery_manifest_sha256": sha256_file(paths["manifest"]),
            "recovery_result_archive_path": str(archive),
            "recovery_result_archive_sha256": archive_hash,
            "recovery_score_semantic_sha256": validation["score_semantic_sha256"],
            "recovery_ranking_semantic_sha256": validation["ranking_semantic_sha256"],
            "recovery_preprocessing_execution_policy": (
                PREPROCESSING_EXECUTION_POLICY
            ),
            "recovery_preprocessing_parameter_semantic_sha256": (
                next(iter(preprocessing_hashes))
            ),
            "recovery_numeric_input_parser": NUMERIC_INPUT_PARSER,
        })
        result = {
            "status": "PASS",
            "execution_id": EXPECTED_EXECUTION_ID,
            "score_rows": validation["score_rows"],
            "ranking_rows": validation["ranking_rows"],
            "methods": EXPECTED_METHODS,
            "output_dir": str(paths["output"]),
            "result_archive": str(archive),
            "result_archive_sha256": archive_hash,
            "confirmatory_methods_executed": True,
            "role_schema_resume_completed": True,
            "target_score_formula_resume_completed": True,
            "scientific_metrics_computed": False,
            "next_stage": "BU_REGISTERED_METRICS_AND_STATISTICAL_FREEZE",
        }
        print("=" * 100)
        print("P-MVARS BT-R1D EXACT-FORMULA FINAL RESUME: PASS")
        print("=" * 100)
        print(f"Execution ID              : {EXPECTED_EXECUTION_ID}")
        print(f"Scores / rankings         : {validation['score_rows']} / {validation['ranking_rows']}")
        print(f"Methods                   : {' / '.join(EXPECTED_METHODS)}")
        print("Fresh repeat parity       : PASS")
        print("Input-order parity        : PASS")
        print("Target formula parity     : PASS")
        print("Target replay             : 40 / 40 PASS")
        print("joint_score reused        : NO")
        print("Network attempts          : 0")
        print("Scientific metrics        : NOT COMPUTED")
        print(f"Output directory          : {paths['output']}")
        print(f"Result archive            : {archive}")
        print(f"Result archive SHA-256    : {archive_hash}")
        print("Next stage                : BU REGISTERED METRICS + STATISTICAL FREEZE")
        return result
    except Exception as exc:
        try:
            current = read_json(paths["bt_lock"]).get("status")
            if current in {
                "TARGET_SCORE_FORMULA_RESUME_AUTHORIZED",
                "TARGET_SCORE_FORMULA_RESUME_EXECUTING",
                "SCORED",
                "VALIDATED",
            }:
                transition_lock(
                    paths["bt_lock"],
                    str(current),
                    "TARGET_SCORE_FORMULA_RESUME_FAILED_AFTER_OPEN",
                    {
                    "target_score_formula_resume_failure_type": (
                        type(exc).__name__
                    ),
                    "target_score_formula_resume_failure_message": (
                        str(exc)[:20000]
                    ),
                    "target_score_formula_resume_failure_traceback": (
                        traceback.format_exc()[-30000:]
                    ),
                    "successful_executions": 0,
                    "confirmatory_methods_executed": False,
                    "scientific_metrics_computed": False,
                    "target_score_formula_resume_stage_or_output_path": str(
                        paths["output"] if published else stage
                    ),
                },
            )
        except Exception:
            pass
        raise


def synthetic_self_test() -> None:
    # Ranking tie-break must include event_time before evaluation_item_id.
    frame = pd.DataFrame({
        "replicate_id": ["R"] * 4,
        "method_id": ["TB00"] * 4,
        "method_name": ["M"] * 4,
        "evaluation_item_id": ["A", "B", "C", "D"],
        "record_id": ["1", "2", "3", "4"],
        "user_token": ["U"] * 4,
        "event_time": pd.to_datetime(["2026-01-01 00:02", "2026-01-01 00:01", "2026-01-02 00:02", "2026-01-02 00:01"]),
        "event_day": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
        "method_score": [1.0, 1.0, 1.0, 1.0],
    })
    expected = frame.sort_values(["method_id", "replicate_id", "event_day", "method_score", "event_time", "evaluation_item_id"], ascending=[True, True, True, False, True, True], kind="mergesort").copy()
    expected["daily_rank"] = expected.groupby(["method_id", "replicate_id", "event_day"], sort=False).cumcount() + 1
    for capacity in CAPACITIES:
        expected[f"selected_budget_{capacity}"] = expected["daily_rank"] <= capacity
    if expected.loc[expected["event_day"].eq("2026-01-01")].sort_values("daily_rank").iloc[0]["evaluation_item_id"] != "B":
        raise AssertionError("EVENT_TIME_TIE_BREAK_SELF_TEST_FAILED")

    with tempfile.TemporaryDirectory(prefix="pmvars_bt_r1_lock_selftest_") as temporary:
        lock_path = Path(temporary) / "lock.json"
        payload = {
            "status": "FAILED_AFTER_OPEN",
            "execution_id": EXPECTED_EXECUTION_ID,
            "state_history": [{"state": "STARTED"}, {"state": "EXECUTING"}, {"state": "FAILED_AFTER_OPEN"}],
        }
        write_json_atomic(lock_path, payload)
        transition_lock(lock_path, "FAILED_AFTER_OPEN", "RECOVERY_AUTHORIZED")
        transition_lock(lock_path, "RECOVERY_AUTHORIZED", "RECOVERY_EXECUTING")
        transition_lock(lock_path, "RECOVERY_EXECUTING", "SCORED")
        transition_lock(lock_path, "SCORED", "VALIDATED")
        transition_lock(lock_path, "VALIDATED", "SUCCESS", {"successful_executions": 1})
        if read_json(lock_path)["status"] != "SUCCESS":
            raise AssertionError("RECOVERY_LOCK_STATE_MACHINE_SELF_TEST_FAILED")
        rejected = False
        try:
            transition_lock(lock_path, "FAILED_AFTER_OPEN", "RECOVERY_AUTHORIZED")
        except RecoveryError:
            rejected = True
        if not rejected:
            raise AssertionError("INVALID_RECOVERY_TRANSITION_ACCEPTED")

    # Parity helper positive and negative.
    scores = pd.concat([frame.assign(method_id=method_id, method_name=METHOD_NAMES[method_id]) for method_id in EXPECTED_METHODS], ignore_index=True)
    rankings = scores.sort_values(["method_id", "replicate_id", "event_day", "method_score", "event_time", "evaluation_item_id"], ascending=[True, True, True, False, True, True], kind="mergesort").copy()
    rankings["daily_rank"] = rankings.groupby(["method_id", "replicate_id", "event_day"], sort=False).cumcount() + 1
    for capacity in CAPACITIES:
        rankings[f"selected_budget_{capacity}"] = rankings["daily_rank"] <= capacity
    for method_id in EXPECTED_METHODS:
        result = parity(scores, rankings, scores.copy(), rankings.copy(), method_id)
        if not all(result[key] for key in ["score_parity", "rank_parity", "selection_parity"]):
            raise AssertionError("PARITY_POSITIVE_SELF_TEST_FAILED")
    mutation = scores.copy()
    mutation.loc[0, "method_score"] += 1e-6
    if parity(scores, rankings, mutation, rankings, "TB00")["score_parity"]:
        raise AssertionError("PARITY_NEGATIVE_SELF_TEST_FAILED")

    class _FakeEngine:
        @staticmethod
        def fit_preprocessor(
            fit_frame: pd.DataFrame,
            feature_specs: list[tuple[str, str]],
        ):
            base = np.zeros(
                (len(fit_frame), EXPECTED_EFFECTIVE_DIMENSION),
                dtype=float,
            )
            rows = []
            for order, (feature_name, transform_name) in enumerate(
                feature_specs,
                start=1,
            ):
                rows.append(
                    {
                        "parameter_order": order,
                        "source_feature": feature_name,
                        "transform": transform_name,
                        "fit_missing_count": 0,
                        "fit_median_after_transform": 0.0,
                        "missing_indicator_appended": (
                            feature_name
                            in {
                                "is_new_counterparty_45d",
                                "prior_user_counterparty_count_45d",
                            }
                        ),
                        "robust_scaler_center": 0.0,
                        "robust_scaler_scale": 1.0,
                        "effective_model_dimension": (
                            EXPECTED_EFFECTIVE_DIMENSION
                        ),
                    }
                )
            names = [
                feature_name
                for feature_name, _ in feature_specs
            ] + [
                "is_new_counterparty_45d__missing",
                "prior_user_counterparty_count_45d__missing",
            ]
            return base, rows, names

        @staticmethod
        def apply_preprocessor(
            fit_frame: pd.DataFrame,
            feature_specs: list[tuple[str, str]],
            rows: list[dict[str, Any]],
        ):
            return np.zeros(
                (len(fit_frame), EXPECTED_EFFECTIVE_DIMENSION),
                dtype=float,
            )

    fake_specs = [
        (f"feature_{index:02d}", "identity")
        for index in range(1, 13)
    ] + [
        ("is_new_counterparty_45d", "identity"),
        ("prior_user_counterparty_count_45d", "log1p"),
    ]
    fake_fit = pd.DataFrame(
        {
            name: np.zeros(542)
            for name, _ in fake_specs
        }
    )
    fake_fit_x, fake_rows, fake_names = (
        _FakeEngine.fit_preprocessor(
            fake_fit,
            fake_specs,
        )
    )
    (
        checked_fit_x,
        checked_rows,
        checked_names,
        checked_audit,
    ) = engine_native_preprocessing(
        _FakeEngine,
        fake_fit,
        fake_specs,
        fake_rows,
    )
    if not np.array_equal(fake_fit_x, checked_fit_x):
        raise AssertionError(
            "ENGINE_NATIVE_HELPER_MATRIX_SELF_TEST_FAILED"
        )
    if fake_rows != checked_rows or fake_names != checked_names:
        raise AssertionError(
            "ENGINE_NATIVE_HELPER_PARAMETER_SELF_TEST_FAILED"
        )
    if (
        checked_audit["execution_policy"]
        != PREPROCESSING_EXECUTION_POLICY
    ):
        raise AssertionError(
            "ENGINE_NATIVE_HELPER_POLICY_SELF_TEST_FAILED"
        )

    synthetic_roles = pd.DataFrame(
        {
            "replicate_id": ["R"] * 6,
            "evaluation_item_id": [
                "B1",
                "B2",
                "B3",
                "B4",
                "T1",
                "C1",
            ],
            "record_id": ["1", "2", "3", "4", "5", "6"],
            "source_comparison_item_id": [
                "",
                "",
                "",
                "",
                "CMP_T1",
                "CMP_C1",
            ],
            "population_role": [
                "ELIGIBLE_BACKGROUND",
                "ELIGIBLE_BACKGROUND",
                "ELIGIBLE_BACKGROUND",
                "ELIGIBLE_BACKGROUND",
                "REGISTERED_TARGET",
                "MATCHED_CONTROL",
            ],
        }
    )
    synthetic_targets = pd.DataFrame(
        {"evaluation_item_id": ["T1"]}
    )
    synthetic_controls = pd.DataFrame(
        {"evaluation_item_id": ["C1"]}
    )
    original_native_counts = dict(NATIVE_ROLE_COUNTS)
    try:
        NATIVE_ROLE_COUNTS.clear()
        NATIVE_ROLE_COUNTS.update(
            {
                "ELIGIBLE_BACKGROUND": 4,
                "REGISTERED_TARGET": 1,
                "MATCHED_CONTROL": 1,
            }
        )
        role_audit = validate_confirmatory_role_schema(
            {
                "roles": synthetic_roles,
                "targets": synthetic_targets,
                "controls": synthetic_controls,
            }
        )
        if role_audit["status"] != "PASS":
            raise AssertionError(
                "NATIVE_ROLE_SCHEMA_POSITIVE_SELF_TEST_FAILED"
            )

        mutated_roles = synthetic_roles.copy()
        mutated_roles.loc[
            mutated_roles["evaluation_item_id"].eq("T1"),
            "population_role",
        ] = "REGISTERED_S01_TARGET"
        rejected = False
        try:
            validate_confirmatory_role_schema(
                {
                    "roles": mutated_roles,
                    "targets": synthetic_targets,
                    "controls": synthetic_controls,
                }
            )
        except RecoveryError:
            rejected = True
        if not rejected:
            raise AssertionError(
                "NATIVE_ROLE_SCHEMA_NEGATIVE_SELF_TEST_FAILED"
            )
    finally:
        NATIVE_ROLE_COUNTS.clear()
        NATIVE_ROLE_COUNTS.update(original_native_counts)

    with tempfile.TemporaryDirectory(
        prefix="pmvars_bt_role_resume_lock_selftest_"
    ) as temporary:
        resume_lock_path = Path(temporary) / "lock.json"
        write_json_atomic(
            resume_lock_path,
            {
                "status": "RECOVERY_FAILED_AFTER_OPEN",
                "execution_id": EXPECTED_EXECUTION_ID,
                "state_history": [
                    {"state": "STARTED"},
                    {"state": "EXECUTING"},
                    {"state": "FAILED_AFTER_OPEN"},
                    {"state": "RECOVERY_AUTHORIZED"},
                    {"state": "RECOVERY_EXECUTING"},
                    {"state": "RECOVERY_FAILED_AFTER_OPEN"},
                ],
            },
        )
        transition_lock(
            resume_lock_path,
            "RECOVERY_FAILED_AFTER_OPEN",
            "ROLE_SCHEMA_RESUME_AUTHORIZED",
        )
        transition_lock(
            resume_lock_path,
            "ROLE_SCHEMA_RESUME_AUTHORIZED",
            "ROLE_SCHEMA_RESUME_EXECUTING",
        )
        transition_lock(
            resume_lock_path,
            "ROLE_SCHEMA_RESUME_EXECUTING",
            "SCORED",
        )
        transition_lock(
            resume_lock_path,
            "SCORED",
            "VALIDATED",
        )
        transition_lock(
            resume_lock_path,
            "VALIDATED",
            "SUCCESS",
        )
        if read_json(resume_lock_path)["status"] != "SUCCESS":
            raise AssertionError(
                "ROLE_SCHEMA_RESUME_LOCK_SELF_TEST_FAILED"
            )

    observed_roundoff = 7.275957614183426e-12
    if not (
        observed_roundoff > PREPROCESSING_PARAMETER_ATOL
        and observed_roundoff <= PREPROCESSING_MATRIX_ATOL
    ):
        raise AssertionError("NUMERIC_HOTFIX_ACCEPTANCE_SELF_TEST_FAILED")
    if 2.0e-11 <= PREPROCESSING_MATRIX_ATOL:
        raise AssertionError("NUMERIC_HOTFIX_REJECTION_SELF_TEST_FAILED")

    synthetic_abs_z = pd.Series([0.0, 3.0, np.nan])
    synthetic_pct = pd.Series([0.5, 0.95, 0.9])
    synthetic_score = amount_view_score_from_features(
        synthetic_abs_z,
        synthetic_pct,
    )
    expected_second = (
        0.70 * (1.0 - np.exp(-1.0))
        + 0.30 * 0.9
    )
    if abs(float(synthetic_score.iloc[0]) - 0.0) > 1e-15:
        raise AssertionError(
            "AMOUNT_FORMULA_ZERO_SELF_TEST_FAILED"
        )
    if abs(
        float(synthetic_score.iloc[1]) - expected_second
    ) > 1e-15:
        raise AssertionError(
            "AMOUNT_FORMULA_FINITE_SELF_TEST_FAILED"
        )
    if abs(float(synthetic_score.iloc[2]) - 0.8) > 1e-15:
        raise AssertionError(
            "AMOUNT_FORMULA_TAIL_FALLBACK_SELF_TEST_FAILED"
        )

    # ULP-aware replay: the observed server failure was exactly one
    # representable-step-scale difference for a very large ratio.
    large_ratio = 1.0e12
    adjacent_ratio = np.nextafter(
        large_ratio,
        math.inf,
    )
    adjacent_contract = numeric_replay_contract(
        "current_outflow_to_prior_inflow_ratio_24h",
        large_ratio,
        adjacent_ratio,
    )
    if adjacent_contract["pass"] is not True:
        raise AssertionError(
            "ULP_AWARE_RATIO_ACCEPTANCE_SELF_TEST_FAILED"
        )

    distant_ratio = large_ratio
    for _ in range(32):
        distant_ratio = np.nextafter(
            distant_ratio,
            math.inf,
        )
    distant_contract = numeric_replay_contract(
        "current_outflow_to_prior_inflow_ratio_24h",
        large_ratio,
        distant_ratio,
    )
    if distant_contract["pass"] is True:
        raise AssertionError(
            "ULP_AWARE_RATIO_REJECTION_SELF_TEST_FAILED"
        )

    strict_contract = numeric_replay_contract(
        "amount_abs_robust_z",
        3.0,
        3.0 + 1e-8,
    )
    if strict_contract["pass"] is True:
        raise AssertionError(
            "STRICT_SCORE_FEATURE_REJECTION_SELF_TEST_FAILED"
        )

    source_of_execute = inspect.getsource(
        execute_recovery
    )
    normalized_execute_source = " ".join(
        source_of_execute.split()
    )
    stale_filter_pattern = (
        '.eq("BD_REF00_CONTROLLED_SCORE"), '
        '"pmvars_reference_admitted"'
    )
    if stale_filter_pattern in normalized_execute_source:
        raise AssertionError(
            "STALE_BD_TARGET_SOURCE_LABEL_SELF_TEST_FAILED"
        )
    if (
        "tb00_targets_exact_formula_admitted"
        not in source_of_execute
        or "TARGET_SCORE_SOURCE_LABEL"
        not in source_of_execute
    ):
        raise AssertionError(
            "TARGET_FORMULA_SOURCE_LABEL_BINDING_SELF_TEST_FAILED"
        )

    forbidden_source = (
        inspect.getsource(build_confirmatory_pmvars)
        if "inspect" in globals()
        else ""
    )
    if forbidden_source and (
        'row["joint_score"]' in forbidden_source
        or 'row["selection_score"]' in forbidden_source
    ):
        raise AssertionError(
            "TARGET_SELECTION_SCORE_LEAKAGE_SELF_TEST_FAILED"
        )

    with tempfile.TemporaryDirectory(
        prefix="pmvars_bt_formula_resume_lock_selftest_"
    ) as temporary:
        formula_lock = Path(temporary) / "lock.json"
        write_json_atomic(
            formula_lock,
            {
                "status": "ROLE_SCHEMA_RESUME_FAILED_AFTER_OPEN",
                "execution_id": EXPECTED_EXECUTION_ID,
                "state_history": [
                    {"state": "ROLE_SCHEMA_RESUME_FAILED_AFTER_OPEN"}
                ],
            },
        )
        transition_lock(
            formula_lock,
            "ROLE_SCHEMA_RESUME_FAILED_AFTER_OPEN",
            "TARGET_SCORE_FORMULA_RESUME_AUTHORIZED",
        )
        transition_lock(
            formula_lock,
            "TARGET_SCORE_FORMULA_RESUME_AUTHORIZED",
            "TARGET_SCORE_FORMULA_RESUME_EXECUTING",
        )
        transition_lock(
            formula_lock,
            "TARGET_SCORE_FORMULA_RESUME_EXECUTING",
            "SCORED",
        )
        transition_lock(
            formula_lock,
            "SCORED",
            "VALIDATED",
        )
        transition_lock(
            formula_lock,
            "VALIDATED",
            "SUCCESS",
        )
        if read_json(formula_lock)["status"] != "SUCCESS":
            raise AssertionError(
                "FORMULA_RESUME_LOCK_STATE_MACHINE_SELF_TEST_FAILED"
            )

    print("BT-R1D exact-formula final resume self-test: PASS")
    print("Correct event-time tie-break: PASS")
    print("Recovery lock state machine: PASS")
    print("Invalid transition rejection: PASS")
    print("Parity positive/negative tests: PASS")
    print("Engine-native preprocessing helper: PASS")
    print("Frozen registry parameter audit: PASS")
    print("Native role-schema positive/negative tests: PASS")
    print("Exact amount formula positive/fallback tests: PASS")
    print("ULP-aware ratio acceptance/rejection tests: PASS")
    print("Strict score-driving feature tolerance test: PASS")
    print("Final firewall source-label consistency test: PASS")
    print("Target selection-score leakage firewall: PASS")
    print("Exact-formula final resume lock state machine: PASS")
    print("Post-authorization resume lock state machine: PASS")
    print("Observed 7.275957614183426e-12 matrix roundoff: ACCEPTED")
    print("Matrix deviation above 1e-11: REJECTED")
    print("Live Track-B execution: NOT PERFORMED")
    print("Scientific metrics: NOT COMPUTED")


def main() -> None:
    parser = argparse.ArgumentParser(description="P-MVARS BT-R1D exact-formula final controlled resume")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--root", required=True)
    canary_parser = subparsers.add_parser("canary")
    canary_parser.add_argument("--root", required=True)
    formula_parser = subparsers.add_parser("formula-audit")
    formula_parser.add_argument("--root", required=True)
    registry_parser = subparsers.add_parser(
        "registry-audit"
    )
    registry_parser.add_argument("--root", required=True)
    worker_parser = subparsers.add_parser("worker")
    worker_parser.add_argument("--root", required=True)
    worker_parser.add_argument("--mode", required=True, choices=RUN_MODES)
    worker_parser.add_argument("--pmvars-registry", required=True)
    worker_parser.add_argument("--output-dir", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--root", required=True)
    run_parser.add_argument("--authorization-token", required=True)
    args = parser.parse_args()

    if args.command == "self-test":
        synthetic_self_test()
    elif args.command == "preflight":
        result = preflight(Path(args.root).expanduser().resolve(), run_canary=False)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=str))
    elif args.command == "canary":
        result = development_canary(Path(args.root).expanduser().resolve())
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=str))
    elif args.command == "formula-audit":
        result = preflight(
            Path(args.root).expanduser().resolve(),
            run_canary=False,
            run_formula_audit=True,
        )
        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                default=str,
            )
        )
    elif args.command == "registry-audit":
        result = preflight(
            Path(args.root).expanduser().resolve(),
            run_canary=False,
            run_formula_audit=True,
        )
        payload = {
            "status": "PASS",
            "preauthorization_pmvars_registry": result[
                "preauthorization_pmvars_registry"
            ],
            "runtime_readiness": result[
                "runtime_readiness"
            ],
            "target_formula_bridge": result[
                "target_formula_bridge"
            ],
            "real_row_formula_parity": result[
                "real_row_formula_parity"
            ],
        }
        print(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                default=str,
            )
        )
    elif args.command == "worker":
        result = run_worker(
            Path(args.root).expanduser().resolve(),
            args.mode,
            Path(args.pmvars_registry).expanduser().resolve(),
            Path(args.output_dir).expanduser().resolve(),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=str))
    elif args.command == "run":
        result = execute_recovery(Path(args.root).expanduser().resolve(), args.authorization_token)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=str))
    else:
        raise RecoveryError(f"UNKNOWN_COMMAND:{args.command}")


if __name__ == "__main__":
    main()
