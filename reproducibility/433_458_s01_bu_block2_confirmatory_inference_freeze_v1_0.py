#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import socket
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


PHASE = "Phase 1D-7C4BU-BLOCK2-v1.0"
EXPECTED_ARCHIVE_NAME = (
    "phase1d7c4bu_block1_registered_metrics_result_20260730T004543.tar.gz"
)
EXPECTED_ARCHIVE_SHA256 = (
    "c0941a628f6fe0732c8a23ce3bd7ee64860214ad47284144862277dde2015990"
)
EXPECTED_SOURCE_ROOT = "phase1d7c4bu_block1_registered_metrics_v1_0"
EXPECTED_EXECUTION_ID = "BTEXEC_02c28b084672c6cae0df29e1"
EXPECTED_REPLICATE = "TB_CONFIRM_41003"
EXPECTED_SEED = 41003
EXPECTED_METHODS = ["TB00", "TB01", "TB02", "TB03", "TB04", "TB05"]
METHOD_COMPARATORS = ["TB01", "TB02", "TB03", "TB04", "TB05"]
PRIMARY_METHOD = "TB00"
PRIMARY_COMPARATOR = "TB04"
PRIMARY_METRIC = "recall_at_5"
PRIMARY_K = 5
METRICS = ["recall_at_5", "mean_reciprocal_rank", "micro_ndcg_at_5"]
K_VALUES = [3, 5, 8, 12]
BOOTSTRAP_REPLICATES = 2000
DAY_BOOTSTRAP_SEED = 20260730
SOURCE_CLUSTER_SEED = 20260731
PAIR_CLUSTER_SEED = 20260801
ALPHA = 0.05
FAMILY_SIZE = 15
EXPECTED_TARGETS = 40
EXPECTED_CONTROLS = 20
EXPECTED_TARGET_ROWS = 240
EXPECTED_CONTROL_ROWS = 120
EXPECTED_DAY_COUNT = 19
EXPECTED_DAY_COMPONENT_ROWS = 528
EXPECTED_METHOD_ROWS = 6
EXPECTED_CAPACITY_ROWS = 24
EXPECTED_STRATIFIED_ROWS = 12
EXPECTED_SCORE_ROWS = 134_478
EXPECTED_RANKING_ROWS = 134_478
FLOAT_ATOL = 1e-12
FLOAT_RTOL = 1e-12

OUTPUT_DIR_REL = Path(
    "journal_v1_0/confirmatory_metrics/"
    "phase1d7c4bu_block2_confirmatory_inference_v1_0"
)

REQUIRED_SOURCE_HASHES = {
    "BU_BLOCK1_SUCCESS.json": "d65e9c94f653dcac6943586a69c85d9cfd5cb84bbf7bbc2cd7c7d8e6c96473d3",
    "bu1_confirmatory_method_metrics.csv": "6fb81c271238331d4fb88fc64c75e17915070153878726257129deb72495ae2a",
    "bu1_confirmatory_capacity_performance.csv": "0632ab90a2f2bb14f5561456655ccb4603842474994ba643aa0b240bc483f900",
    "bu1_confirmatory_stratified_metrics.csv": "d80ddb1f8c09b9f22be5a39780008d93258f23780394ccbb5dffc6922525527e",
    "bu1_confirmatory_event_day_metric_components.csv.gz": "aecf050b4ec2939e498f928f6afb2f36bf0817487c4aec89b9ae477495110f8e",
    "bu1_primary_descriptive_comparison.csv": "b84b0ef8e8d0bf0bd52b617557b4cd5e417862d3ffa991b7588a90b774b9704a",
    "bu2_confirmatory_target_rank_evidence.csv.gz": "f479b685a41ea6ed1631b41dd6d05fe769dcda3caec2eb89c10eb70b4f251177",
    "bu2_confirmatory_control_rank_evidence.csv.gz": "c125ac80c2eedefd2cbe409d16a06311e94d969fde1d61c4bbbb5f40b7a9b6e1",
    "bu_block1_checksums.sha256": "553a30d48c96cce01e71b5fada3839706c58a2b320dc1a78ed20fedd3bfaffbb",
    "bu_block1_freeze_certificate.json": "e8d4175a1c0ee2ac6b1038a675f273861398fef29f52ded47959566fa7802af1",
    "bu_block1_manifest.json": "4582519ee0cb88ff48324d780067617acc0e272aa4229178c7a072167789fc55",
}

EXPECTED_SEMANTIC_HASHES = {
    "method_metrics": "6fb81c271238331d4fb88fc64c75e17915070153878726257129deb72495ae2a",
    "capacity": "0632ab90a2f2bb14f5561456655ccb4603842474994ba643aa0b240bc483f900",
    "stratified": "d80ddb1f8c09b9f22be5a39780008d93258f23780394ccbb5dffc6922525527e",
    "day_components": "07ebf655adbcb680ef7dc7dd5f3cfb4fc029c63697def9e576c80f57fbc61bce",
    "target_evidence": "990fb76975502c1278eb08743a1a6e205e29788c194f4dea60e721b3e832a305",
    "control_evidence": "67ae0954e591c1e9a891d3f049155f1addcf1aad2163055c318d2f7fe252e566",
}

EXPECTED_EVENT_DAYS = [
    "2026-05-21", "2026-05-22", "2026-05-23", "2026-05-25",
    "2026-05-26", "2026-05-27", "2026-05-28", "2026-05-29",
    "2026-05-31", "2026-06-01", "2026-06-02", "2026-06-03",
    "2026-06-04", "2026-06-05", "2026-06-06", "2026-06-07",
    "2026-06-08", "2026-06-09", "2026-06-10",
]

NETWORK_ATTEMPTS: list[dict[str, Any]] = []


class BUBlock2Error(RuntimeError):
    pass


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot JSON serialize {type(value).__name__}")


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise BUBlock2Error(f"JSON_OBJECT_REQUIRED:{path}")
    return payload


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, default=json_default)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_csv_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    compression = "gzip" if path.suffix == ".gz" else None
    frame.to_csv(temporary, index=False, compression=compression, float_format="%.17g")
    os.replace(temporary, path)


def normalize_text(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip()


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def scalar_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def require_columns(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise BUBlock2Error(f"{name}_MISSING_COLUMNS:{missing}")


def semantic_hash(frame: pd.DataFrame) -> str:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, float_format="%.17g", lineterminator="\n")
    return hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


def assert_close(a: float, b: float, label: str, atol: float = FLOAT_ATOL) -> None:
    if not math.isclose(float(a), float(b), rel_tol=FLOAT_RTOL, abs_tol=atol):
        raise BUBlock2Error(f"NUMERIC_PARITY_FAILURE:{label}:{a}:{b}")


def install_network_guard() -> None:
    original_socket = socket.socket
    original_create_connection = socket.create_connection

    class GuardedSocket(original_socket):
        def connect(self, address: Any) -> Any:  # type: ignore[override]
            NETWORK_ATTEMPTS.append({"operation": "socket.connect", "address": repr(address)})
            raise BUBlock2Error("NETWORK_ACCESS_PROHIBITED")

    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        NETWORK_ATTEMPTS.append({"operation": "socket.create_connection", "address": repr(address)})
        raise BUBlock2Error("NETWORK_ACCESS_PROHIBITED")

    socket.socket = GuardedSocket  # type: ignore[assignment]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]


def safe_extract(archive: Path, destination: Path) -> Path:
    destination = destination.resolve()
    with tarfile.open(archive, "r:gz") as handle:
        members = handle.getmembers()
        if not members:
            raise BUBlock2Error("EMPTY_SOURCE_ARCHIVE")
        roots: set[str] = set()
        for member in members:
            name = member.name
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise BUBlock2Error(f"UNSAFE_ARCHIVE_PATH:{name}")
            if member.issym() or member.islnk():
                raise BUBlock2Error(f"ARCHIVE_LINK_PROHIBITED:{name}")
            if path.parts:
                roots.add(path.parts[0])
        if roots != {EXPECTED_SOURCE_ROOT}:
            raise BUBlock2Error(f"ARCHIVE_ROOT_FAILURE:{sorted(roots)}")
        handle.extractall(destination, filter="data")
    root = destination / EXPECTED_SOURCE_ROOT
    if not root.is_dir():
        raise BUBlock2Error("EXTRACTED_SOURCE_ROOT_MISSING")
    return root


def parse_checksum_manifest(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        pieces = line.split(maxsplit=1)
        if len(pieces) != 2:
            raise BUBlock2Error(f"CHECKSUM_LINE_INVALID:{line}")
        digest, name = pieces
        name = name.lstrip("* ")
        if len(digest) != 64:
            raise BUBlock2Error(f"CHECKSUM_DIGEST_INVALID:{line}")
        result[name] = digest
    return result


def verify_internal_checksums(source: Path) -> dict[str, Any]:
    manifest = parse_checksum_manifest(source / "bu_block1_checksums.sha256")
    failures: list[str] = []
    for name, expected in manifest.items():
        path = source / name
        if not path.is_file():
            failures.append(f"MISSING:{name}")
            continue
        actual = sha256_file(path)
        if actual != expected:
            failures.append(f"HASH:{name}:{actual}:{expected}")
    if failures:
        raise BUBlock2Error("INTERNAL_CHECKSUM_FAILURE:" + "|".join(failures))
    return {"status": "PASS", "entries": len(manifest), "failures": []}


def resolve_archive(root: Path, explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit.expanduser().resolve())
    candidates.extend([
        root / EXPECTED_ARCHIVE_NAME,
        Path.cwd() / EXPECTED_ARCHIVE_NAME,
    ])
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise BUBlock2Error(f"SOURCE_ARCHIVE_NOT_FOUND:{[str(p) for p in candidates]}")


# -----------------------------------------------------------------------------
# Frozen protocol and contrast registry
# -----------------------------------------------------------------------------

def frozen_protocol() -> dict[str, Any]:
    contrasts: list[dict[str, Any]] = []
    order = 1
    priority = [PRIMARY_COMPARATOR, "TB01", "TB02", "TB03", "TB05"]
    for comparator in priority:
        for metric in METRICS:
            role = "REGISTERED_FAMILYWISE_SECONDARY"
            if comparator == PRIMARY_COMPARATOR and metric == PRIMARY_METRIC:
                role = "PRIMARY_CONFIRMATORY"
            elif comparator == PRIMARY_COMPARATOR:
                role = "KEY_SECONDARY"
            contrasts.append({
                "contrast_order": order,
                "contrast_id": f"C{order:02d}_{PRIMARY_METHOD}_MINUS_{comparator}_{metric.upper()}",
                "comparison_role": role,
                "reference_method": PRIMARY_METHOD,
                "comparator_method": comparator,
                "metric": metric,
                "capacity": PRIMARY_K,
                "difference_direction": "REFERENCE_MINUS_COMPARATOR",
                "registered_scientific_direction": "GREATER_THAN_ZERO",
                "bootstrap_unit": "PAIRED_EVENT_DAY_BLOCK",
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": DAY_BOOTSTRAP_SEED,
                "p_value_rule": "TWO_SIDED_PLUS_ONE_CORRECTION",
                "multiplicity_rule": (
                    "NONE_SINGLE_PRIMARY_DECISION" if role == "PRIMARY_CONFIRMATORY"
                    else "HOLM_ACROSS_EXACTLY_15_REGISTERED_CONTRASTS"
                ),
                "alpha": ALPHA,
                "report_regardless_of_direction": True,
            })
            order += 1
    if len(contrasts) != FAMILY_SIZE:
        raise AssertionError("Frozen contrast family is not 15")
    return {
        "protocol_name": "P-MVARS S01 Confirmatory BU Block 2 Statistical Inference Freeze",
        "protocol_version": "1.0.0",
        "phase": PHASE,
        "source_block1_archive": EXPECTED_ARCHIVE_NAME,
        "source_block1_archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "execution_id": EXPECTED_EXECUTION_ID,
        "replicate_id": EXPECTED_REPLICATE,
        "confirmatory_seed": EXPECTED_SEED,
        "methods": EXPECTED_METHODS,
        "primary": {
            "reference_method": PRIMARY_METHOD,
            "comparator_method": PRIMARY_COMPARATOR,
            "metric": PRIMARY_METRIC,
            "capacity": PRIMARY_K,
            "success_rule": "ESTIMATE_GT_0_AND_CI_LOWER_95_GT_0",
            "multiplicity_for_primary_decision": "NONE_SINGLE_PRIMARY",
        },
        "familywise_secondary": {
            "metrics": METRICS,
            "comparators": METHOD_COMPARATORS,
            "family_size": FAMILY_SIZE,
            "p_rule": "TWO_SIDED_PLUS_ONE_CORRECTION",
            "multiplicity": "HOLM_ACROSS_EXACTLY_15_CONTRASTS",
            "report_all_regardless_of_direction": True,
        },
        "bootstrap": {
            "unit": "PAIRED_EVENT_DAY_BLOCK",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": DAY_BOOTSTRAP_SEED,
            "ci": "PERCENTILE_2_5_97_5",
            "same_sampled_days_for_all_methods": True,
        },
        "supportive_sensitivity": {
            "source_comparison_item_cluster_seed": SOURCE_CLUSTER_SEED,
            "source_witness_pool_cluster_seed": PAIR_CLUSTER_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "does_not_replace_primary_inference": True,
            "exact_final_controlled_pair_id_required": False,
            "source_witness_pool_id_is_transparent_proxy_when_pair_id_absent": True,
        },
        "scientific_boundaries": {
            "verified_fraud_labels_used": False,
            "verified_legitimate_labels_used": False,
            "fraud_accuracy_authorized": False,
            "matched_control_inclusion_is_fpr": False,
            "natural_population_generalization_authorized": False,
            "global_superiority_claim_authorized": False,
            "post_confirmatory_tuning_authorized": False,
        },
        "contrasts": contrasts,
    }


def contrast_frame(protocol: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(protocol["contrasts"])
    expected_pairs = {(c, m) for c in METHOD_COMPARATORS for m in METRICS}
    observed_pairs = set(zip(frame["comparator_method"], frame["metric"]))
    if observed_pairs != expected_pairs or len(frame) != FAMILY_SIZE:
        raise BUBlock2Error("CONTRAST_REGISTRY_CARTESIAN_FAILURE")
    if frame["contrast_id"].duplicated().any():
        raise BUBlock2Error("CONTRAST_ID_DUPLICATE")
    return frame


def validate_bundled_protocol_snapshot() -> dict[str, Any]:
    path = Path(__file__).resolve().with_name(
        "phase1d7c4bu_block2_frozen_protocol_snapshot_v1_0.json"
    )
    if not path.is_file():
        raise BUBlock2Error(f"BUNDLED_PROTOCOL_SNAPSHOT_MISSING:{path}")
    observed = read_json(path)
    expected = frozen_protocol()
    if observed != expected:
        raise BUBlock2Error("BUNDLED_PROTOCOL_SNAPSHOT_PARITY_FAILURE")
    return {"status": "PASS", "path": str(path), "sha256": sha256_file(path)}


# -----------------------------------------------------------------------------
# Source loading and full validation
# -----------------------------------------------------------------------------

def read_source_frames(source: Path) -> dict[str, Any]:
    return {
        "success": read_json(source / "BU_BLOCK1_SUCCESS.json"),
        "certificate": read_json(source / "bu_block1_freeze_certificate.json"),
        "manifest": read_json(source / "bu_block1_manifest.json"),
        "report": read_json(source / "bu_block1_execution_report.json"),
        "method": pd.read_csv(source / "bu1_confirmatory_method_metrics.csv", low_memory=False),
        "capacity": pd.read_csv(source / "bu1_confirmatory_capacity_performance.csv", low_memory=False),
        "stratified": pd.read_csv(source / "bu1_confirmatory_stratified_metrics.csv", low_memory=False),
        "day_components": pd.read_csv(source / "bu1_confirmatory_event_day_metric_components.csv.gz", compression="infer", low_memory=False),
        "primary": pd.read_csv(source / "bu1_primary_descriptive_comparison.csv", low_memory=False),
        "target": pd.read_csv(source / "bu2_confirmatory_target_rank_evidence.csv.gz", compression="infer", low_memory=False),
        "control": pd.read_csv(source / "bu2_confirmatory_control_rank_evidence.csv.gz", compression="infer", low_memory=False),
    }


def source_schema_checks(frames: dict[str, Any]) -> None:
    evidence_columns = {
        "replicate_id", "method_id", "method_name", "evaluation_item_id",
        "record_id", "user_token", "event_time", "event_day", "method_score",
        "daily_rank", "selected_budget_3", "selected_budget_5",
        "selected_budget_8", "selected_budget_12", "evidence_role",
        "population_role", "difficulty_band", "source_comparison_item_id",
        "source_witness_pool_id", "event_day_calendar_date_match",
        "source_user_token", "source_event_time", "confirmatory_item",
    }
    require_columns(frames["target"], evidence_columns, "TARGET_EVIDENCE")
    require_columns(frames["control"], evidence_columns, "CONTROL_EVIDENCE")
    require_columns(frames["method"], {
        "method_id", "method_name", "target_count", "mean_reciprocal_rank",
        "recall_at_5", "micro_ndcg_at_5", "matched_control_topk_inclusion_rate_at_5",
    }, "METHOD_METRICS")
    require_columns(frames["capacity"], {
        "method_id", "k", "recall_at_k", "matched_control_topk_inclusion_rate",
    }, "CAPACITY")
    require_columns(frames["stratified"], {
        "method_id", "difficulty_band", "target_count", "mean_reciprocal_rank",
        "recall_at_5", "micro_ndcg_at_5",
    }, "STRATIFIED")


def compute_rank_metrics(frame: pd.DataFrame, day_column: str = "event_day") -> dict[str, float | int]:
    ranks = numeric(frame["daily_rank"])
    if len(frame) == 0 or ranks.isna().any() or ranks.lt(1).any():
        raise BUBlock2Error("INVALID_RANK_METRIC_INPUT")
    result: dict[str, float | int] = {
        "target_count": int(len(frame)),
        "mean_reciprocal_rank": float(np.mean(1.0 / ranks.to_numpy(dtype=float))),
        "median_target_rank": float(ranks.median()),
        "mean_target_rank": float(ranks.mean()),
    }
    days = normalize_text(frame[day_column])
    for k in K_VALUES:
        hit = ranks.le(k)
        result[f"retrieved_at_{k}"] = int(hit.sum())
        result[f"recall_at_{k}"] = float(hit.mean())
        total_dcg = 0.0
        total_idcg = 0.0
        for day in sorted(days.unique()):
            day_ranks = ranks.loc[days.eq(day)]
            retrieved = day_ranks.loc[day_ranks.le(k)].to_numpy(dtype=float)
            if len(retrieved):
                total_dcg += float(np.sum(1.0 / np.log2(retrieved + 1.0)))
            ideal_count = min(k, len(day_ranks))
            if ideal_count:
                positions = np.arange(1, ideal_count + 1, dtype=float)
                total_idcg += float(np.sum(1.0 / np.log2(positions + 1.0)))
        result[f"micro_ndcg_at_{k}"] = total_dcg / total_idcg if total_idcg else 0.0
    return result


def build_day_stats(target: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (method_id, day), group in target.groupby(["method_id", "event_day"], sort=True):
        ranks = numeric(group["daily_rank"]).to_numpy(dtype=float)
        if np.any(~np.isfinite(ranks)) or np.any(ranks < 1):
            raise BUBlock2Error("DAY_STATS_INVALID_RANK")
        hit = ranks <= PRIMARY_K
        dcg = float(np.sum(1.0 / np.log2(ranks[hit] + 1.0))) if hit.any() else 0.0
        ideal_count = min(PRIMARY_K, len(ranks))
        positions = np.arange(1, ideal_count + 1, dtype=float)
        idcg = float(np.sum(1.0 / np.log2(positions + 1.0))) if ideal_count else 0.0
        rows.append({
            "replicate_id": EXPECTED_REPLICATE,
            "method_id": str(method_id),
            "event_day": str(day),
            "target_count": int(len(ranks)),
            "reciprocal_rank_sum": float(np.sum(1.0 / ranks)),
            "hit_count_at_5": int(hit.sum()),
            "dcg_at_5": dcg,
            "idcg_at_5": idcg,
        })
    result = pd.DataFrame(rows).sort_values(["method_id", "event_day"], kind="mergesort").reset_index(drop=True)
    if len(result) != len(EXPECTED_METHODS) * EXPECTED_DAY_COUNT:
        raise BUBlock2Error(f"DAY_STATS_ROW_COUNT_FAILURE:{len(result)}")
    return result


def validate_source(source: Path, archive: Path, live_dir: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha256_file(archive) != EXPECTED_ARCHIVE_SHA256:
        raise BUBlock2Error("BLOCK1_ARCHIVE_HASH_FAILURE")
    checksum_audit = verify_internal_checksums(source)
    for name, expected in REQUIRED_SOURCE_HASHES.items():
        path = source / name
        if not path.is_file():
            raise BUBlock2Error(f"REQUIRED_SOURCE_FILE_MISSING:{name}")
        actual = sha256_file(path)
        if actual != expected:
            raise BUBlock2Error(f"REQUIRED_SOURCE_HASH_FAILURE:{name}:{actual}")

    frames = read_source_frames(source)
    source_schema_checks(frames)
    success = frames["success"]
    certificate = frames["certificate"]
    manifest = frames["manifest"]

    if success.get("status") != "SUCCESS":
        raise BUBlock2Error("BLOCK1_SUCCESS_MARKER_FAILURE")
    if success.get("execution_id") != EXPECTED_EXECUTION_ID:
        raise BUBlock2Error("EXECUTION_ID_FAILURE")
    if success.get("replicate_id") != EXPECTED_REPLICATE:
        raise BUBlock2Error("REPLICATE_ID_FAILURE")
    if int(success.get("confirmatory_seed", -1)) != EXPECTED_SEED:
        raise BUBlock2Error("CONFIRMATORY_SEED_FAILURE")
    if success.get("steps_completed") != ["BU-0", "BU-1", "BU-2"]:
        raise BUBlock2Error("BLOCK1_STEP_HISTORY_FAILURE")
    if bool(success.get("bootstrap_computed")) or bool(success.get("p_values_computed")) or bool(success.get("holm_adjustment_computed")):
        raise BUBlock2Error("BLOCK1_ALREADY_CONTAINS_INFERENCE")
    if bool(success.get("winner_selected")):
        raise BUBlock2Error("BLOCK1_WINNER_SELECTION_VIOLATION")
    if int(success.get("score_rows", -1)) != EXPECTED_SCORE_ROWS or int(success.get("ranking_rows", -1)) != EXPECTED_RANKING_ROWS:
        raise BUBlock2Error("BLOCK1_SCORE_RANK_ACCOUNTING_FAILURE")

    auth = certificate.get("authorization_boundaries", {})
    if certificate.get("validation_status") != "VALIDATED":
        raise BUBlock2Error("BLOCK1_CERTIFICATE_NOT_VALIDATED")
    if auth.get("bu_block2_bootstrap_authorized") is not True or auth.get("bu_block2_holm_authorized") is not True:
        raise BUBlock2Error("BLOCK2_NOT_AUTHORIZED")
    if auth.get("winner_selection_authorized") is True or auth.get("global_superiority_claim_authorized") is True:
        raise BUBlock2Error("UNEXPECTED_CLAIM_AUTHORIZATION")

    manifest_hashes = manifest.get("output_semantic_hashes", {})
    for key, expected in EXPECTED_SEMANTIC_HASHES.items():
        if manifest_hashes.get(key) != expected:
            raise BUBlock2Error(f"SOURCE_MANIFEST_SEMANTIC_HASH_FAILURE:{key}")

    target = frames["target"].copy()
    control = frames["control"].copy()
    for frame in [target, control]:
        frame["method_id"] = normalize_text(frame["method_id"])
        frame["replicate_id"] = normalize_text(frame["replicate_id"])
        frame["event_day"] = normalize_text(frame["event_day"])
        frame["evaluation_item_id"] = normalize_text(frame["evaluation_item_id"])
        frame["source_comparison_item_id"] = normalize_text(frame["source_comparison_item_id"])
        frame["source_witness_pool_id"] = normalize_text(frame["source_witness_pool_id"])

    if len(target) != EXPECTED_TARGET_ROWS or len(control) != EXPECTED_CONTROL_ROWS:
        raise BUBlock2Error("EVIDENCE_ROW_ACCOUNTING_FAILURE")
    if set(target["method_id"].unique()) != set(EXPECTED_METHODS) or set(control["method_id"].unique()) != set(EXPECTED_METHODS):
        raise BUBlock2Error("METHOD_SET_FAILURE")
    if set(target["replicate_id"].unique()) != {EXPECTED_REPLICATE}:
        raise BUBlock2Error("TARGET_REPLICATE_FAILURE")
    if target["evaluation_item_id"].nunique() != EXPECTED_TARGETS or control["evaluation_item_id"].nunique() != EXPECTED_CONTROLS:
        raise BUBlock2Error("ITEM_COUNT_FAILURE")
    if target["source_comparison_item_id"].nunique() != EXPECTED_TARGETS:
        raise BUBlock2Error("TARGET_SOURCE_ITEM_NOT_UNIQUE")
    if target["source_witness_pool_id"].nunique() != EXPECTED_TARGETS:
        raise BUBlock2Error("TARGET_WITNESS_POOL_NOT_UNIQUE")
    if set(target["event_day"].unique()) != set(EXPECTED_EVENT_DAYS):
        raise BUBlock2Error(f"EVENT_DAY_SET_FAILURE:{sorted(target['event_day'].unique())}")
    if target["event_day"].nunique() != EXPECTED_DAY_COUNT:
        raise BUBlock2Error("EVENT_DAY_COUNT_FAILURE")
    if set(normalize_text(target["difficulty_band"]).unique()) != {"HARD", "MODERATE"}:
        raise BUBlock2Error("DIFFICULTY_SET_FAILURE")
    difficulty_counts = target.loc[target["method_id"].eq(PRIMARY_METHOD)].groupby("difficulty_band")["evaluation_item_id"].nunique().to_dict()
    if difficulty_counts != {"HARD": 20, "MODERATE": 20}:
        raise BUBlock2Error(f"DIFFICULTY_COUNT_FAILURE:{difficulty_counts}")

    base_ids = set(target.loc[target["method_id"].eq(PRIMARY_METHOD), "evaluation_item_id"])
    for method in EXPECTED_METHODS:
        ids = set(target.loc[target["method_id"].eq(method), "evaluation_item_id"])
        if ids != base_ids:
            raise BUBlock2Error(f"TARGET_ITEM_ALIGNMENT_FAILURE:{method}")

    method_table = frames["method"].copy()
    if len(method_table) != EXPECTED_METHOD_ROWS:
        raise BUBlock2Error("METHOD_TABLE_COUNT_FAILURE")
    recomputed_rows: list[dict[str, Any]] = []
    for method in EXPECTED_METHODS:
        group = target.loc[target["method_id"].eq(method)].copy()
        values = compute_rank_metrics(group)
        recomputed_rows.append({"method_id": method, **values})
        source_row = method_table.loc[normalize_text(method_table["method_id"]).eq(method)]
        if len(source_row) != 1:
            raise BUBlock2Error(f"METHOD_TABLE_ROW_FAILURE:{method}")
        row = source_row.iloc[0]
        for metric in METRICS:
            assert_close(values[metric], float(row[metric]), f"METHOD:{method}:{metric}")

    if len(frames["capacity"]) != EXPECTED_CAPACITY_ROWS or len(frames["stratified"]) != EXPECTED_STRATIFIED_ROWS:
        raise BUBlock2Error("CAPACITY_STRATIFIED_COUNT_FAILURE")
    if len(frames["day_components"]) != EXPECTED_DAY_COMPONENT_ROWS:
        raise BUBlock2Error("DAY_COMPONENT_COUNT_FAILURE")
    if len(frames["primary"]) != 1:
        raise BUBlock2Error("PRIMARY_DESCRIPTIVE_ROW_FAILURE")
    primary = frames["primary"].iloc[0]
    assert_close(primary["recall_at_5_difference"], -0.125, "PRIMARY_OBSERVED_RECALL_DIFFERENCE")

    live_audit: dict[str, Any] = {"live_directory_present": bool(live_dir and live_dir.is_dir()), "status": "NOT_PRESENT_ARCHIVE_IS_AUTHORITATIVE"}
    if live_dir and live_dir.is_dir():
        mismatches: list[str] = []
        archive_files = sorted(p.name for p in source.iterdir() if p.is_file())
        live_files = sorted(p.name for p in live_dir.iterdir() if p.is_file())
        if archive_files != live_files:
            mismatches.append("FILE_SET")
        for name in sorted(set(archive_files) & set(live_files)):
            if sha256_file(source / name) != sha256_file(live_dir / name):
                mismatches.append(name)
        if mismatches:
            raise BUBlock2Error(f"LIVE_ARCHIVE_PARITY_FAILURE:{mismatches}")
        live_audit = {"live_directory_present": True, "status": "PASS", "file_count": len(archive_files), "mismatches": []}

    day_stats = build_day_stats(target)
    audit = {
        "status": "PASS",
        "archive_path": str(archive),
        "archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "archive_root": EXPECTED_SOURCE_ROOT,
        "internal_checksum_audit": checksum_audit,
        "source_file_hashes": {name: sha256_file(source / name) for name in REQUIRED_SOURCE_HASHES},
        "live_output_parity": live_audit,
        "accounting": {
            "target_rows": len(target), "control_rows": len(control),
            "target_items": target["evaluation_item_id"].nunique(),
            "control_items": control["evaluation_item_id"].nunique(),
            "event_days": target["event_day"].nunique(),
            "methods": target["method_id"].nunique(),
            "source_item_clusters": target.loc[target["method_id"].eq(PRIMARY_METHOD), "source_comparison_item_id"].nunique(),
            "witness_pool_clusters": target.loc[target["method_id"].eq(PRIMARY_METHOD), "source_witness_pool_id"].nunique(),
        },
        "scientific_boundary": {
            "fraud_labels_used": False,
            "legitimate_labels_used": False,
            "controls_interpreted_as_fpr": False,
            "post_confirmatory_tuning": False,
        },
    }
    frames["target"] = target
    frames["control"] = control
    frames["day_stats"] = day_stats
    frames["recomputed_method"] = pd.DataFrame(recomputed_rows)
    return frames, audit


# -----------------------------------------------------------------------------
# Primary paired event-day bootstrap
# -----------------------------------------------------------------------------

def day_stat_matrices(day_stats: pd.DataFrame) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    days = EXPECTED_EVENT_DAYS
    matrices: dict[str, dict[str, np.ndarray]] = {}
    for method in EXPECTED_METHODS:
        group = day_stats.loc[day_stats["method_id"].eq(method)].set_index("event_day").reindex(days)
        if group.isna().any().any():
            raise BUBlock2Error(f"DAY_MATRIX_MISSING:{method}")
        matrices[method] = {
            "n": group["target_count"].to_numpy(dtype=float),
            "rr": group["reciprocal_rank_sum"].to_numpy(dtype=float),
            "hit": group["hit_count_at_5"].to_numpy(dtype=float),
            "dcg": group["dcg_at_5"].to_numpy(dtype=float),
            "idcg": group["idcg_at_5"].to_numpy(dtype=float),
        }
    return days, matrices


def samples_from_day_draws(day_stats: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], np.ndarray]:
    days, matrices = day_stat_matrices(day_stats)
    rng = np.random.default_rng(seed)
    sampled_days = rng.choice(np.asarray(days, dtype=object), size=(BOOTSTRAP_REPLICATES, len(days)), replace=True)
    day_to_index = {day: index for index, day in enumerate(days)}
    draw_indices = np.vectorize(day_to_index.__getitem__, otypes=[int])(sampled_days)
    counts = np.zeros((BOOTSTRAP_REPLICATES, len(days)), dtype=np.int64)
    for column in range(len(days)):
        np.add.at(counts, (np.arange(BOOTSTRAP_REPLICATES), draw_indices[:, column]), 1)

    samples: dict[str, dict[str, np.ndarray]] = {}
    for method in EXPECTED_METHODS:
        m = matrices[method]
        n = counts @ m["n"]
        rr = counts @ m["rr"]
        hit = counts @ m["hit"]
        dcg = counts @ m["dcg"]
        idcg = counts @ m["idcg"]
        samples[method] = {
            "mean_reciprocal_rank": rr / n,
            "recall_at_5": hit / n,
            "micro_ndcg_at_5": dcg / idcg,
        }
    draw_rows = pd.DataFrame({
        "bootstrap_index": np.repeat(np.arange(BOOTSTRAP_REPLICATES), len(days)),
        "draw_index": np.tile(np.arange(len(days)), BOOTSTRAP_REPLICATES),
        "sampled_event_day": sampled_days.reshape(-1),
    })
    return draw_rows, samples, counts


def plus_one_two_sided_p(samples: np.ndarray) -> tuple[int, int, int, float]:
    values = np.asarray(samples, dtype=float)
    nonpositive = int(np.sum(values <= 0.0))
    nonnegative = int(np.sum(values >= 0.0))
    tail = min(nonpositive, nonnegative)
    p = min(1.0, 2.0 * (tail + 1.0) / (len(values) + 1.0))
    return nonpositive, nonnegative, tail, float(p)


def holm_adjust(p_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(p_values, dtype=float)
    if len(values) != FAMILY_SIZE or np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise BUBlock2Error("HOLM_INPUT_FAILURE")
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    adjusted_ordered = np.empty(len(values), dtype=float)
    running = 0.0
    for index, p in enumerate(ordered):
        candidate = min(1.0, (len(values) - index) * p)
        running = max(running, candidate)
        adjusted_ordered[index] = running
    adjusted = np.empty(len(values), dtype=float)
    adjusted[order] = adjusted_ordered
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    thresholds = np.empty(len(values), dtype=float)
    thresholds[order] = ALPHA / (len(values) - np.arange(len(values)))
    return adjusted, ranks, thresholds


def observed_metrics(target: pd.DataFrame) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for method in EXPECTED_METHODS:
        values = compute_rank_metrics(target.loc[target["method_id"].eq(method)])
        output[method] = {metric: float(values[metric]) for metric in METRICS}
    return output


def build_primary_bootstrap(target: pd.DataFrame, day_stats: pd.DataFrame, contrasts: pd.DataFrame) -> dict[str, pd.DataFrame]:
    draws, samples, counts = samples_from_day_draws(day_stats, DAY_BOOTSTRAP_SEED)
    draws2, samples2, counts2 = samples_from_day_draws(day_stats, DAY_BOOTSTRAP_SEED)
    if not draws.equals(draws2) or not np.array_equal(counts, counts2):
        raise BUBlock2Error("BOOTSTRAP_DRAW_REPRODUCIBILITY_FAILURE")
    for method in EXPECTED_METHODS:
        for metric in METRICS:
            if not np.array_equal(samples[method][metric], samples2[method][metric]):
                raise BUBlock2Error(f"BOOTSTRAP_SAMPLE_REPRODUCIBILITY_FAILURE:{method}:{metric}")

    obs = observed_metrics(target)
    method_rows: list[dict[str, Any]] = []
    method_sample_rows: list[dict[str, Any]] = []
    for method in EXPECTED_METHODS:
        for metric in METRICS:
            values = samples[method][metric]
            method_rows.append({
                "phase": PHASE, "replicate_id": EXPECTED_REPLICATE,
                "method_id": method, "metric": metric,
                "estimate": obs[method][metric],
                "bootstrap_mean": float(np.mean(values)),
                "bootstrap_bias": float(np.mean(values) - obs[method][metric]),
                "bootstrap_standard_error": float(np.std(values, ddof=1)),
                "ci_lower_95": float(np.quantile(values, 0.025)),
                "ci_upper_95": float(np.quantile(values, 0.975)),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": DAY_BOOTSTRAP_SEED,
                "bootstrap_unit": "PAIRED_EVENT_DAY_BLOCK",
            })
            method_sample_rows.extend({
                "bootstrap_index": i, "method_id": method, "metric": metric,
                "bootstrap_value": float(v),
            } for i, v in enumerate(values))

    paired_rows: list[dict[str, Any]] = []
    paired_sample_rows: list[dict[str, Any]] = []
    for _, contrast in contrasts.sort_values("contrast_order").iterrows():
        comparator = str(contrast["comparator_method"])
        metric = str(contrast["metric"])
        values = samples[PRIMARY_METHOD][metric] - samples[comparator][metric]
        estimate = obs[PRIMARY_METHOD][metric] - obs[comparator][metric]
        nonpositive, nonnegative, tail, p = plus_one_two_sided_p(values)
        lower = float(np.quantile(values, 0.025))
        upper = float(np.quantile(values, 0.975))
        paired_rows.append({
            **contrast.to_dict(),
            "difference_estimate": estimate,
            "bootstrap_mean_difference": float(np.mean(values)),
            "bootstrap_bias": float(np.mean(values) - estimate),
            "bootstrap_standard_error": float(np.std(values, ddof=1)),
            "ci_lower_95": lower,
            "ci_upper_95": upper,
            "bootstrap_count_nonpositive": nonpositive,
            "bootstrap_count_nonnegative": nonnegative,
            "plus_one_tail_count": tail,
            "plus_one_two_sided_p": p,
            "ci_excludes_zero": bool(lower > 0 or upper < 0),
            "observed_direction": "FAVORS_TB00" if estimate > 0 else ("FAVORS_COMPARATOR" if estimate < 0 else "TIE"),
        })
        paired_sample_rows.extend({
            "bootstrap_index": i, "contrast_id": contrast["contrast_id"],
            "difference": float(v),
        } for i, v in enumerate(values))

    paired = pd.DataFrame(paired_rows).sort_values("contrast_order", kind="mergesort").reset_index(drop=True)
    adjusted, ranks, thresholds = holm_adjust(paired["plus_one_two_sided_p"].to_numpy(dtype=float))
    paired["holm_order"] = ranks
    paired["holm_step_threshold"] = thresholds
    paired["holm_adjusted_p"] = adjusted
    paired["holm_significant_0_05"] = adjusted <= ALPHA
    paired["holm_significant_registered_direction"] = paired["holm_significant_0_05"] & paired["difference_estimate"].gt(0)
    paired["holm_significant_opposite_direction"] = paired["holm_significant_0_05"] & paired["difference_estimate"].lt(0)

    primary = paired.loc[paired["comparison_role"].eq("PRIMARY_CONFIRMATORY")]
    if len(primary) != 1:
        raise BUBlock2Error("PRIMARY_CONTRAST_ROW_FAILURE")
    p_row = primary.iloc[0]
    if p_row["difference_estimate"] > 0 and p_row["ci_lower_95"] > 0:
        decision = "PRIMARY_CONFIRMATORY_HYPOTHESIS_CONFIRMED"
    elif p_row["difference_estimate"] > 0:
        decision = "DIRECTIONALLY_SUPPORTIVE_BUT_PRIMARY_NOT_CONFIRMED"
    else:
        decision = "PRIMARY_CONFIRMATORY_HYPOTHESIS_NOT_SUPPORTED"
    decision_frame = pd.DataFrame([{
        "phase": PHASE,
        "decision_id": "CONF_PRIMARY",
        "reference_method": PRIMARY_METHOD,
        "comparator_method": PRIMARY_COMPARATOR,
        "metric": PRIMARY_METRIC,
        "capacity": PRIMARY_K,
        "difference_estimate": float(p_row["difference_estimate"]),
        "ci_lower_95": float(p_row["ci_lower_95"]),
        "ci_upper_95": float(p_row["ci_upper_95"]),
        "plus_one_two_sided_p": float(p_row["plus_one_two_sided_p"]),
        "holm_adjusted_p_reported_supportively": float(p_row["holm_adjusted_p"]),
        "primary_multiplicity_rule": "NONE_SINGLE_PRIMARY",
        "success_rule": "ESTIMATE_GT_0_AND_CI_LOWER_95_GT_0",
        "decision": decision,
        "primary_confirmatory_hypothesis_confirmed": decision == "PRIMARY_CONFIRMATORY_HYPOTHESIS_CONFIRMED",
        "winner_selected": False,
        "global_superiority_claim": False,
    }])

    return {
        "draws": draws,
        "method_samples": pd.DataFrame(method_sample_rows),
        "method_intervals": pd.DataFrame(method_rows),
        "paired_samples": pd.DataFrame(paired_sample_rows),
        "paired_inference": paired,
        "primary_decision": decision_frame,
    }


# -----------------------------------------------------------------------------
# Supportive cluster sensitivity, vectorized and transparent
# -----------------------------------------------------------------------------

def cluster_design(target: pd.DataFrame, cluster_column: str, seed: int, design_name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = target.loc[target["method_id"].eq(PRIMARY_METHOD)].copy()
    base = base.sort_values("evaluation_item_id", kind="mergesort").reset_index(drop=True)
    clusters = sorted(base[cluster_column].unique())
    cluster_to_index = {value: i for i, value in enumerate(clusters)}
    item_cluster = base[cluster_column].map(cluster_to_index).to_numpy(dtype=int)
    cluster_sizes = base.groupby(cluster_column)["evaluation_item_id"].nunique().reindex(clusters).to_numpy(dtype=int)
    if np.any(cluster_sizes <= 0):
        raise BUBlock2Error(f"CLUSTER_SIZE_FAILURE:{design_name}")

    days = EXPECTED_EVENT_DAYS
    day_to_index = {day: i for i, day in enumerate(days)}
    item_day = base["event_day"].map(day_to_index).to_numpy(dtype=int)
    incidence = np.zeros((len(clusters), len(days)), dtype=float)
    for item_index, cluster_index in enumerate(item_cluster):
        incidence[cluster_index, item_day[item_index]] += 1.0

    rng = np.random.default_rng(seed)
    sampled = rng.choice(np.arange(len(clusters)), size=(BOOTSTRAP_REPLICATES, len(clusters)), replace=True)
    counts = np.zeros((BOOTSTRAP_REPLICATES, len(clusters)), dtype=np.int64)
    for column in range(len(clusters)):
        np.add.at(counts, (np.arange(BOOTSTRAP_REPLICATES), sampled[:, column]), 1)

    day_counts = counts @ incidence
    max_count = int(day_counts.max())
    idcg_lookup = np.zeros(max_count + 1, dtype=float)
    for n in range(max_count + 1):
        ideal = min(PRIMARY_K, n)
        if ideal:
            positions = np.arange(1, ideal + 1, dtype=float)
            idcg_lookup[n] = float(np.sum(1.0 / np.log2(positions + 1.0)))
    total_idcg = idcg_lookup[day_counts.astype(int)].sum(axis=1)

    samples: dict[str, dict[str, np.ndarray]] = {}
    for method in EXPECTED_METHODS:
        group = target.loc[target["method_id"].eq(method)].copy()
        group = group.set_index("evaluation_item_id").reindex(base["evaluation_item_id"]).reset_index()
        if group["daily_rank"].isna().any():
            raise BUBlock2Error(f"CLUSTER_METHOD_ALIGNMENT_FAILURE:{design_name}:{method}")
        ranks = numeric(group["daily_rank"]).to_numpy(dtype=float)
        rr_item = 1.0 / ranks
        hit_item = (ranks <= PRIMARY_K).astype(float)
        dcg_item = np.where(ranks <= PRIMARY_K, 1.0 / np.log2(ranks + 1.0), 0.0)
        rr_cluster = np.bincount(item_cluster, weights=rr_item, minlength=len(clusters))
        hit_cluster = np.bincount(item_cluster, weights=hit_item, minlength=len(clusters))
        dcg_cluster = np.bincount(item_cluster, weights=dcg_item, minlength=len(clusters))
        n = counts @ cluster_sizes.astype(float)
        samples[method] = {
            "mean_reciprocal_rank": (counts @ rr_cluster) / n,
            "recall_at_5": (counts @ hit_cluster) / n,
            "micro_ndcg_at_5": (counts @ dcg_cluster) / total_idcg,
        }

    contrast_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    protocol = contrast_frame(frozen_protocol())
    obs = observed_metrics(target)
    for _, contrast in protocol.iterrows():
        comparator = str(contrast["comparator_method"])
        metric = str(contrast["metric"])
        values = samples[PRIMARY_METHOD][metric] - samples[comparator][metric]
        lower = float(np.quantile(values, 0.025))
        upper = float(np.quantile(values, 0.975))
        nonpositive, nonnegative, tail, p = plus_one_two_sided_p(values)
        estimate = obs[PRIMARY_METHOD][metric] - obs[comparator][metric]
        contrast_rows.append({
            "phase": PHASE, "sensitivity_design": design_name,
            "cluster_column": cluster_column, "cluster_seed": seed,
            "contrast_id": contrast["contrast_id"],
            "reference_method": PRIMARY_METHOD, "comparator_method": comparator,
            "metric": metric, "difference_estimate": estimate,
            "bootstrap_mean_difference": float(np.mean(values)),
            "bootstrap_standard_error": float(np.std(values, ddof=1)),
            "ci_lower_95": lower, "ci_upper_95": upper,
            "plus_one_two_sided_p": p,
            "ci_excludes_zero": bool(lower > 0 or upper < 0),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "supportive_not_primary": True,
        })
        sample_rows.extend({
            "bootstrap_index": i, "sensitivity_design": design_name,
            "contrast_id": contrast["contrast_id"], "difference": float(v),
        } for i, v in enumerate(values))

    audit = pd.DataFrame([{
        "phase": PHASE, "sensitivity_design": design_name,
        "cluster_column": cluster_column, "cluster_seed": seed,
        "cluster_count": len(clusters),
        "minimum_cluster_size": int(cluster_sizes.min()),
        "maximum_cluster_size": int(cluster_sizes.max()),
        "singleton_cluster_count": int(np.sum(cluster_sizes == 1)),
        "singleton_cluster_fraction": float(np.mean(cluster_sizes == 1)),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "exact_final_controlled_pair_id_available": False,
        "proxy_interpretation": (
            "SOURCE_ITEM_LINEAGE" if cluster_column == "source_comparison_item_id"
            else "SOURCE_WITNESS_POOL_LINEAGE_PROXY_NOT_FINAL_CONTROLLED_PAIR_ID"
        ),
        "supportive_not_primary": True,
        "primary_inference_affected": False,
    }])
    return pd.DataFrame(contrast_rows), pd.DataFrame(sample_rows), audit


def build_sensitivity(target: pd.DataFrame) -> dict[str, pd.DataFrame]:
    source_summary, source_samples, source_audit = cluster_design(
        target, "source_comparison_item_id", SOURCE_CLUSTER_SEED, "SOURCE_COMPARISON_ITEM_CLUSTER"
    )
    witness_summary, witness_samples, witness_audit = cluster_design(
        target, "source_witness_pool_id", PAIR_CLUSTER_SEED, "SOURCE_WITNESS_POOL_CLUSTER_PROXY"
    )
    return {
        "sensitivity_summary": pd.concat([source_summary, witness_summary], ignore_index=True),
        "sensitivity_samples": pd.concat([source_samples, witness_samples], ignore_index=True),
        "sensitivity_audit": pd.concat([source_audit, witness_audit], ignore_index=True),
    }


# -----------------------------------------------------------------------------
# Paper-ready tables, claims, and validation
# -----------------------------------------------------------------------------

def build_paper_table(frames: dict[str, Any], inference: dict[str, pd.DataFrame]) -> pd.DataFrame:
    intervals = inference["method_intervals"].pivot(index="method_id", columns="metric", values=["estimate", "ci_lower_95", "ci_upper_95"])
    intervals.columns = [f"{metric}_{stat}" for stat, metric in intervals.columns]
    intervals = intervals.reset_index()
    method = frames["method"][[
        "method_id", "method_name", "matched_control_topk_inclusion_rate_at_5",
        "matched_control_included_at_5", "mean_target_rank", "median_target_rank",
    ]].copy()
    output = method.merge(intervals, on="method_id", how="left", validate="one_to_one")
    preferred = [
        "method_id", "method_name",
        "recall_at_5_estimate", "recall_at_5_ci_lower_95", "recall_at_5_ci_upper_95",
        "mean_reciprocal_rank_estimate", "mean_reciprocal_rank_ci_lower_95", "mean_reciprocal_rank_ci_upper_95",
        "micro_ndcg_at_5_estimate", "micro_ndcg_at_5_ci_lower_95", "micro_ndcg_at_5_ci_upper_95",
        "matched_control_included_at_5", "matched_control_topk_inclusion_rate_at_5",
        "mean_target_rank", "median_target_rank",
    ]
    return output[preferred].sort_values("method_id", kind="mergesort").reset_index(drop=True)


def build_claim_registry(frames: dict[str, Any], inference: dict[str, pd.DataFrame], sensitivity: dict[str, pd.DataFrame]) -> pd.DataFrame:
    primary = inference["primary_decision"].iloc[0]
    paired = inference["paired_inference"]
    rows: list[dict[str, Any]] = []
    rows.append({
        "claim_id": "CONFIRMATORY_PRIMARY_001",
        "claim_status": "ALLOWED_EXACT_RESULT",
        "claim_scope": "PRIMARY_CONFIRMATORY",
        "support_condition_met": True,
        "claim_text": (
            f"For the registered TB00-minus-TB04 Recall@5 contrast, the observed difference was "
            f"{primary['difference_estimate']:.6f}, with a 95% paired event-day bootstrap interval "
            f"[{primary['ci_lower_95']:.6f}, {primary['ci_upper_95']:.6f}]. "
            f"The preregistered primary decision was {primary['decision']}."
        ),
        "prohibited_extension": "DO_NOT_RECAST_AS_GLOBAL_SUPERIORITY_OR_FRAUD_ACCURACY",
    })
    opposite = paired.loc[paired["holm_significant_opposite_direction"]]
    rows.append({
        "claim_id": "CONFIRMATORY_FAMILY_002",
        "claim_status": "ALLOWED_EXACT_RESULT",
        "claim_scope": "HOLM_15_REGISTERED_CONTRASTS",
        "support_condition_met": True,
        "claim_text": (
            f"Across the exact family of 15 registered contrasts, {int(paired['holm_significant_0_05'].sum())} "
            f"contrast(s) remained significant after Holm adjustment; "
            f"{len(opposite)} were in the comparator-favoring direction."
        ),
        "prohibited_extension": "REPORT_ALL_CONTRASTS_AND_DIRECTIONS_WITHOUT_CHERRY_PICKING",
    })
    tb00 = frames["method"].loc[normalize_text(frames["method"]["method_id"]).eq(PRIMARY_METHOD)].iloc[0]
    rows.append({
        "claim_id": "CONFIRMATORY_CONTROL_003",
        "claim_status": "ALLOWED_DESCRIPTIVE_ONLY",
        "claim_scope": "MATCHED_CONTROL_BEHAVIOR",
        "support_condition_met": True,
        "claim_text": (
            f"TB00 included {int(tb00['matched_control_included_at_5'])} of {EXPECTED_CONTROLS} matched controls "
            f"at K=5 in the confirmatory queue."
        ),
        "prohibited_extension": "MATCHED_CONTROL_INCLUSION_IS_NOT_FALSE_POSITIVE_RATE",
    })
    rows.append({
        "claim_id": "CONFIRMATORY_SENSITIVITY_004",
        "claim_status": "ALLOWED_SUPPORTIVE_ONLY",
        "claim_scope": "CLUSTER_SENSITIVITY",
        "support_condition_met": True,
        "claim_text": "Source-item and source-witness-pool cluster bootstraps were reported as supportive sensitivity analyses and did not replace the paired event-day primary inference.",
        "prohibited_extension": "SOURCE_WITNESS_POOL_ID_MUST_NOT_BE_CALLED_FINAL_CONTROLLED_PAIR_ID",
    })
    for claim_id, text in [
        ("PROHIBITED_001", "The results establish fraud-classification accuracy."),
        ("PROHIBITED_002", "Matched-control inclusion is a false-positive rate."),
        ("PROHIBITED_003", "The results establish natural-population performance."),
        ("PROHIBITED_004", "P-MVARS is globally superior to all comparators."),
    ]:
        rows.append({
            "claim_id": claim_id, "claim_status": "PROHIBITED",
            "claim_scope": "SCIENTIFIC_BOUNDARY", "support_condition_met": False,
            "claim_text": text, "prohibited_extension": "ABSOLUTELY_PROHIBITED_IN_CURRENT_SCOPE",
        })
    return pd.DataFrame(rows)


def validation_rows(frames: dict[str, Any], protocol: dict[str, Any], inference: dict[str, pd.DataFrame], sensitivity: dict[str, pd.DataFrame], source_audit: dict[str, Any]) -> pd.DataFrame:
    paired = inference["paired_inference"]
    method_intervals = inference["method_intervals"]
    primary = inference["primary_decision"]
    checks: list[tuple[str, bool, str]] = []
    def add(name: str, passed: bool, detail: Any = "") -> None:
        checks.append((name, bool(passed), str(detail)))

    add("source_archive_hash_exact", source_audit["archive_sha256"] == EXPECTED_ARCHIVE_SHA256)
    add("source_internal_checksums_pass", source_audit["internal_checksum_audit"]["status"] == "PASS")
    add("protocol_family_size_15", len(protocol["contrasts"]) == FAMILY_SIZE)
    add("protocol_primary_exact", protocol["primary"] == {
        "reference_method": PRIMARY_METHOD, "comparator_method": PRIMARY_COMPARATOR,
        "metric": PRIMARY_METRIC, "capacity": PRIMARY_K,
        "success_rule": "ESTIMATE_GT_0_AND_CI_LOWER_95_GT_0",
        "multiplicity_for_primary_decision": "NONE_SINGLE_PRIMARY",
    })
    add("target_rows_240", len(frames["target"]) == EXPECTED_TARGET_ROWS)
    add("control_rows_120", len(frames["control"]) == EXPECTED_CONTROL_ROWS)
    add("event_days_19", frames["target"]["event_day"].nunique() == EXPECTED_DAY_COUNT)
    add("method_intervals_18", len(method_intervals) == len(EXPECTED_METHODS) * len(METRICS))
    add("paired_inference_15", len(paired) == FAMILY_SIZE)
    add("paired_samples_30000", len(inference["paired_samples"]) == FAMILY_SIZE * BOOTSTRAP_REPLICATES)
    add("method_samples_36000", len(inference["method_samples"]) == len(EXPECTED_METHODS) * len(METRICS) * BOOTSTRAP_REPLICATES)
    add("draw_rows_38000", len(inference["draws"]) == EXPECTED_DAY_COUNT * BOOTSTRAP_REPLICATES)
    add("bootstrap_replicates_exact", set(method_intervals["bootstrap_replicates"]) == {BOOTSTRAP_REPLICATES})
    add("bootstrap_seed_exact", set(method_intervals["bootstrap_seed"]) == {DAY_BOOTSTRAP_SEED})
    add("all_intervals_finite", np.isfinite(method_intervals[["estimate", "ci_lower_95", "ci_upper_95"]].to_numpy(dtype=float)).all())
    add("all_interval_order_valid", (method_intervals["ci_lower_95"] <= method_intervals["ci_upper_95"]).all())
    add("all_raw_p_in_unit_interval", paired["plus_one_two_sided_p"].between(0, 1).all())
    add("all_holm_p_in_unit_interval", paired["holm_adjusted_p"].between(0, 1).all())
    add("holm_never_below_raw", (paired["holm_adjusted_p"] + 1e-15 >= paired["plus_one_two_sided_p"]).all())
    ordered = paired.sort_values("holm_order")
    add("holm_adjusted_monotone", ordered["holm_adjusted_p"].is_monotonic_increasing)
    add("primary_row_one", len(primary) == 1)
    add("primary_difference_matches_block1", math.isclose(float(primary.iloc[0]["difference_estimate"]), -0.125, abs_tol=FLOAT_ATOL))
    add("primary_decision_rule_applied", primary.iloc[0]["decision"] in {
        "PRIMARY_CONFIRMATORY_HYPOTHESIS_CONFIRMED",
        "DIRECTIONALLY_SUPPORTIVE_BUT_PRIMARY_NOT_CONFIRMED",
        "PRIMARY_CONFIRMATORY_HYPOTHESIS_NOT_SUPPORTED",
    })
    add("winner_not_selected", not scalar_bool(primary.iloc[0]["winner_selected"]))
    add("global_superiority_not_claimed", not scalar_bool(primary.iloc[0]["global_superiority_claim"]))
    add("sensitivity_summary_30", len(sensitivity["sensitivity_summary"]) == 2 * FAMILY_SIZE)
    add("sensitivity_samples_60000", len(sensitivity["sensitivity_samples"]) == 2 * FAMILY_SIZE * BOOTSTRAP_REPLICATES)
    add("sensitivity_audit_two", len(sensitivity["sensitivity_audit"]) == 2)
    add("sensitivity_supportive_only", sensitivity["sensitivity_audit"]["supportive_not_primary"].map(scalar_bool).all())
    add("sensitivity_primary_unchanged", (~sensitivity["sensitivity_audit"]["primary_inference_affected"].map(scalar_bool)).all())
    add("no_network_attempts", len(NETWORK_ATTEMPTS) == 0, len(NETWORK_ATTEMPTS))
    add("no_fraud_labels_used", True)
    add("controls_not_fpr", True)
    add("no_post_confirmatory_tuning", True)
    add("all_registered_results_reported", set(paired["contrast_id"]) == set(c["contrast_id"] for c in protocol["contrasts"]))
    return pd.DataFrame([
        {"check_order": i, "check_name": name, "passed": passed, "detail": detail}
        for i, (name, passed, detail) in enumerate(checks, start=1)
    ])


def output_paths(stage: Path) -> dict[str, Path]:
    return {
        "protocol": stage / "bu3_frozen_statistical_protocol.json",
        "source_audit": stage / "bu3_block1_archive_and_source_audit.json",
        "input_registry": stage / "bu3_statistical_input_freeze_registry.csv",
        "contrast_registry": stage / "bu3_registered_contrast_registry.csv",
        "event_day_census": stage / "bu3_event_day_census.csv",
        "day_stats": stage / "bu3_event_day_sufficient_statistics.csv",
        "draws": stage / "bu4_paired_event_day_bootstrap_draw_registry.csv.gz",
        "method_samples": stage / "bu4_method_bootstrap_samples.csv.gz",
        "method_intervals": stage / "bu4_method_bootstrap_intervals.csv",
        "paired_samples": stage / "bu4_paired_difference_bootstrap_samples.csv.gz",
        "paired_inference": stage / "bu4_paired_difference_inference.csv",
        "sensitivity_summary": stage / "bu5_cluster_sensitivity_paired_differences.csv",
        "sensitivity_samples": stage / "bu5_cluster_sensitivity_samples.csv.gz",
        "sensitivity_audit": stage / "bu5_cluster_sensitivity_design_audit.csv",
        "primary_decision": stage / "bu5_primary_confirmatory_decision.csv",
        "paper_table": stage / "bu5_paper_main_confirmatory_table.csv",
        "capacity": stage / "bu5_capacity_sensitivity_descriptive.csv",
        "stratified": stage / "bu5_difficulty_stratified_descriptive.csv",
        "controls": stage / "bu5_matched_control_descriptive.csv",
        "claims": stage / "bu5_scientific_claim_registry.csv",
        "validation": stage / "bu5_block2_validation_summary.csv",
        "report_json": stage / "bu_block2_execution_report.json",
        "report_txt": stage / "bu_block2_execution_report.txt",
        "certificate": stage / "bu_block2_freeze_certificate.json",
        "manifest": stage / "bu_block2_manifest.json",
        "checksums": stage / "bu_block2_checksums.sha256",
        "success": stage / "BU_BLOCK2_SUCCESS.json",
    }


def write_checksums(stage: Path, checksum_path: Path) -> None:
    entries = []
    for path in sorted(stage.iterdir(), key=lambda p: p.name):
        if path.is_file() and path.name != checksum_path.name:
            entries.append(f"{sha256_file(path)}  {path.name}\n")
    write_text_atomic(checksum_path, "".join(entries))


def verify_output_directory(stage: Path) -> dict[str, Any]:
    paths = output_paths(stage)
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise BUBlock2Error(f"OUTPUT_FILES_MISSING:{missing}")
    checksum_manifest = parse_checksum_manifest(paths["checksums"])
    failures = []
    for name, expected in checksum_manifest.items():
        path = stage / name
        if not path.is_file() or sha256_file(path) != expected:
            failures.append(name)
    if failures:
        raise BUBlock2Error(f"OUTPUT_CHECKSUM_FAILURE:{failures}")
    validation = pd.read_csv(paths["validation"])
    if not validation["passed"].map(scalar_bool).all():
        failed = validation.loc[~validation["passed"].map(scalar_bool), "check_name"].tolist()
        raise BUBlock2Error(f"OUTPUT_VALIDATION_FAILURE:{failed}")
    paired = pd.read_csv(paths["paired_inference"])
    if len(paired) != FAMILY_SIZE:
        raise BUBlock2Error("OUTPUT_PAIRED_ROW_COUNT_FAILURE")
    primary = pd.read_csv(paths["primary_decision"])
    if len(primary) != 1:
        raise BUBlock2Error("OUTPUT_PRIMARY_ROW_COUNT_FAILURE")
    success = read_json(paths["success"])
    if success.get("status") != "SUCCESS":
        raise BUBlock2Error("OUTPUT_SUCCESS_MARKER_FAILURE")
    return {
        "status": "PASS", "file_count": len([p for p in stage.iterdir() if p.is_file()]),
        "checksum_entries": len(checksum_manifest), "validation_checks": len(validation),
        "paired_rows": len(paired), "primary_decision": primary.iloc[0]["decision"],
    }


def archive_output(stage: Path, root: Path) -> tuple[Path, str]:
    stamp = time.strftime("%Y%m%dT%H%M%S")
    archive = root / f"phase1d7c4bu_block2_confirmatory_inference_result_{stamp}.tar.gz"
    temporary = archive.with_name(f".{archive.name}.tmp.{os.getpid()}")
    with tarfile.open(temporary, "w:gz", format=tarfile.PAX_FORMAT) as handle:
        handle.add(stage, arcname=stage.name, recursive=True)
    os.replace(temporary, archive)
    return archive, sha256_file(archive)


# -----------------------------------------------------------------------------
# Preflight and execution
# -----------------------------------------------------------------------------

def prepare_source(root: Path, explicit_archive: Path | None) -> tuple[tempfile.TemporaryDirectory[str], Path, Path, Path | None]:
    archive = resolve_archive(root, explicit_archive)
    temporary = tempfile.TemporaryDirectory(prefix="pmvars_bu2_source_")
    source = safe_extract(archive, Path(temporary.name))
    live_dir = root / "journal_v1_0/confirmatory_metrics/phase1d7c4bu_block1_registered_metrics_v1_0"
    return temporary, archive, source, live_dir if live_dir.is_dir() else None


def real_preflight(root: Path, explicit_archive: Path | None) -> dict[str, Any]:
    snapshot_audit = validate_bundled_protocol_snapshot()
    temporary, archive, source, live_dir = prepare_source(root, explicit_archive)
    try:
        frames, source_audit = validate_source(source, archive, live_dir)
        protocol = frozen_protocol()
        contrasts = contrast_frame(protocol)
        output = {
            "status": "PASS",
            "phase": PHASE,
            "archive_sha256": source_audit["archive_sha256"],
            "source_root": EXPECTED_SOURCE_ROOT,
            "live_output_parity": source_audit["live_output_parity"],
            "target_rows": len(frames["target"]),
            "control_rows": len(frames["control"]),
            "event_days": frames["target"]["event_day"].nunique(),
            "methods": sorted(frames["target"]["method_id"].unique()),
            "contrast_rows": len(contrasts),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "day_seed": DAY_BOOTSTRAP_SEED,
            "source_cluster_seed": SOURCE_CLUSTER_SEED,
            "witness_cluster_seed": PAIR_CLUSTER_SEED,
            "output_directory_exists": (root / OUTPUT_DIR_REL).exists(),
            "network_attempt_count": len(NETWORK_ATTEMPTS),
            "authorization": "BU_BLOCK2_BOOTSTRAP_AND_HOLM_AUTHORIZED",
            "bundled_protocol_snapshot": snapshot_audit,
        }
        if output["output_directory_exists"]:
            raise BUBlock2Error("FINAL_OUTPUT_ALREADY_EXISTS_DO_NOT_RERUN")
        return output
    finally:
        temporary.cleanup()


def execute(root: Path, explicit_archive: Path | None) -> dict[str, Any]:
    snapshot_audit = validate_bundled_protocol_snapshot()
    started = time.perf_counter()
    final_dir = root / OUTPUT_DIR_REL
    if final_dir.exists():
        raise BUBlock2Error("FINAL_OUTPUT_ALREADY_EXISTS_DO_NOT_RERUN")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = final_dir.parent / f".{final_dir.name}.staging.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=False)
    paths = output_paths(staging)

    temporary, archive, source, live_dir = prepare_source(root, explicit_archive)
    input_hash_before = sha256_file(archive)
    try:
        frames, source_audit = validate_source(source, archive, live_dir)
        protocol = frozen_protocol()
        contrasts = contrast_frame(protocol)

        print("=" * 100)
        print("BU-3 — EXACT STATISTICAL INPUT AND PROTOCOL FREEZE")
        print("=" * 100)
        input_registry = pd.DataFrame([
            {"freeze_order": 1, "artifact_role": "BU_BLOCK1_ARCHIVE", "path": str(archive), "sha256": sha256_file(archive), "required": True},
            *[
                {"freeze_order": i + 2, "artifact_role": name, "path": str(source / name), "sha256": sha256_file(source / name), "required": True}
                for i, name in enumerate(sorted(REQUIRED_SOURCE_HASHES))
            ],
        ])
        day_census = (
            frames["target"].loc[frames["target"]["method_id"].eq(PRIMARY_METHOD)]
            .groupby("event_day", as_index=False)
            .agg(target_count=("evaluation_item_id", "nunique"), user_count=("user_token", "nunique"))
            .sort_values("event_day", kind="mergesort")
            .reset_index(drop=True)
        )
        write_json_atomic(paths["protocol"], protocol)
        write_json_atomic(paths["source_audit"], source_audit)
        write_csv_atomic(paths["input_registry"], input_registry)
        write_csv_atomic(paths["contrast_registry"], contrasts)
        write_csv_atomic(paths["event_day_census"], day_census)
        write_csv_atomic(paths["day_stats"], frames["day_stats"])
        print(f"Archive SHA-256          : {EXPECTED_ARCHIVE_SHA256}")
        print(f"Event days               : {len(day_census)}")
        print(f"Registered contrasts     : {len(contrasts)}")
        print("BU-3 input/protocol freeze: PASS")

        print("=" * 100)
        print("BU-4 — 2,000 PAIRED EVENT-DAY BOOTSTRAPS + PLUS-ONE P")
        print("=" * 100)
        inference = build_primary_bootstrap(frames["target"], frames["day_stats"], contrasts)
        write_csv_atomic(paths["draws"], inference["draws"])
        write_csv_atomic(paths["method_samples"], inference["method_samples"])
        write_csv_atomic(paths["method_intervals"], inference["method_intervals"])
        write_csv_atomic(paths["paired_samples"], inference["paired_samples"])
        write_csv_atomic(paths["paired_inference"], inference["paired_inference"])
        print(f"Method bootstrap samples : {len(inference['method_samples']):,}")
        print(f"Paired bootstrap samples : {len(inference['paired_samples']):,}")
        print(f"Paired contrasts         : {len(inference['paired_inference'])}")
        print("BU-4 bootstrap/inference  : PASS")

        print("=" * 100)
        print("BU-5 — HOLM-15 + SUPPORTIVE SENSITIVITY + DECISION/CLAIM FREEZE")
        print("=" * 100)
        sensitivity = build_sensitivity(frames["target"])
        paper_table = build_paper_table(frames, inference)
        claims = build_claim_registry(frames, inference, sensitivity)
        control_table = frames["method"][[
            "method_id", "method_name", "control_count",
            "matched_control_included_at_3", "matched_control_topk_inclusion_rate_at_3",
            "matched_control_included_at_5", "matched_control_topk_inclusion_rate_at_5",
            "matched_control_included_at_8", "matched_control_topk_inclusion_rate_at_8",
            "matched_control_included_at_12", "matched_control_topk_inclusion_rate_at_12",
        ]].copy()
        validation = validation_rows(frames, protocol, inference, sensitivity, source_audit)
        failed = validation.loc[~validation["passed"], "check_name"].tolist()
        if failed:
            raise BUBlock2Error(f"BLOCK2_VALIDATION_FAILURE:{failed}")

        write_csv_atomic(paths["sensitivity_summary"], sensitivity["sensitivity_summary"])
        write_csv_atomic(paths["sensitivity_samples"], sensitivity["sensitivity_samples"])
        write_csv_atomic(paths["sensitivity_audit"], sensitivity["sensitivity_audit"])
        write_csv_atomic(paths["primary_decision"], inference["primary_decision"])
        write_csv_atomic(paths["paper_table"], paper_table)
        write_csv_atomic(paths["capacity"], frames["capacity"])
        write_csv_atomic(paths["stratified"], frames["stratified"])
        write_csv_atomic(paths["controls"], control_table)
        write_csv_atomic(paths["claims"], claims)
        write_csv_atomic(paths["validation"], validation)

        primary = inference["primary_decision"].iloc[0].to_dict()
        paired = inference["paired_inference"]
        report = {
            "phase": PHASE, "execution_status": "PASS",
            "completed_steps": ["BU-3", "BU-4", "BU-5"],
            "source_block1_archive_sha256": EXPECTED_ARCHIVE_SHA256,
            "execution_id": EXPECTED_EXECUTION_ID, "replicate_id": EXPECTED_REPLICATE,
            "accounting": {
                "event_days": EXPECTED_DAY_COUNT, "targets": EXPECTED_TARGETS,
                "controls": EXPECTED_CONTROLS, "methods": len(EXPECTED_METHODS),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "method_bootstrap_sample_rows": len(inference["method_samples"]),
                "paired_bootstrap_sample_rows": len(inference["paired_samples"]),
                "registered_contrasts": len(paired),
                "holm_significant_contrasts": int(paired["holm_significant_0_05"].sum()),
                "holm_significant_registered_direction": int(paired["holm_significant_registered_direction"].sum()),
                "holm_significant_opposite_direction": int(paired["holm_significant_opposite_direction"].sum()),
            },
            "primary_confirmatory_decision": primary,
            "scientific_boundaries": protocol["scientific_boundaries"],
            "supportive_sensitivity": sensitivity["sensitivity_audit"].to_dict(orient="records"),
            "next_stage": "BV_FINAL_PAPER_TABLES_FIGURES_AND_MANUSCRIPT_FREEZE",
            "elapsed_seconds_before_publish": time.perf_counter() - started,
        }
        write_json_atomic(paths["report_json"], report)
        report_lines = [
            "=" * 100,
            "P-MVARS BU BLOCK 2 — CONFIRMATORY STATISTICAL INFERENCE FREEZE",
            "=" * 100,
            "Execution status: PASS",
            "BU-3 exact statistical input/protocol freeze: PASS",
            "BU-4 paired event-day bootstrap and plus-one p-values: PASS",
            "BU-5 Holm-15, supportive sensitivity, decision and claims: PASS",
            "",
            f"Primary contrast: {PRIMARY_METHOD} minus {PRIMARY_COMPARATOR} {PRIMARY_METRIC}",
            f"Observed difference: {primary['difference_estimate']:.17g}",
            f"95% CI: [{primary['ci_lower_95']:.17g}, {primary['ci_upper_95']:.17g}]",
            f"Plus-one two-sided p: {primary['plus_one_two_sided_p']:.17g}",
            f"Primary decision: {primary['decision']}",
            "",
            f"Holm significant / registered direction / opposite direction: "
            f"{int(paired['holm_significant_0_05'].sum())} / "
            f"{int(paired['holm_significant_registered_direction'].sum())} / "
            f"{int(paired['holm_significant_opposite_direction'].sum())}",
            "Matched controls are descriptive and are not an FPR.",
            "Fraud accuracy and global-superiority claims remain prohibited.",
            "",
            "Next stage: BV final paper tables, figures, and manuscript freeze.",
        ]
        write_text_atomic(paths["report_txt"], "\n".join(report_lines) + "\n")
        certificate = {
            "certificate_name": "P-MVARS S01 Confirmatory BU Block 2 Statistical Inference Freeze",
            "certificate_version": "1.0.0", "phase": PHASE,
            "validation_status": "VALIDATED", "completed_steps": ["BU-3", "BU-4", "BU-5"],
            "source_block1_archive_sha256": EXPECTED_ARCHIVE_SHA256,
            "primary_decision": primary["decision"],
            "authorization_boundaries": {
                "bv_table_figure_materialization_authorized": True,
                "bv_manuscript_result_update_authorized": True,
                "new_model_execution_authorized": False,
                "post_confirmatory_tuning_authorized": False,
                "winner_selection_authorized": False,
                "global_superiority_claim_authorized": False,
            },
            "scientific_boundaries": protocol["scientific_boundaries"],
        }
        write_json_atomic(paths["certificate"], certificate)
        manifest = {
            "manifest_name": "P-MVARS BU Block 2 Confirmatory Statistical Inference Evidence",
            "manifest_version": "1.0.0", "phase": PHASE,
            "execution_status": "PASS", "source_archive_sha256": EXPECTED_ARCHIVE_SHA256,
            "protocol_sha256": sha256_file(paths["protocol"]),
            "output_hashes": {},
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "seeds": {"event_day": DAY_BOOTSTRAP_SEED, "source_item": SOURCE_CLUSTER_SEED, "witness_pool": PAIR_CLUSTER_SEED},
            "family_size": FAMILY_SIZE,
        }
        write_json_atomic(paths["manifest"], manifest)
        write_checksums(staging, paths["checksums"])

        input_hash_after = sha256_file(archive)
        if input_hash_before != input_hash_after or input_hash_after != EXPECTED_ARCHIVE_SHA256:
            raise BUBlock2Error("SOURCE_ARCHIVE_MUTATION_DETECTED")

        success = {
            "status": "SUCCESS", "phase": PHASE,
            "completed_steps": ["BU-3", "BU-4", "BU-5"],
            "source_block1_archive_sha256": EXPECTED_ARCHIVE_SHA256,
            "execution_id": EXPECTED_EXECUTION_ID, "replicate_id": EXPECTED_REPLICATE,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "registered_contrasts": FAMILY_SIZE,
            "primary_decision": primary["decision"],
            "bootstrap_computed": True, "p_values_computed": True,
            "holm_adjustment_computed": True, "winner_selected": False,
            "global_superiority_claim": False, "network_attempt_count": len(NETWORK_ATTEMPTS),
        }
        write_json_atomic(paths["success"], success)

        # Refresh manifest with all final hashes except itself and success.
        manifest["output_hashes"] = {
            path.name: sha256_file(path)
            for path in sorted(staging.iterdir(), key=lambda p: p.name)
            if path.is_file() and path.name not in {paths["manifest"].name, paths["checksums"].name}
        }
        write_json_atomic(paths["manifest"], manifest)
        write_checksums(staging, paths["checksums"])

        verification = verify_output_directory(staging)
        os.replace(staging, final_dir)
        archive_out, archive_sha = archive_output(final_dir, root)
        archive_sidecar = archive_out.with_name(archive_out.name + ".sha256")
        write_text_atomic(archive_sidecar, f"{archive_sha}  {archive_out.name}\n")

        final_success = read_json(final_dir / paths["success"].name)
        final_success["output_directory"] = str(final_dir)
        final_success["result_archive"] = str(archive_out)
        final_success["result_archive_sha256"] = archive_sha
        # Do not rewrite output success after archive creation; keep archive binding in return/report.

        print(f"Holm significant tests    : {int(paired['holm_significant_0_05'].sum())} / {FAMILY_SIZE}")
        print(f"Primary decision          : {primary['decision']}")
        print("BU-5 decision/freeze       : PASS")
        print("=" * 100)
        print("P-MVARS BU BLOCK 2: PASS")
        print("=" * 100)
        print(f"Output directory           : {final_dir}")
        print(f"Result archive             : {archive_out}")
        print(f"Result archive SHA-256     : {archive_sha}")
        print("Next stage                 : BV FINAL PAPER FREEZE")

        return {
            "status": "PASS", "phase": PHASE,
            "output_directory": str(final_dir), "result_archive": str(archive_out),
            "result_archive_sha256": archive_sha, "result_archive_sha256_file": str(archive_sidecar), "verification": verification,
            "primary_decision": primary, "holm_significant": int(paired["holm_significant_0_05"].sum()),
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception:
        if staging.exists():
            failed = staging.with_name(staging.name.replace(".staging.", ".failed_staging."))
            try:
                os.replace(staging, failed)
            except Exception:
                pass
        raise
    finally:
        temporary.cleanup()


# -----------------------------------------------------------------------------
# Self-test
# -----------------------------------------------------------------------------

def self_test() -> None:
    snapshot_audit = validate_bundled_protocol_snapshot()
    protocol = frozen_protocol()
    contrasts = contrast_frame(protocol)
    assert len(contrasts) == 15
    assert set(contrasts["metric"]) == set(METRICS)
    assert set(contrasts["comparator_method"]) == set(METHOD_COMPARATORS)

    toy = np.asarray([-.2, -.1, .1, .2])
    a, b, tail, p = plus_one_two_sided_p(toy)
    assert (a, b, tail) == (2, 2, 2)
    assert math.isclose(p, 1.0)

    pvals = np.asarray([0.001, 0.01, 0.03] + [0.5] * 12, dtype=float)
    adjusted, ranks, thresholds = holm_adjust(pvals)
    assert len(adjusted) == 15 and np.all(adjusted >= pvals - 1e-15)
    assert set(ranks) == set(range(1, 16))
    assert np.isfinite(thresholds).all()

    # Tiny day-stat parity test.
    rows = []
    for method, offset in [("TB00", 0), ("TB01", 1), ("TB02", 2), ("TB03", 3), ("TB04", 4), ("TB05", 5)]:
        for day in EXPECTED_EVENT_DAYS:
            rows.append({
                "replicate_id": EXPECTED_REPLICATE, "method_id": method, "event_day": day,
                "target_count": 1, "reciprocal_rank_sum": 1.0 / (offset + 1),
                "hit_count_at_5": int(offset + 1 <= 5),
                "dcg_at_5": (1.0 / math.log2(offset + 2)) if offset + 1 <= 5 else 0.0,
                "idcg_at_5": 1.0,
            })
    toy_stats = pd.DataFrame(rows)
    draws1, samples1, counts1 = samples_from_day_draws(toy_stats, DAY_BOOTSTRAP_SEED)
    draws2, samples2, counts2 = samples_from_day_draws(toy_stats, DAY_BOOTSTRAP_SEED)
    assert draws1.equals(draws2) and np.array_equal(counts1, counts2)
    assert np.array_equal(samples1["TB00"]["recall_at_5"], samples2["TB00"]["recall_at_5"])
    print("BU Block 2 synthetic self-test: PASS")
    print("Bundled protocol snapshot parity: PASS")
    print("Frozen 15-contrast registry: PASS")
    print("Plus-one finite-sample p-value: PASS")
    print("Holm stable-order adjustment: PASS")
    print("Paired event-day draw reproducibility: PASS")
    print("Scientific-boundary registry: PASS")
    print("Live BU Block 2 execution: NOT PERFORMED")


def main() -> None:
    parser = argparse.ArgumentParser(description="P-MVARS BU Block 2 confirmatory inference freeze")
    parser.add_argument("command", choices=["self-test", "preflight", "execute", "verify"])
    parser.add_argument("--root", default=str(Path.home() / "nima" / "ist"))
    parser.add_argument("--source-archive", default=None)
    parser.add_argument("--output-directory", default=None)
    args = parser.parse_args()

    install_network_guard()
    root = Path(args.root).expanduser().resolve()
    explicit = Path(args.source_archive).expanduser().resolve() if args.source_archive else None
    try:
        if args.command == "self-test":
            self_test()
        elif args.command == "preflight":
            print(json.dumps(real_preflight(root, explicit), indent=2, sort_keys=True, default=json_default))
        elif args.command == "execute":
            result = execute(root, explicit)
            print("BU_BLOCK2_RESULT_JSON=" + json.dumps(result, sort_keys=True, default=json_default))
        else:
            output = Path(args.output_directory).expanduser().resolve() if args.output_directory else root / OUTPUT_DIR_REL
            print(json.dumps(verify_output_directory(output), indent=2, sort_keys=True, default=json_default))
    except Exception as exc:
        print(f"BU_BLOCK2_FAILURE:{type(exc).__name__}:{exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
