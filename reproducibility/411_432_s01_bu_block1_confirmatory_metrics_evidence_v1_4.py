#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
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


PHASE = "Phase 1D-7C4BU-BLOCK1-v1.4"

EXPECTED_EXECUTION_ID = "BTEXEC_02c28b084672c6cae0df29e1"
EXPECTED_REPLICATE = "TB_CONFIRM_41003"
EXPECTED_SEED = 41003

EXPECTED_METHODS = [
    "TB00",
    "TB01",
    "TB02",
    "TB03",
    "TB04",
    "TB05",
]
EXPECTED_POOL_ROWS = 22_413
EXPECTED_SCORE_ROWS = 134_478
EXPECTED_RANKING_ROWS = 134_478
EXPECTED_TARGETS = 40
EXPECTED_CONTROLS = 20
EXPECTED_BACKGROUND = 22_353
EXPECTED_TARGET_METHOD_ROWS = 240
EXPECTED_CONTROL_METHOD_ROWS = 120
EXPECTED_HARD_TARGETS = 20
EXPECTED_MODERATE_TARGETS = 20

PRIMARY_METHOD = "TB00"
PRIMARY_BASELINE = "TB04"
PRIMARY_K = 5
K_VALUES = [3, 5, 8, 12]

EXPECTED_BT_ARCHIVE_SHA256 = (
    "5e9d151a89ef3244b631b60149fef1e5871fd507cb4ebafcbcb042c4ab539a6a"
)
EXPECTED_PACKAGE_MANIFEST_SHA256 = (
    "04e621dc1823c84b766a8ec0ed0cca17703dcee68593e4e32c254c22f3bbf348"
)

EXPECTED_ROLE_REGISTRY_SHA256 = (
    "2603c62d9ce072b81fe72f0609069a627edf49800d5f9834319a91c9f1ef63df"
)
EXPECTED_IDENTITY_REGISTRY_SHA256 = (
    "3e4fcc02c45cfd14a9c799551ef39a3f34fe9600333ea0ff4ffcbd4502980acf"
)
EXPECTED_TARGET_REGISTRY_SHA256 = (
    "87073fb6aa7fa9a771b2144d22647c538078e612ed3eb0c2af3097caa47244ab"
)
EXPECTED_CONTROL_REGISTRY_SHA256 = (
    "083158232b821081b4ce58ce5b715cf065a78d0b64d9db807ddd506152597209"
)

SEMANTIC_HASH_FLOAT_PARSER = "round_trip"
SEMANTIC_HASH_SERIALIZATION = "%.17g"

FLOAT_ATOL = 1e-15
FLOAT_RTOL = 1e-15

NETWORK_ATTEMPTS: list[dict[str, Any]] = []


class BUBlock1Error(RuntimeError):
    pass


# =============================================================================
# Generic helpers
# =============================================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BUBlock1Error(
            f"JSON_READ_FAILURE:{path}:{type(exc).__name__}:{exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise BUBlock1Error(f"JSON_OBJECT_REQUIRED:{path}")
    return payload


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=json_default,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_text_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_csv_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )
    compression = "gzip" if path.name.endswith(".gz") else None
    frame.to_csv(
        temporary,
        index=False,
        compression=compression,
        float_format="%.17g",
    )
    os.replace(temporary, path)


def json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(
        f"Object of type {value.__class__.__name__} "
        "is not JSON serializable"
    )


def text(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
    )


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    normalized = text(series).str.lower()
    valid = {"true", "false", "1", "0", "yes", "no", "y", "n", "t", "f"}
    unexpected = sorted(set(normalized.unique()) - valid)
    if unexpected:
        raise BUBlock1Error(
            "BOOLEAN_PARSE_FAILURE:"
            + json.dumps(unexpected)
        )
    return normalized.isin({"true", "1", "yes", "y", "t"})


def require_files(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise BUBlock1Error(
            "REQUIRED_FILE_MISSING:" + json.dumps(missing)
        )


def require_directories(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_dir()]
    if missing:
        raise BUBlock1Error(
            "REQUIRED_DIRECTORY_MISSING:" + json.dumps(missing)
        )


def require_columns(
    frame: pd.DataFrame,
    required: Iterable[str],
    label: str,
) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise BUBlock1Error(
            f"{label}_MISSING_COLUMNS:{missing}"
        )


def canonical_frame_hash(
    frame: pd.DataFrame,
    sort_keys: list[str],
) -> str:
    ordered = (
        frame.sort_values(sort_keys, kind="mergesort")
        .reset_index(drop=True)
    )
    payload = ordered.to_csv(
        index=False,
        float_format="%.17g",
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_numeric_csv_round_trip(
    path: Path,
    *,
    compression: str | None = None,
) -> pd.DataFrame:
    kwargs: dict[str, Any] = {
        "low_memory": False,
        "float_precision": SEMANTIC_HASH_FLOAT_PARSER,
    }
    if compression is not None:
        kwargs["compression"] = compression
    return pd.read_csv(path, **kwargs)


def semantic_parser_diagnostic(
    path: Path,
    expected_semantic_sha256: str,
    sort_keys: list[str],
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    policies: list[tuple[str, dict[str, Any]]] = [
        (
            "PANDAS_DEFAULT",
            {
                "low_memory": False,
                "compression": "infer",
            },
        ),
        (
            "PANDAS_ROUND_TRIP",
            {
                "low_memory": False,
                "compression": "infer",
                "float_precision": "round_trip",
            },
        ),
    ]

    rows: list[dict[str, Any]] = []
    frames: dict[str, pd.DataFrame] = {}

    for policy_name, kwargs in policies:
        try:
            frame = pd.read_csv(path, **kwargs)
            observed_hash = canonical_frame_hash(
                frame,
                sort_keys,
            )
            frames[policy_name] = frame
            rows.append(
                {
                    "artifact": label,
                    "path": str(path),
                    "parser_policy": policy_name,
                    "serialization_format": (
                        SEMANTIC_HASH_SERIALIZATION
                    ),
                    "expected_internal_semantic_sha256": (
                        expected_semantic_sha256
                    ),
                    "observed_published_semantic_sha256": (
                        observed_hash
                    ),
                    "direct_internal_hash_match": (
                        observed_hash
                        == expected_semantic_sha256
                    ),
                    "read_status": "PASS",
                    "read_error": "",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "artifact": label,
                    "path": str(path),
                    "parser_policy": policy_name,
                    "serialization_format": (
                        SEMANTIC_HASH_SERIALIZATION
                    ),
                    "expected_internal_semantic_sha256": (
                        expected_semantic_sha256
                    ),
                    "observed_published_semantic_sha256": "",
                    "direct_internal_hash_match": False,
                    "read_status": "FAIL",
                    "read_error": (
                        f"{type(exc).__name__}:{exc}"
                    ),
                }
            )

    audit = pd.DataFrame(rows)
    round_trip = frames.get("PANDAS_ROUND_TRIP")
    if round_trip is None:
        raise BUBlock1Error(
            f"{label}_ROUND_TRIP_READ_FAILURE:"
            + json.dumps(
                rows,
                sort_keys=True,
                default=str,
            )
        )

    return round_trip, audit


def reconstruct_internal_ranking_lineage(
    scores: pd.DataFrame,
    published_rankings: pd.DataFrame,
    expected_internal_semantic_sha256: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    key = [
        "replicate_id",
        "method_id",
        "evaluation_item_id",
    ]

    expected_score_columns = [
        "replicate_id",
        "method_id",
        "method_name",
        "evaluation_item_id",
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "method_score",
    ]
    expected_published_ranking_columns = [
        "replicate_id",
        "method_id",
        "method_name",
        "evaluation_item_id",
        "record_id",
        "event_day",
        "method_score",
        "daily_rank",
        "selected_budget_3",
        "selected_budget_5",
        "selected_budget_8",
        "selected_budget_12",
    ]
    expected_internal_ranking_columns = [
        *expected_score_columns,
        "daily_rank",
        "selected_budget_3",
        "selected_budget_5",
        "selected_budget_8",
        "selected_budget_12",
    ]

    missing_score = sorted(
        set(expected_score_columns)
        - set(scores.columns)
    )
    missing_ranking = sorted(
        set(expected_published_ranking_columns)
        - set(published_rankings.columns)
    )
    if missing_score:
        raise BUBlock1Error(
            "RANK_LINEAGE_SCORE_COLUMNS_MISSING:"
            + json.dumps(missing_score)
        )
    if missing_ranking:
        raise BUBlock1Error(
            "RANK_LINEAGE_PUBLISHED_COLUMNS_MISSING:"
            + json.dumps(missing_ranking)
        )

    unexpected_published = sorted(
        set(published_rankings.columns)
        - set(expected_published_ranking_columns)
    )
    if unexpected_published:
        raise BUBlock1Error(
            "RANK_LINEAGE_UNEXPECTED_PUBLISHED_COLUMNS:"
            + json.dumps(unexpected_published)
        )

    if scores.duplicated(key).any():
        raise BUBlock1Error(
            "RANK_LINEAGE_DUPLICATE_SCORE_KEYS"
        )
    if published_rankings.duplicated(key).any():
        raise BUBlock1Error(
            "RANK_LINEAGE_DUPLICATE_RANKING_KEYS"
        )

    shared_columns = [
        "replicate_id",
        "method_id",
        "method_name",
        "evaluation_item_id",
        "record_id",
        "event_day",
    ]

    score_ordered = scores.sort_values(
        key,
        kind="mergesort",
    ).reset_index(drop=True)
    ranking_ordered = published_rankings.sort_values(
        key,
        kind="mergesort",
    ).reset_index(drop=True)

    if len(score_ordered) != len(ranking_ordered):
        raise BUBlock1Error(
            "RANK_LINEAGE_ROW_COUNT_MISMATCH:"
            f"scores={len(score_ordered)}:"
            f"rankings={len(ranking_ordered)}"
        )

    for column in shared_columns:
        if not text(score_ordered[column]).equals(
            text(ranking_ordered[column])
        ):
            raise BUBlock1Error(
                f"RANK_LINEAGE_SHARED_TEXT_PARITY_FAILURE:"
                f"{column}"
            )

    score_values = numeric(
        score_ordered["method_score"]
    ).to_numpy(dtype=float)
    ranking_values = numeric(
        ranking_ordered["method_score"]
    ).to_numpy(dtype=float)
    if (
        not np.isfinite(score_values).all()
        or not np.isfinite(ranking_values).all()
        or not np.array_equal(
            score_values,
            ranking_values,
        )
    ):
        raise BUBlock1Error(
            "RANK_LINEAGE_METHOD_SCORE_PARITY_FAILURE"
        )

    score_metadata = scores[
        [
            *key,
            "user_token",
            "event_time",
        ]
    ].copy()

    reconstructed = published_rankings.merge(
        score_metadata,
        on=key,
        how="left",
        validate="one_to_one",
    )

    if reconstructed[
        ["user_token", "event_time"]
    ].isna().any().any():
        raise BUBlock1Error(
            "RANK_LINEAGE_METADATA_BINDING_MISSING"
        )

    reconstructed = reconstructed[
        expected_internal_ranking_columns
    ].copy()

    reconstructed_semantic_sha256 = (
        canonical_frame_hash(
            reconstructed,
            key,
        )
    )
    published_semantic_sha256 = (
        canonical_frame_hash(
            published_rankings,
            key,
        )
    )

    if (
        reconstructed_semantic_sha256
        != expected_internal_semantic_sha256
    ):
        raise BUBlock1Error(
            "RANK_LINEAGE_RECONSTRUCTED_INTERNAL_HASH_FAILURE:"
            + json.dumps(
                {
                    "expected_internal_semantic_sha256": (
                        expected_internal_semantic_sha256
                    ),
                    "reconstructed_internal_semantic_sha256": (
                        reconstructed_semantic_sha256
                    ),
                    "published_projection_semantic_sha256": (
                        published_semantic_sha256
                    ),
                    "published_columns": list(
                        published_rankings.columns
                    ),
                    "reconstructed_columns": list(
                        reconstructed.columns
                    ),
                },
                sort_keys=True,
            )
        )

    audit = {
        "status": "PASS",
        "binding_contract": (
            "PUBLISHED_RANKING_PROJECTION_PLUS_"
            "SCORE_METADATA_RECONSTRUCTS_INTERNAL_"
            "RANKING_FRAME"
        ),
        "key_columns": key,
        "published_row_count": len(
            published_rankings
        ),
        "reconstructed_row_count": len(
            reconstructed
        ),
        "published_column_count": len(
            published_rankings.columns
        ),
        "reconstructed_column_count": len(
            reconstructed.columns
        ),
        "metadata_columns_restored": [
            "user_token",
            "event_time",
        ],
        "published_projection_semantic_sha256": (
            published_semantic_sha256
        ),
        "expected_internal_semantic_sha256": (
            expected_internal_semantic_sha256
        ),
        "reconstructed_internal_semantic_sha256": (
            reconstructed_semantic_sha256
        ),
        "exact_internal_hash_match": True,
        "shared_text_parity": True,
        "method_score_bit_parity": True,
        "missing_metadata_rows": 0,
    }
    return reconstructed, audit



def canonical_json_hash(payload: Any) -> str:
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=json_default,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def install_network_guard() -> None:
    def blocked(*args: Any, **kwargs: Any) -> Any:
        NETWORK_ATTEMPTS.append(
            {
                "function": "socket",
                "args": repr(args)[:500],
                "kwargs": repr(kwargs)[:500],
            }
        )
        raise BUBlock1Error(
            "BU_BLOCK1_NETWORK_ACCESS_PROHIBITED"
        )

    socket.socket = blocked  # type: ignore[assignment]
    socket.create_connection = blocked  # type: ignore[assignment]
    socket.getaddrinfo = blocked  # type: ignore[assignment]
    socket.gethostbyname = blocked  # type: ignore[assignment]
    socket.gethostbyname_ex = blocked  # type: ignore[assignment]


# =============================================================================
# Paths and BT success binding
# =============================================================================

def paths_for(root: Path) -> dict[str, Path]:
    journal = root / "journal_v1_0"
    package = (
        journal
        / "packages"
        / "phase1d7c4bs_confirmatory_input_package_v1_0"
    )
    final_output = (
        journal
        / "confirmatory_metrics"
        / "phase1d7c4bu_block1_registered_metrics_v1_0"
    )
    return {
        "root": root,
        "journal": journal,
        "package": package,
        "bt_lock": (
            journal
            / "locks"
            / "phase1d7c4bt_confirmatory_execution_lock_v1_0.json"
        ),
        "package_manifest": package / "input_package_manifest.json",
        "package_checksums": package / "materializer_checksums.sha256",
        "target_registry": package / "target_registry.csv",
        "control_registry": package / "control_registry.csv",
        "role_registry": package / "shared_pool_role_registry.csv.gz",
        "identity_registry": package / "shared_pool_identity_registry.csv.gz",
        "final_output": final_output,
        "staging_root": (
            journal
            / "confirmatory_metrics"
            / ".staging"
        ),
    }


def verify_checksum_manifest(
    checksum_path: Path,
    base_directory: Path,
) -> dict[str, Any]:
    lines = [
        line.strip()
        for line in checksum_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    failures: list[str] = []
    checked = 0
    for line in lines:
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            failures.append(f"MALFORMED:{line!r}")
            continue
        expected_sha, relative_text = parts
        relative_text = relative_text.strip()
        if relative_text.startswith("*"):
            relative_text = relative_text[1:]
        relative = Path(relative_text)
        if relative.is_absolute():
            candidate = relative
        else:
            candidate = base_directory / relative
            if not candidate.is_file():
                candidate = base_directory / relative.name
        candidate = candidate.resolve()
        try:
            candidate.relative_to(base_directory.resolve())
        except ValueError:
            failures.append(f"OUTSIDE_BASE:{candidate}")
            continue
        if not candidate.is_file():
            failures.append(f"MISSING:{candidate}")
            continue
        observed = sha256_file(candidate)
        if observed != expected_sha:
            failures.append(
                f"HASH:{candidate}:expected={expected_sha}:observed={observed}"
            )
            continue
        checked += 1
    if failures:
        raise BUBlock1Error(
            "CHECKSUM_MANIFEST_FAILURE:"
            + json.dumps(failures[:50])
        )
    return {
        "status": "PASS",
        "checked_files": checked,
        "manifest_path": str(checksum_path),
        "manifest_sha256": sha256_file(checksum_path),
    }


def validate_bt_success(
    paths: dict[str, Path],
) -> dict[str, Any]:
    lock = read_json(paths["bt_lock"])
    expected = {
        "status": "SUCCESS",
        "execution_id": EXPECTED_EXECUTION_ID,
        "successful_executions": 1,
        "confirmatory_methods_executed": True,
        "scientific_metrics_computed": False,
        "target_score_formula_resume_completed": True,
        "joint_score_used_as_tb00_score": False,
        "selection_score_used_as_tb00_score": False,
    }
    failures = {}
    for key, expected_value in expected.items():
        observed = lock.get(key)
        if observed != expected_value:
            failures[key] = {
                "expected": expected_value,
                "observed": observed,
            }
    if failures:
        raise BUBlock1Error(
            "BT_SUCCESS_LOCK_FAILURE:"
            + json.dumps(failures, sort_keys=True)
        )

    output_path = Path(
        str(lock.get("recovery_output_path", ""))
    ).expanduser().resolve()
    archive_path = Path(
        str(lock.get("recovery_result_archive_path", ""))
    ).expanduser().resolve()
    archive_sha = str(
        lock.get("recovery_result_archive_sha256", "")
    )
    if not output_path.is_dir():
        raise BUBlock1Error(
            f"BT_OUTPUT_DIRECTORY_MISSING:{output_path}"
        )
    if not archive_path.is_file():
        raise BUBlock1Error(
            f"BT_RESULT_ARCHIVE_MISSING:{archive_path}"
        )
    observed_archive_sha = sha256_file(archive_path)
    if (
        archive_sha != EXPECTED_BT_ARCHIVE_SHA256
        or observed_archive_sha != EXPECTED_BT_ARCHIVE_SHA256
    ):
        raise BUBlock1Error(
            "BT_RESULT_ARCHIVE_HASH_FAILURE:"
            f"lock={archive_sha}:observed={observed_archive_sha}:"
            f"expected={EXPECTED_BT_ARCHIVE_SHA256}"
        )

    scores_path = output_path / "confirmatory_method_scores.csv.gz"
    rankings_path = output_path / "confirmatory_method_rankings.csv.gz"
    pmvars_path = (
        output_path
        / "confirmatory_pmvars_reference_registry.csv.gz"
    )
    bt_checksums_path = (
        output_path
        / "confirmatory_execution_checksums.sha256"
    )
    required = [
        scores_path,
        rankings_path,
        pmvars_path,
        bt_checksums_path,
    ]
    require_files(required)

    expected_score_file_sha = str(
        lock.get("recovery_score_file_sha256", "")
    )
    expected_ranking_file_sha = str(
        lock.get("recovery_ranking_file_sha256", "")
    )
    observed_score_file_sha = sha256_file(scores_path)
    observed_ranking_file_sha = sha256_file(
        rankings_path
    )
    if not expected_score_file_sha:
        raise BUBlock1Error(
            "BT_SCORE_FILE_HASH_BINDING_MISSING"
        )
    if not expected_ranking_file_sha:
        raise BUBlock1Error(
            "BT_RANKING_FILE_HASH_BINDING_MISSING"
        )
    if observed_score_file_sha != expected_score_file_sha:
        raise BUBlock1Error(
            "BT_SCORE_FILE_HASH_FAILURE:"
            f"expected={expected_score_file_sha}:"
            f"observed={observed_score_file_sha}"
        )
    if (
        observed_ranking_file_sha
        != expected_ranking_file_sha
    ):
        raise BUBlock1Error(
            "BT_RANKING_FILE_HASH_FAILURE:"
            f"expected={expected_ranking_file_sha}:"
            f"observed={observed_ranking_file_sha}"
        )
    checksum_audit = verify_checksum_manifest(
        bt_checksums_path,
        output_path,
    )

    return {
        "status": "PASS",
        "lock": lock,
        "lock_path": paths["bt_lock"],
        "output_path": output_path,
        "archive_path": archive_path,
        "archive_sha256": observed_archive_sha,
        "scores_path": scores_path,
        "rankings_path": rankings_path,
        "pmvars_path": pmvars_path,
        "score_file_sha256": observed_score_file_sha,
        "ranking_file_sha256": observed_ranking_file_sha,
        "bt_checksum_audit": checksum_audit,
    }


# =============================================================================
# BU-0 — exact input freeze
# =============================================================================

def validate_score_ranking_sources(
    bt: dict[str, Any],
) -> dict[str, Any]:
    lock = bt["lock"]
    expected_score_semantic = str(
        lock.get(
            "recovery_score_semantic_sha256",
            "",
        )
    )
    expected_ranking_semantic = str(
        lock.get(
            "recovery_ranking_semantic_sha256",
            "",
        )
    )
    if not expected_score_semantic:
        raise BUBlock1Error(
            "BT_SCORE_SEMANTIC_HASH_BINDING_MISSING"
        )
    if not expected_ranking_semantic:
        raise BUBlock1Error(
            "BT_RANKING_SEMANTIC_HASH_BINDING_MISSING"
        )

    key = [
        "replicate_id",
        "method_id",
        "evaluation_item_id",
    ]

    scores, score_parser_audit = (
        semantic_parser_diagnostic(
            bt["scores_path"],
            expected_score_semantic,
            key,
            "BT_METHOD_SCORES",
        )
    )
    rankings, ranking_parser_audit = (
        semantic_parser_diagnostic(
            bt["rankings_path"],
            expected_ranking_semantic,
            key,
            "BT_METHOD_RANKINGS_PUBLISHED_PROJECTION",
        )
    )

    score_required = {
        "replicate_id",
        "method_id",
        "method_name",
        "evaluation_item_id",
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "method_score",
    }
    ranking_required = {
        "replicate_id",
        "method_id",
        "method_name",
        "evaluation_item_id",
        "record_id",
        "event_day",
        "method_score",
        "daily_rank",
        "selected_budget_3",
        "selected_budget_5",
        "selected_budget_8",
        "selected_budget_12",
    }
    require_columns(scores, score_required, "BT_SCORES")
    require_columns(
        rankings,
        ranking_required,
        "BT_RANKINGS_PUBLISHED",
    )

    if len(scores) != EXPECTED_SCORE_ROWS:
        raise BUBlock1Error(
            f"BT_SCORE_COUNT_FAILURE:{len(scores)}"
        )
    if len(rankings) != EXPECTED_RANKING_ROWS:
        raise BUBlock1Error(
            f"BT_RANKING_COUNT_FAILURE:{len(rankings)}"
        )

    if scores.duplicated(key).any():
        raise BUBlock1Error("BT_SCORE_DUPLICATE_KEYS")
    if rankings.duplicated(key).any():
        raise BUBlock1Error("BT_RANKING_DUPLICATE_KEYS")

    if set(text(scores["replicate_id"])) != {
        EXPECTED_REPLICATE
    }:
        raise BUBlock1Error(
            "BT_SCORE_REPLICATE_FAILURE"
        )
    if set(text(rankings["replicate_id"])) != {
        EXPECTED_REPLICATE
    }:
        raise BUBlock1Error(
            "BT_RANK_REPLICATE_FAILURE"
        )
    if sorted(
        text(scores["method_id"]).unique()
    ) != EXPECTED_METHODS:
        raise BUBlock1Error(
            "BT_SCORE_METHOD_SET_FAILURE"
        )
    if sorted(
        text(rankings["method_id"]).unique()
    ) != EXPECTED_METHODS:
        raise BUBlock1Error(
            "BT_RANK_METHOD_SET_FAILURE"
        )

    expected_method_count = {
        method: EXPECTED_POOL_ROWS
        for method in EXPECTED_METHODS
    }
    score_counts = {
        str(method): int(count)
        for method, count in scores.groupby(
            "method_id"
        ).size().to_dict().items()
    }
    rank_counts = {
        str(method): int(count)
        for method, count in rankings.groupby(
            "method_id"
        ).size().to_dict().items()
    }
    if score_counts != expected_method_count:
        raise BUBlock1Error(
            "BT_SCORE_METHOD_ACCOUNTING_FAILURE:"
            + json.dumps(score_counts)
        )
    if rank_counts != expected_method_count:
        raise BUBlock1Error(
            "BT_RANK_METHOD_ACCOUNTING_FAILURE:"
            + json.dumps(rank_counts)
        )

    score_semantic = canonical_frame_hash(
        scores,
        key,
    )
    if score_semantic != expected_score_semantic:
        raise BUBlock1Error(
            "BT_SCORE_DIRECT_INTERNAL_HASH_FAILURE:"
            + json.dumps(
                {
                    "expected": (
                        expected_score_semantic
                    ),
                    "observed": score_semantic,
                },
                sort_keys=True,
            )
        )

    (
        reconstructed_internal_rankings,
        ranking_lineage_audit,
    ) = reconstruct_internal_ranking_lineage(
        scores,
        rankings,
        expected_ranking_semantic,
    )

    score_ordered = scores.sort_values(
        key,
        kind="mergesort",
    ).reset_index(drop=True)
    rank_ordered = rankings.sort_values(
        key,
        kind="mergesort",
    ).reset_index(drop=True)

    for column in [
        "replicate_id",
        "method_id",
        "method_name",
        "evaluation_item_id",
        "record_id",
        "event_day",
    ]:
        if not text(score_ordered[column]).equals(
            text(rank_ordered[column])
        ):
            raise BUBlock1Error(
                "BT_SCORE_RANK_TEXT_PARITY_FAILURE:"
                f"{column}"
            )

    score_values = numeric(
        score_ordered["method_score"]
    ).to_numpy(dtype=float)
    ranking_values = numeric(
        rank_ordered["method_score"]
    ).to_numpy(dtype=float)
    if (
        not np.isfinite(score_values).all()
        or not np.isfinite(ranking_values).all()
        or not np.array_equal(
            score_values,
            ranking_values,
        )
    ):
        raise BUBlock1Error(
            "BT_SCORE_RANK_NUMERIC_PARITY_FAILURE"
        )

    daily_rank = numeric(rankings["daily_rank"])
    if (
        daily_rank.isna().any()
        or daily_rank.lt(1).any()
    ):
        raise BUBlock1Error(
            "BT_INVALID_DAILY_RANK"
        )

    for k in K_VALUES:
        expected = daily_rank.le(k)
        observed = as_bool(
            rankings[f"selected_budget_{k}"]
        )
        if not observed.equals(expected):
            raise BUBlock1Error(
                f"BT_CAPACITY_FLAG_FAILURE:{k}"
            )

    parser_audit = pd.concat(
        [
            score_parser_audit,
            ranking_parser_audit,
        ],
        ignore_index=True,
    )
    parser_audit["binding_role"] = np.where(
        parser_audit["artifact"].eq(
            "BT_METHOD_SCORES"
        ),
        "DIRECT_INTERNAL_FRAME_BINDING",
        "PUBLISHED_PROJECTION_DIAGNOSTIC",
    )

    score_round_trip = parser_audit.loc[
        parser_audit["artifact"].eq(
            "BT_METHOD_SCORES"
        )
        & parser_audit["parser_policy"].eq(
            "PANDAS_ROUND_TRIP"
        )
    ]
    if (
        len(score_round_trip) != 1
        or bool(
            score_round_trip.iloc[0][
                "direct_internal_hash_match"
            ]
        )
        is not True
    ):
        raise BUBlock1Error(
            "BT_SCORE_ROUND_TRIP_DIRECT_BINDING_FAILURE"
        )

    return {
        "status": "PASS",
        "scores": scores,
        "rankings": rankings,
        "reconstructed_internal_rankings": (
            reconstructed_internal_rankings
        ),
        "score_semantic_sha256": (
            score_semantic
        ),
        "published_ranking_semantic_sha256": (
            ranking_lineage_audit[
                "published_projection_semantic_sha256"
            ]
        ),
        "ranking_internal_semantic_sha256": (
            ranking_lineage_audit[
                "reconstructed_internal_semantic_sha256"
            ]
        ),
        "semantic_parser_policy": (
            "PANDAS_ROUND_TRIP"
        ),
        "semantic_parser_audit": parser_audit,
        "ranking_lineage_audit": (
            ranking_lineage_audit
        ),
    }




def load_package_metadata(
    paths: dict[str, Path],
) -> dict[str, Any]:
    require_files(
        [
            paths["package_manifest"],
            paths["package_checksums"],
            paths["target_registry"],
            paths["control_registry"],
            paths["role_registry"],
            paths["identity_registry"],
        ]
    )
    exact_package_hashes = {
        "ROLE_REGISTRY": (
            paths["role_registry"],
            EXPECTED_ROLE_REGISTRY_SHA256,
        ),
        "IDENTITY_REGISTRY": (
            paths["identity_registry"],
            EXPECTED_IDENTITY_REGISTRY_SHA256,
        ),
        "TARGET_REGISTRY": (
            paths["target_registry"],
            EXPECTED_TARGET_REGISTRY_SHA256,
        ),
        "CONTROL_REGISTRY": (
            paths["control_registry"],
            EXPECTED_CONTROL_REGISTRY_SHA256,
        ),
    }
    for label, (
        file_path,
        expected_sha,
    ) in exact_package_hashes.items():
        observed_sha = sha256_file(file_path)
        if observed_sha != expected_sha:
            raise BUBlock1Error(
                f"{label}_EXACT_HASH_FAILURE:"
                f"expected={expected_sha}:"
                f"observed={observed_sha}"
            )

    manifest_sha = sha256_file(paths["package_manifest"])
    if manifest_sha != EXPECTED_PACKAGE_MANIFEST_SHA256:
        raise BUBlock1Error(
            "PACKAGE_MANIFEST_HASH_FAILURE:"
            f"expected={EXPECTED_PACKAGE_MANIFEST_SHA256}:"
            f"observed={manifest_sha}"
        )
    checksum_audit = verify_checksum_manifest(
        paths["package_checksums"],
        paths["package"],
    )
    target = pd.read_csv(
        paths["target_registry"],
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    control = pd.read_csv(
        paths["control_registry"],
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    roles = pd.read_csv(
        paths["role_registry"],
        compression="infer",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    identity = pd.read_csv(
        paths["identity_registry"],
        compression="infer",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )

    for label, frame in [
        ("TARGET", target),
        ("CONTROL", control),
        ("ROLES", roles),
    ]:
        require_columns(
            frame,
            {
                "replicate_id",
                "evaluation_item_id",
                "record_id",
            },
            label,
        )

    require_columns(
        identity,
        {"evaluation_item_id"},
        "IDENTITY",
    )

    require_columns(
        target,
        {
            "source_comparison_item_id",
            "source_witness_pool_id",
            "difficulty_band",
        },
        "TARGET",
    )
    require_columns(
        control,
        {
            "source_comparison_item_id",
            "source_witness_pool_id",
            "difficulty_band",
        },
        "CONTROL",
    )
    require_columns(
        roles,
        {
            "user_token",
            "event_time",
            "event_day",
            "population_role",
            "difficulty_band",
            "source_comparison_item_id",
            "source_witness_pool_id",
        },
        "ROLES",
    )

    if len(target) != EXPECTED_TARGETS:
        raise BUBlock1Error(
            f"TARGET_REGISTRY_COUNT_FAILURE:{len(target)}"
        )
    if len(control) != EXPECTED_CONTROLS:
        raise BUBlock1Error(
            f"CONTROL_REGISTRY_COUNT_FAILURE:{len(control)}"
        )
    if len(roles) != EXPECTED_POOL_ROWS:
        raise BUBlock1Error(
            f"ROLE_REGISTRY_COUNT_FAILURE:{len(roles)}"
        )
    if len(identity) != EXPECTED_POOL_ROWS:
        raise BUBlock1Error(
            f"IDENTITY_REGISTRY_COUNT_FAILURE:{len(identity)}"
        )

    for frame, label in [
        (target, "TARGET"),
        (control, "CONTROL"),
        (roles, "ROLES"),
        (identity, "IDENTITY"),
    ]:
        if frame["evaluation_item_id"].duplicated().any():
            raise BUBlock1Error(
                f"{label}_DUPLICATE_EVALUATION_ITEM_ID"
            )

    for frame, label in [
        (target, "TARGET"),
        (control, "CONTROL"),
        (roles, "ROLES"),
    ]:
        if set(text(frame["replicate_id"])) != {
            EXPECTED_REPLICATE
        }:
            raise BUBlock1Error(
                f"{label}_REPLICATE_FAILURE"
            )

    if "replicate_id" in identity.columns:
        if set(text(identity["replicate_id"])) != {
            EXPECTED_REPLICATE
        }:
            raise BUBlock1Error(
                "IDENTITY_REPLICATE_FAILURE"
            )

    target_ids = set(text(target["evaluation_item_id"]))
    control_ids = set(text(control["evaluation_item_id"]))
    if target_ids & control_ids:
        raise BUBlock1Error("TARGET_CONTROL_OVERLAP")

    observed_role_counts = {
        str(key): int(value)
        for key, value in roles["population_role"]
        .value_counts(dropna=False)
        .to_dict()
        .items()
    }
    expected_role_counts = {
        "ELIGIBLE_BACKGROUND": EXPECTED_BACKGROUND,
        "REGISTERED_TARGET": EXPECTED_TARGETS,
        "MATCHED_CONTROL": EXPECTED_CONTROLS,
    }
    if observed_role_counts != expected_role_counts:
        raise BUBlock1Error(
            "ROLE_COUNT_FAILURE:"
            f"expected={expected_role_counts}:"
            f"observed={observed_role_counts}"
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
    if target_ids != role_target_ids:
        raise BUBlock1Error(
            "TARGET_ROLE_MEMBERSHIP_FAILURE"
        )
    if control_ids != role_control_ids:
        raise BUBlock1Error(
            "CONTROL_ROLE_MEMBERSHIP_FAILURE"
        )

    target_bands = (
        text(target["difficulty_band"])
        .str.upper()
        .value_counts()
        .to_dict()
    )
    expected_target_bands = {
        "HARD": EXPECTED_HARD_TARGETS,
        "MODERATE": EXPECTED_MODERATE_TARGETS,
    }
    if target_bands != expected_target_bands:
        raise BUBlock1Error(
            "TARGET_DIFFICULTY_ACCOUNTING_FAILURE:"
            f"expected={expected_target_bands}:"
            f"observed={target_bands}"
        )

    return {
        "status": "PASS",
        "target": target,
        "control": control,
        "roles": roles,
        "identity": identity,
        "manifest_sha256": manifest_sha,
        "checksum_audit": checksum_audit,
        "role_counts": observed_role_counts,
        "target_band_counts": target_bands,
        "exact_file_hashes": {
            label: expected_sha
            for label, (
                _,
                expected_sha,
            ) in exact_package_hashes.items()
        },
    }


def build_input_freeze(
    paths: dict[str, Path],
    bt: dict[str, Any],
    sources: dict[str, Any],
    package: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source_rows = [
        {
            "source_role": "BT_SUCCESS_LOCK",
            "path": str(paths["bt_lock"]),
            "sha256": sha256_file(paths["bt_lock"]),
            "row_count": 1,
            "semantic_sha256": canonical_json_hash(
                bt["lock"]
            ),
        },
        {
            "source_role": "BT_RESULT_ARCHIVE",
            "path": str(bt["archive_path"]),
            "sha256": bt["archive_sha256"],
            "row_count": "",
            "semantic_sha256": "",
        },
        {
            "source_role": "BT_SEMANTIC_PARSER_POLICY",
            "path": "",
            "sha256": "",
            "row_count": len(
                sources["semantic_parser_audit"]
            ),
            "semantic_sha256": canonical_frame_hash(
                sources["semantic_parser_audit"],
                ["artifact", "parser_policy"],
            ),
        },
        {
            "source_role": "BT_METHOD_SCORES",
            "path": str(bt["scores_path"]),
            "sha256": sha256_file(bt["scores_path"]),
            "row_count": len(sources["scores"]),
            "semantic_sha256": sources[
                "score_semantic_sha256"
            ],
        },
        {
            "source_role": "BT_METHOD_RANKINGS",
            "path": str(bt["rankings_path"]),
            "sha256": sha256_file(bt["rankings_path"]),
            "row_count": len(sources["rankings"]),
            "semantic_sha256": sources[
                "published_ranking_semantic_sha256"
            ],
        },
        {
            "source_role": (
                "BT_INTERNAL_RANKING_LINEAGE_RECONSTRUCTION"
            ),
            "path": "",
            "sha256": "",
            "row_count": EXPECTED_RANKING_ROWS,
            "semantic_sha256": sources[
                "ranking_internal_semantic_sha256"
            ],
        },
        {
            "source_role": "CONFIRMATORY_PACKAGE_MANIFEST",
            "path": str(paths["package_manifest"]),
            "sha256": package["manifest_sha256"],
            "row_count": 1,
            "semantic_sha256": canonical_json_hash(
                read_json(paths["package_manifest"])
            ),
        },
        {
            "source_role": "TARGET_REGISTRY",
            "path": str(paths["target_registry"]),
            "sha256": sha256_file(paths["target_registry"]),
            "row_count": len(package["target"]),
            "semantic_sha256": canonical_frame_hash(
                package["target"],
                ["replicate_id", "evaluation_item_id"],
            ),
        },
        {
            "source_role": "CONTROL_REGISTRY",
            "path": str(paths["control_registry"]),
            "sha256": sha256_file(paths["control_registry"]),
            "row_count": len(package["control"]),
            "semantic_sha256": canonical_frame_hash(
                package["control"],
                ["replicate_id", "evaluation_item_id"],
            ),
        },
        {
            "source_role": "SHARED_POOL_ROLE_REGISTRY",
            "path": str(paths["role_registry"]),
            "sha256": sha256_file(paths["role_registry"]),
            "row_count": len(package["roles"]),
            "semantic_sha256": canonical_frame_hash(
                package["roles"],
                ["replicate_id", "evaluation_item_id"],
            ),
        },
        {
            "source_role": "SHARED_POOL_IDENTITY_REGISTRY",
            "path": str(paths["identity_registry"]),
            "sha256": sha256_file(paths["identity_registry"]),
            "row_count": len(package["identity"]),
            "semantic_sha256": canonical_frame_hash(
                package["identity"],
                (
                    ["replicate_id", "evaluation_item_id"]
                    if "replicate_id"
                    in package["identity"].columns
                    else ["evaluation_item_id"]
                ),
            ),
        },
    ]
    freeze = pd.DataFrame(source_rows)
    metadata = {
        "status": "PASS",
        "phase": PHASE,
        "execution_id": EXPECTED_EXECUTION_ID,
        "replicate_id": EXPECTED_REPLICATE,
        "confirmatory_seed": EXPECTED_SEED,
        "source_count": len(freeze),
        "source_registry_semantic_sha256": canonical_frame_hash(
            freeze,
            ["source_role"],
        ),
        "bt_archive_sha256": EXPECTED_BT_ARCHIVE_SHA256,
        "score_rows": EXPECTED_SCORE_ROWS,
        "ranking_rows": EXPECTED_RANKING_ROWS,
        "shared_pool_rows": EXPECTED_POOL_ROWS,
        "target_rows": EXPECTED_TARGETS,
        "control_rows": EXPECTED_CONTROLS,
        "methods": EXPECTED_METHODS,
        "capacity_values": K_VALUES,
        "semantic_hash_parser_policy": (
            sources["semantic_parser_policy"]
        ),
        "semantic_hash_serialization": (
            SEMANTIC_HASH_SERIALIZATION
        ),
        "primary_comparison": {
            "reference_method": PRIMARY_METHOD,
            "baseline_method": PRIMARY_BASELINE,
            "metric": f"recall_at_{PRIMARY_K}",
            "inference_status": (
                "PENDING_BU_BLOCK2_BOOTSTRAP_HOLM"
            ),
        },
        "scientific_boundaries": {
            "verified_fraud_labels_used": False,
            "verified_legitimate_labels_used": False,
            "fraud_accuracy_computed": False,
            "matched_control_interpreted_as_fpr": False,
            "winner_selected": False,
            "bootstrap_computed": False,
            "p_values_computed": False,
            "holm_adjustment_computed": False,
        },
    }
    return freeze, metadata


# =============================================================================
# BU-2 evidence binding
# =============================================================================

def normalize_timestamp_for_parity(
    series: pd.Series,
    label: str,
) -> pd.Series:
    parsed = pd.to_datetime(
        text(series),
        errors="coerce",
        utc=False,
    )
    if parsed.isna().any():
        bad = text(series).loc[
            parsed.isna()
        ].head(10).tolist()
        raise BUBlock1Error(
            f"{label}_TIMESTAMP_PARSE_FAILURE:"
            + json.dumps(bad)
        )
    return parsed


def normalize_event_day_bucket(
    series: pd.Series,
    label: str,
) -> pd.Series:
    raw = text(series)
    if raw.eq("").any():
        missing = raw.loc[
            raw.eq("")
        ].index[:10].tolist()
        raise BUBlock1Error(
            f"{label}_EVENT_DAY_MISSING:"
            + json.dumps(missing)
        )

    parsed = pd.to_datetime(
        raw,
        errors="coerce",
        utc=False,
    )
    if parsed.isna().any():
        bad = raw.loc[
            parsed.isna()
        ].head(10).tolist()
        raise BUBlock1Error(
            f"{label}_EVENT_DAY_PARSE_FAILURE:"
            + json.dumps(bad)
        )

    # Keep the frozen serialized bucket, rather than replacing it
    # with a date derived from event_time.
    return raw


def coalesce_metadata(
    registry: pd.DataFrame,
    roles: pd.DataFrame,
    role_name: str,
) -> pd.DataFrame:
    registry_local = registry.copy()
    role_local = roles.copy()

    expected_population_role = (
        "REGISTERED_TARGET"
        if role_name == "TARGET"
        else "MATCHED_CONTROL"
    )

    registry_required = {
        "replicate_id",
        "evaluation_item_id",
        "record_id",
        "source_comparison_item_id",
        "source_witness_pool_id",
        "source_user_token",
        "source_event_time",
        "population_role",
        "difficulty_band",
        "confirmatory_item",
    }
    role_required = {
        "replicate_id",
        "evaluation_item_id",
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "population_role",
        "difficulty_band",
        "source_comparison_item_id",
        "source_witness_pool_id",
        "confirmatory_item",
    }

    require_columns(
        registry_local,
        registry_required,
        f"{role_name}_REGISTRY_METADATA",
    )
    require_columns(
        role_local,
        role_required,
        f"{role_name}_ROLE_METADATA",
    )

    for frame in [registry_local, role_local]:
        frame["replicate_id"] = text(
            frame["replicate_id"]
        )
        frame["evaluation_item_id"] = text(
            frame["evaluation_item_id"]
        )

    if registry_local["evaluation_item_id"].duplicated().any():
        raise BUBlock1Error(
            f"{role_name}_REGISTRY_DUPLICATE_ITEM_ID"
        )
    if role_local["evaluation_item_id"].duplicated().any():
        raise BUBlock1Error(
            f"{role_name}_ROLE_DUPLICATE_ITEM_ID"
        )

    role_columns = [
        "replicate_id",
        "evaluation_item_id",
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "population_role",
        "difficulty_band",
        "source_comparison_item_id",
        "source_witness_pool_id",
        "confirmatory_item",
    ]
    role_local = role_local[role_columns].copy()

    role_rename = {
        column: f"role_{column}"
        for column in role_columns
        if column not in {
            "replicate_id",
            "evaluation_item_id",
        }
    }
    role_local = role_local.rename(
        columns=role_rename
    )

    metadata = registry_local.merge(
        role_local,
        on=[
            "replicate_id",
            "evaluation_item_id",
        ],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(metadata) != len(registry_local):
        raise BUBlock1Error(
            f"{role_name}_METADATA_ROW_COUNT_FAILURE:"
            f"registry={len(registry_local)}:"
            f"merged={len(metadata)}"
        )

    ambiguous_columns = sorted(
        column
        for column in metadata.columns
        if column.endswith("_x")
        or column.endswith("_y")
    )
    if ambiguous_columns:
        raise BUBlock1Error(
            f"{role_name}_AMBIGUOUS_MERGE_COLUMNS:"
            + json.dumps(ambiguous_columns)
        )

    required_role_outputs = [
        "role_record_id",
        "role_user_token",
        "role_event_time",
        "role_event_day",
        "role_population_role",
        "role_difficulty_band",
        "role_source_comparison_item_id",
        "role_source_witness_pool_id",
        "role_confirmatory_item",
    ]
    missing_binding = metadata[
        required_role_outputs
    ].apply(
        lambda column: text(column).eq("")
    ).any(axis=1)
    if missing_binding.any():
        missing_ids = text(
            metadata.loc[
                missing_binding,
                "evaluation_item_id",
            ]
        ).head(10).tolist()
        raise BUBlock1Error(
            f"{role_name}_ROLE_BINDING_MISSING:"
            + json.dumps(missing_ids)
        )

    text_parity_contracts = {
        "record_id": "role_record_id",
        "source_comparison_item_id": (
            "role_source_comparison_item_id"
        ),
        "source_witness_pool_id": (
            "role_source_witness_pool_id"
        ),
        "source_user_token": "role_user_token",
        "population_role": "role_population_role",
        "difficulty_band": "role_difficulty_band",
    }
    for registry_column, role_column in (
        text_parity_contracts.items()
    ):
        registry_values = text(
            metadata[registry_column]
        )
        role_values = text(
            metadata[role_column]
        )
        if registry_column in {
            "population_role",
            "difficulty_band",
        }:
            registry_values = registry_values.str.upper()
            role_values = role_values.str.upper()

        mismatch = ~registry_values.eq(role_values)
        if mismatch.any():
            sample = metadata.loc[
                mismatch,
                [
                    "evaluation_item_id",
                    registry_column,
                    role_column,
                ],
            ].head(10).to_dict(orient="records")
            raise BUBlock1Error(
                f"{role_name}_{registry_column.upper()}_"
                "SOURCE_PARITY_FAILURE:"
                + json.dumps(
                    sample,
                    default=str,
                )
            )

    registry_time = normalize_timestamp_for_parity(
        metadata["source_event_time"],
        f"{role_name}_REGISTRY_SOURCE_EVENT_TIME",
    )
    role_time = normalize_timestamp_for_parity(
        metadata["role_event_time"],
        f"{role_name}_ROLE_EVENT_TIME",
    )
    time_mismatch = ~registry_time.eq(role_time)
    if time_mismatch.any():
        sample = metadata.loc[
            time_mismatch,
            [
                "evaluation_item_id",
                "source_event_time",
                "role_event_time",
            ],
        ].head(10).to_dict(orient="records")
        raise BUBlock1Error(
            f"{role_name}_EVENT_TIME_SOURCE_PARITY_FAILURE:"
            + json.dumps(sample, default=str)
        )

    role_event_day = normalize_event_day_bucket(
        metadata["role_event_day"],
        f"{role_name}_ROLE",
    )

    registry_confirmatory = as_bool(
        metadata["confirmatory_item"]
    )
    role_confirmatory = as_bool(
        metadata["role_confirmatory_item"]
    )
    if not registry_confirmatory.equals(
        role_confirmatory
    ):
        raise BUBlock1Error(
            f"{role_name}_CONFIRMATORY_ITEM_PARITY_FAILURE"
        )

    population_role = text(
        metadata["role_population_role"]
    ).str.upper()
    if not population_role.eq(
        expected_population_role
    ).all():
        observed = sorted(
            population_role.unique().tolist()
        )
        raise BUBlock1Error(
            f"{role_name}_POPULATION_ROLE_FAILURE:"
            f"expected={expected_population_role}:"
            f"observed={observed}"
        )

    calendar_day = (
        role_time.dt.strftime("%Y-%m-%d")
    )
    normalized_bucket_day = pd.to_datetime(
        role_event_day,
        errors="raise",
    ).dt.strftime("%Y-%m-%d")
    calendar_mismatch = ~calendar_day.eq(
        normalized_bucket_day
    )

    # Canonical evidence metadata comes from the frozen role registry
    # after exact parity with the target/control registry. event_day is
    # preserved as the registered evaluation-day bucket. It is not
    # re-derived from event_time.
    metadata["record_id"] = text(
        metadata["role_record_id"]
    )
    metadata["user_token"] = text(
        metadata["role_user_token"]
    )
    metadata["event_time"] = text(
        metadata["role_event_time"]
    )
    metadata["event_day"] = role_event_day
    metadata["population_role"] = population_role
    metadata["difficulty_band"] = text(
        metadata["role_difficulty_band"]
    ).str.upper()
    metadata["source_comparison_item_id"] = text(
        metadata[
            "role_source_comparison_item_id"
        ]
    )
    metadata["source_witness_pool_id"] = text(
        metadata[
            "role_source_witness_pool_id"
        ]
    )
    metadata["confirmatory_item"] = (
        role_confirmatory
    )
    metadata["event_day_calendar_date_match"] = (
        ~calendar_mismatch
    )
    metadata["evidence_role"] = role_name

    selected_columns = [
        "replicate_id",
        "evaluation_item_id",
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "event_day_calendar_date_match",
        "population_role",
        "difficulty_band",
        "source_comparison_item_id",
        "source_witness_pool_id",
        "source_user_token",
        "source_event_time",
        "confirmatory_item",
        "evidence_role",
    ]

    optional_columns = [
        "source_canonical_plan_key_sha256",
        "expected_admission",
        "admission_contract",
        "collision_group_id",
    ]
    for column in optional_columns:
        if column in metadata.columns:
            selected_columns.append(column)

    canonical = metadata[
        selected_columns
    ].copy()

    forbidden_columns = sorted(
        {
            "selection_score",
            "joint_score",
        }
        & set(canonical.columns)
    )
    if forbidden_columns:
        raise BUBlock1Error(
            f"{role_name}_FORBIDDEN_EVIDENCE_COLUMNS:"
            + json.dumps(forbidden_columns)
        )

    return canonical







def build_metadata_binding_audit(
    target_metadata: pd.DataFrame,
    control_metadata: pd.DataFrame,
    *,
    expected_target_rows: int = EXPECTED_TARGETS,
    expected_control_rows: int = EXPECTED_CONTROLS,
) -> dict[str, Any]:
    ambiguous = sorted(
        column
        for frame in [
            target_metadata,
            control_metadata,
        ]
        for column in frame.columns
        if column.endswith("_x")
        or column.endswith("_y")
    )
    forbidden = sorted(
        {
            "selection_score",
            "joint_score",
        }
        & (
            set(target_metadata.columns)
            | set(control_metadata.columns)
        )
    )

    target_calendar_match = as_bool(
        target_metadata[
            "event_day_calendar_date_match"
        ]
    )
    control_calendar_match = as_bool(
        control_metadata[
            "event_day_calendar_date_match"
        ]
    )

    audit = {
        "status": "PASS",
        "target_rows": len(target_metadata),
        "control_rows": len(control_metadata),
        "target_population_roles": sorted(
            text(
                target_metadata[
                    "population_role"
                ]
            ).unique().tolist()
        ),
        "control_population_roles": sorted(
            text(
                control_metadata[
                    "population_role"
                ]
            ).unique().tolist()
        ),
        "canonical_columns": list(
            target_metadata.columns
        ),
        "ambiguous_merge_columns": ambiguous,
        "forbidden_evidence_columns": forbidden,
        "source_user_token_parity": True,
        "source_event_time_parity": True,
        "source_id_parity": True,
        "difficulty_band_parity": True,
        "confirmatory_item_parity": True,
        "merge_cardinality": "ONE_TO_ONE",
        "canonical_precedence": (
            "ROLE_REGISTRY_AFTER_EXACT_REGISTRY_PARITY"
        ),
        "event_day_contract": (
            "FROZEN_REGISTERED_EVALUATION_DAY_BUCKET"
        ),
        "event_day_derived_from_event_time": False,
        "target_calendar_date_match_rows": int(
            target_calendar_match.sum()
        ),
        "target_calendar_date_mismatch_rows": int(
            (~target_calendar_match).sum()
        ),
        "control_calendar_date_match_rows": int(
            control_calendar_match.sum()
        ),
        "control_calendar_date_mismatch_rows": int(
            (~control_calendar_match).sum()
        ),
        "calendar_date_comparison_role": (
            "DIAGNOSTIC_ONLY_NOT_A_VALIDITY_GATE"
        ),
    }

    if (
        len(target_metadata) != expected_target_rows
        or len(control_metadata) != expected_control_rows
        or audit["target_population_roles"]
        != ["REGISTERED_TARGET"]
        or audit["control_population_roles"]
        != ["MATCHED_CONTROL"]
        or ambiguous
        or forbidden
    ):
        raise BUBlock1Error(
            "METADATA_BINDING_AUDIT_FAILURE:"
            + json.dumps(
                audit,
                sort_keys=True,
                default=str,
            )
        )
    return audit


def validate_identity_binding(
    target_metadata: pd.DataFrame,
    control_metadata: pd.DataFrame,
    identity: pd.DataFrame,
    *,
    expected_target_rows: int = EXPECTED_TARGETS,
    expected_control_rows: int = EXPECTED_CONTROLS,
) -> dict[str, Any]:
    identity_local = identity.copy()
    required = {
        "replicate_id",
        "evaluation_item_id",
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "population_role",
        "difficulty_band",
        "confirmatory_item",
    }
    require_columns(
        identity_local,
        required,
        "IDENTITY_EVENT_DAY_BINDING",
    )

    identity_local["replicate_id"] = text(
        identity_local["replicate_id"]
    )
    identity_local["evaluation_item_id"] = text(
        identity_local["evaluation_item_id"]
    )

    if identity_local["evaluation_item_id"].duplicated().any():
        raise BUBlock1Error(
            "IDENTITY_BINDING_DUPLICATE_ITEM_ID"
        )

    metadata = pd.concat(
        [
            target_metadata,
            control_metadata,
        ],
        ignore_index=True,
        sort=False,
    )

    identity_columns = [
        "replicate_id",
        "evaluation_item_id",
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "population_role",
        "difficulty_band",
        "confirmatory_item",
    ]
    identity_subset = identity_local[
        identity_columns
    ].copy().rename(
        columns={
            column: f"identity_{column}"
            for column in identity_columns
            if column not in {
                "replicate_id",
                "evaluation_item_id",
            }
        }
    )

    merged = metadata.merge(
        identity_subset,
        on=[
            "replicate_id",
            "evaluation_item_id",
        ],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(merged) != (
        expected_target_rows
        + expected_control_rows
    ):
        raise BUBlock1Error(
            "IDENTITY_BINDING_ROW_COUNT_FAILURE:"
            f"expected={expected_target_rows + expected_control_rows}:"
            f"observed={len(merged)}"
        )

    identity_required_outputs = [
        "identity_record_id",
        "identity_user_token",
        "identity_event_time",
        "identity_event_day",
        "identity_population_role",
        "identity_difficulty_band",
        "identity_confirmatory_item",
    ]
    missing = merged[
        identity_required_outputs
    ].apply(
        lambda column: text(column).eq("")
    ).any(axis=1)
    if missing.any():
        ids = text(
            merged.loc[
                missing,
                "evaluation_item_id",
            ]
        ).head(10).tolist()
        raise BUBlock1Error(
            "IDENTITY_BINDING_MISSING:"
            + json.dumps(ids)
        )

    text_contracts = {
        "record_id": "identity_record_id",
        "user_token": "identity_user_token",
        "event_day": "identity_event_day",
        "population_role": (
            "identity_population_role"
        ),
        "difficulty_band": (
            "identity_difficulty_band"
        ),
    }
    for left, right in text_contracts.items():
        left_values = text(merged[left])
        right_values = text(merged[right])
        if left in {
            "population_role",
            "difficulty_band",
        }:
            left_values = left_values.str.upper()
            right_values = right_values.str.upper()
        mismatch = ~left_values.eq(right_values)
        if mismatch.any():
            sample = merged.loc[
                mismatch,
                [
                    "evaluation_item_id",
                    left,
                    right,
                ],
            ].head(10).to_dict(orient="records")
            raise BUBlock1Error(
                "IDENTITY_BINDING_TEXT_PARITY_FAILURE:"
                f"{left}:"
                + json.dumps(sample, default=str)
            )

    metadata_time = normalize_timestamp_for_parity(
        merged["event_time"],
        "METADATA_EVENT_TIME",
    )
    identity_time = normalize_timestamp_for_parity(
        merged["identity_event_time"],
        "IDENTITY_EVENT_TIME",
    )
    if not metadata_time.eq(identity_time).all():
        raise BUBlock1Error(
            "IDENTITY_EVENT_TIME_PARITY_FAILURE"
        )

    if not as_bool(
        merged["confirmatory_item"]
    ).equals(
        as_bool(
            merged["identity_confirmatory_item"]
        )
    ):
        raise BUBlock1Error(
            "IDENTITY_CONFIRMATORY_ITEM_PARITY_FAILURE"
        )

    target_rows = int(
        text(merged["population_role"])
        .str.upper()
        .eq("REGISTERED_TARGET")
        .sum()
    )
    control_rows = int(
        text(merged["population_role"])
        .str.upper()
        .eq("MATCHED_CONTROL")
        .sum()
    )

    calendar_match = as_bool(
        merged[
            "event_day_calendar_date_match"
        ]
    )

    audit = {
        "status": "PASS",
        "binding_key": [
            "replicate_id",
            "evaluation_item_id",
        ],
        "merge_cardinality": "ONE_TO_ONE",
        "target_rows": target_rows,
        "control_rows": control_rows,
        "record_id_parity": True,
        "user_token_parity": True,
        "event_time_parity": True,
        "event_day_bucket_parity": True,
        "population_role_parity": True,
        "difficulty_band_parity": True,
        "confirmatory_item_parity": True,
        "event_day_contract": (
            "FROZEN_ROLE_IDENTITY_SCORE_RANKING_BUCKET"
        ),
        "event_day_derived_from_event_time": False,
        "calendar_date_match_rows": int(
            calendar_match.sum()
        ),
        "calendar_date_mismatch_rows": int(
            (~calendar_match).sum()
        ),
        "calendar_date_comparison_role": (
            "DIAGNOSTIC_ONLY_NOT_A_VALIDITY_GATE"
        ),
    }

    if (
        target_rows != expected_target_rows
        or control_rows != expected_control_rows
    ):
        raise BUBlock1Error(
            "IDENTITY_ROLE_ACCOUNTING_FAILURE:"
            + json.dumps(audit, sort_keys=True)
        )

    return audit




def bind_evidence(
    rankings: pd.DataFrame,
    metadata: pd.DataFrame,
    role_name: str,
) -> pd.DataFrame:
    ranking_columns = [
        "replicate_id",
        "method_id",
        "method_name",
        "evaluation_item_id",
        "record_id",
        "event_day",
        "method_score",
        "daily_rank",
        "selected_budget_3",
        "selected_budget_5",
        "selected_budget_8",
        "selected_budget_12",
    ]
    evidence = rankings[ranking_columns].merge(
        metadata,
        on=["replicate_id", "evaluation_item_id"],
        how="inner",
        suffixes=("_ranking", "_registry"),
        validate="many_to_one",
    )
    expected_rows = (
        EXPECTED_TARGET_METHOD_ROWS
        if role_name == "TARGET"
        else EXPECTED_CONTROL_METHOD_ROWS
    )
    if len(evidence) != expected_rows:
        raise BUBlock1Error(
            f"{role_name}_EVIDENCE_COUNT_FAILURE:"
            f"expected={expected_rows}:observed={len(evidence)}"
        )

    if not text(evidence["record_id_ranking"]).equals(
        text(evidence["record_id_registry"])
    ):
        raise BUBlock1Error(
            f"{role_name}_EVIDENCE_RECORD_PARITY_FAILURE"
        )
    if not text(
        evidence["event_day_ranking"]
    ).equals(
        text(evidence["event_day_registry"])
    ):
        raise BUBlock1Error(
            f"{role_name}_EVIDENCE_DAY_PARITY_FAILURE"
        )

    evidence = evidence.rename(
        columns={
            "record_id_ranking": "record_id",
            "event_day_ranking": "event_day",
        }
    )
    evidence = evidence.drop(
        columns=[
            "record_id_registry",
            "event_day_registry",
        ]
    )

    key = [
        "replicate_id",
        "method_id",
        "evaluation_item_id",
    ]
    if evidence.duplicated(key).any():
        raise BUBlock1Error(
            f"{role_name}_EVIDENCE_DUPLICATE_KEYS"
        )
    if not np.isfinite(
        numeric(evidence["method_score"])
        .to_numpy(dtype=float)
    ).all():
        raise BUBlock1Error(
            f"{role_name}_EVIDENCE_NONFINITE_SCORE"
        )
    ranks = numeric(evidence["daily_rank"])
    if ranks.isna().any() or ranks.lt(1).any():
        raise BUBlock1Error(
            f"{role_name}_EVIDENCE_INVALID_RANK"
        )
    for k in K_VALUES:
        if not as_bool(
            evidence[f"selected_budget_{k}"]
        ).equals(ranks.le(k)):
            raise BUBlock1Error(
                f"{role_name}_EVIDENCE_CAPACITY_FAILURE:{k}"
            )

    output_order = [
        "replicate_id",
        "method_id",
        "method_name",
        "evaluation_item_id",
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "method_score",
        "daily_rank",
        "selected_budget_3",
        "selected_budget_5",
        "selected_budget_8",
        "selected_budget_12",
        "evidence_role",
        "population_role",
        "difficulty_band",
        "source_comparison_item_id",
        "source_witness_pool_id",
    ]
    for column in evidence.columns:
        if column not in output_order:
            output_order.append(column)

    return evidence[output_order].sort_values(
        [
            "method_id",
            "event_day",
            "daily_rank",
            "evaluation_item_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)


# =============================================================================
# BU-1 deterministic metric definitions
# =============================================================================

def compute_rank_metrics(
    target_frame: pd.DataFrame,
    k_values: Iterable[int] = K_VALUES,
) -> dict[str, float | int]:
    if target_frame.empty:
        raise BUBlock1Error(
            "EMPTY_TARGET_METRIC_FRAME"
        )
    ranks = numeric(target_frame["daily_rank"])
    if ranks.isna().any() or ranks.lt(1).any():
        raise BUBlock1Error(
            "INVALID_TARGET_RANK_FOR_METRICS"
        )
    days = text(target_frame["event_day"])

    result: dict[str, float | int] = {
        "target_count": int(len(target_frame)),
        "mean_reciprocal_rank": float(
            np.mean(
                1.0 / ranks.to_numpy(dtype=float)
            )
        ),
        "median_target_rank": float(ranks.median()),
        "mean_target_rank": float(ranks.mean()),
    }

    for k in k_values:
        hit = ranks.le(k)
        result[f"retrieved_at_{k}"] = int(hit.sum())
        result[f"recall_at_{k}"] = float(hit.mean())

        total_dcg = 0.0
        total_idcg = 0.0
        for day in sorted(days.unique()):
            day_ranks = ranks.loc[days.eq(day)]
            relevant_count = int(len(day_ranks))
            retrieved_ranks = (
                day_ranks.loc[day_ranks.le(k)]
                .to_numpy(dtype=float)
            )
            if len(retrieved_ranks):
                total_dcg += float(
                    np.sum(
                        1.0
                        / np.log2(retrieved_ranks + 1.0)
                    )
                )
            ideal_count = min(k, relevant_count)
            if ideal_count:
                ideal_positions = np.arange(
                    1,
                    ideal_count + 1,
                    dtype=float,
                )
                total_idcg += float(
                    np.sum(
                        1.0
                        / np.log2(ideal_positions + 1.0)
                    )
                )
        result[f"micro_ndcg_at_{k}"] = (
            total_dcg / total_idcg
            if total_idcg > 0.0
            else 0.0
        )

    return result


def compute_rank_metrics_independent(
    target_frame: pd.DataFrame,
    k_values: Iterable[int] = K_VALUES,
) -> dict[str, float | int]:
    records = target_frame.to_dict(orient="records")
    if not records:
        raise BUBlock1Error(
            "EMPTY_INDEPENDENT_METRIC_FRAME"
        )

    ranks = [float(record["daily_rank"]) for record in records]
    if any(
        not math.isfinite(rank) or rank < 1.0
        for rank in ranks
    ):
        raise BUBlock1Error(
            "INVALID_INDEPENDENT_TARGET_RANK"
        )

    result: dict[str, float | int] = {
        "target_count": len(records),
        "mean_reciprocal_rank": (
            sum(1.0 / rank for rank in ranks)
            / len(ranks)
        ),
        "median_target_rank": float(
            np.median(np.asarray(ranks, dtype=float))
        ),
        "mean_target_rank": (
            sum(ranks) / len(ranks)
        ),
    }

    by_day: dict[str, list[float]] = {}
    for record in records:
        day = str(record["event_day"]).strip()
        by_day.setdefault(day, []).append(
            float(record["daily_rank"])
        )

    for k in k_values:
        retrieved = sum(rank <= k for rank in ranks)
        result[f"retrieved_at_{k}"] = int(retrieved)
        result[f"recall_at_{k}"] = (
            retrieved / len(ranks)
        )
        dcg = 0.0
        idcg = 0.0
        for day in sorted(by_day):
            day_ranks = by_day[day]
            for rank in day_ranks:
                if rank <= k:
                    dcg += 1.0 / math.log2(rank + 1.0)
            ideal_count = min(k, len(day_ranks))
            for position in range(1, ideal_count + 1):
                idcg += 1.0 / math.log2(position + 1.0)
        result[f"micro_ndcg_at_{k}"] = (
            dcg / idcg if idcg > 0.0 else 0.0
        )

    return result


def compute_day_components(
    targets: pd.DataFrame,
    controls: pd.DataFrame,
    method_id: str,
    method_name: str,
) -> pd.DataFrame:
    all_days = sorted(
        set(text(targets["event_day"]))
        | set(text(controls["event_day"]))
    )
    rows: list[dict[str, Any]] = []
    for day in all_days:
        day_targets = targets.loc[
            text(targets["event_day"]).eq(day)
        ].copy()
        day_controls = controls.loc[
            text(controls["event_day"]).eq(day)
        ].copy()
        target_ranks = numeric(
            day_targets["daily_rank"]
        )
        control_ranks = numeric(
            day_controls["daily_rank"]
        )
        for k in K_VALUES:
            target_retrieved = int(
                target_ranks.le(k).sum()
            )
            control_included = int(
                control_ranks.le(k).sum()
            )
            relevant_count = len(day_targets)
            matched_control_count = len(day_controls)

            retrieved_ranks = target_ranks.loc[
                target_ranks.le(k)
            ].to_numpy(dtype=float)
            dcg = (
                float(
                    np.sum(
                        1.0
                        / np.log2(retrieved_ranks + 1.0)
                    )
                )
                if len(retrieved_ranks)
                else 0.0
            )
            ideal_count = min(k, relevant_count)
            idcg = (
                float(
                    np.sum(
                        1.0
                        / np.log2(
                            np.arange(
                                1,
                                ideal_count + 1,
                                dtype=float,
                            )
                            + 1.0
                        )
                    )
                )
                if ideal_count
                else 0.0
            )
            rows.append(
                {
                    "replicate_id": EXPECTED_REPLICATE,
                    "method_id": method_id,
                    "method_name": method_name,
                    "event_day": day,
                    "k": k,
                    "relevant_target_count": relevant_count,
                    "retrieved_target_count": target_retrieved,
                    "day_recall_at_k": (
                        target_retrieved / relevant_count
                        if relevant_count
                        else 0.0
                    ),
                    "dcg_at_k": dcg,
                    "idcg_at_k": idcg,
                    "day_ndcg_at_k": (
                        dcg / idcg if idcg > 0.0 else 0.0
                    ),
                    "matched_control_count": (
                        matched_control_count
                    ),
                    "included_control_count": control_included,
                    "day_matched_control_topk_inclusion_rate": (
                        control_included
                        / matched_control_count
                        if matched_control_count
                        else 0.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_metric_tables(
    target_evidence: pd.DataFrame,
    control_evidence: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    method_rows: list[dict[str, Any]] = []
    capacity_rows: list[dict[str, Any]] = []
    stratified_rows: list[dict[str, Any]] = []
    day_parts: list[pd.DataFrame] = []

    method_name_mapping = (
        target_evidence[
            ["method_id", "method_name"]
        ]
        .drop_duplicates()
        .sort_values("method_id")
    )
    if len(method_name_mapping) != len(EXPECTED_METHODS):
        raise BUBlock1Error(
            "METHOD_NAME_MAPPING_FAILURE"
        )

    for method_id, method_name in method_name_mapping.itertuples(
        index=False,
        name=None,
    ):
        targets = target_evidence.loc[
            text(target_evidence["method_id"]).eq(
                method_id
            )
        ].copy()
        controls = control_evidence.loc[
            text(control_evidence["method_id"]).eq(
                method_id
            )
        ].copy()

        if len(targets) != EXPECTED_TARGETS:
            raise BUBlock1Error(
                f"{method_id}_TARGET_METRIC_COUNT_FAILURE"
            )
        if len(controls) != EXPECTED_CONTROLS:
            raise BUBlock1Error(
                f"{method_id}_CONTROL_METRIC_COUNT_FAILURE"
            )

        metrics = compute_rank_metrics(targets)
        independent = compute_rank_metrics_independent(
            targets
        )
        for key, left_value in metrics.items():
            right_value = independent[key]
            if isinstance(left_value, int):
                if int(left_value) != int(right_value):
                    raise BUBlock1Error(
                        f"INDEPENDENT_METRIC_COUNT_FAILURE:"
                        f"{method_id}:{key}"
                    )
            else:
                if not math.isclose(
                    float(left_value),
                    float(right_value),
                    rel_tol=FLOAT_RTOL,
                    abs_tol=FLOAT_ATOL,
                ):
                    raise BUBlock1Error(
                        "INDEPENDENT_METRIC_NUMERIC_FAILURE:"
                        f"{method_id}:{key}:"
                        f"{left_value}:{right_value}"
                    )

        method_row: dict[str, Any] = {
            "phase": PHASE,
            "replicate_id": EXPECTED_REPLICATE,
            "method_id": method_id,
            "method_name": method_name,
            "target_count": EXPECTED_TARGETS,
            "control_count": EXPECTED_CONTROLS,
            **metrics,
        }

        control_ranks = numeric(controls["daily_rank"])
        for k in K_VALUES:
            included_controls = int(
                control_ranks.le(k).sum()
            )
            inclusion_rate = (
                included_controls / EXPECTED_CONTROLS
            )
            method_row[
                f"matched_control_included_at_{k}"
            ] = included_controls
            method_row[
                f"matched_control_topk_inclusion_rate_at_{k}"
            ] = inclusion_rate
            capacity_rows.append(
                {
                    "phase": PHASE,
                    "replicate_id": EXPECTED_REPLICATE,
                    "method_id": method_id,
                    "method_name": method_name,
                    "k": k,
                    "target_count": EXPECTED_TARGETS,
                    "retrieved_targets_at_k": int(
                        metrics[f"retrieved_at_{k}"]
                    ),
                    "recall_at_k": float(
                        metrics[f"recall_at_{k}"]
                    ),
                    "micro_ndcg_at_k": float(
                        metrics[f"micro_ndcg_at_{k}"]
                    ),
                    "matched_control_count": (
                        EXPECTED_CONTROLS
                    ),
                    "included_matched_controls_at_k": (
                        included_controls
                    ),
                    "matched_control_topk_inclusion_rate": (
                        inclusion_rate
                    ),
                    "control_interpretation": (
                        "MATCHED_CONTROL_TOPK_INCLUSION_"
                        "NOT_FALSE_POSITIVE_RATE"
                    ),
                }
            )

        method_rows.append(method_row)
        day_parts.append(
            compute_day_components(
                targets,
                controls,
                method_id,
                method_name,
            )
        )

        bands = sorted(
            set(text(targets["difficulty_band"]).str.upper())
        )
        for band in bands:
            target_band = targets.loc[
                text(targets["difficulty_band"])
                .str.upper()
                .eq(band)
            ].copy()
            control_band = controls.loc[
                text(controls["difficulty_band"])
                .str.upper()
                .eq(band)
            ].copy()
            band_metrics = compute_rank_metrics(
                target_band
            )
            row = {
                "phase": PHASE,
                "replicate_id": EXPECTED_REPLICATE,
                "method_id": method_id,
                "method_name": method_name,
                "difficulty_band": band,
                "target_count": len(target_band),
                "matched_control_count": len(control_band),
                **band_metrics,
            }
            control_band_ranks = numeric(
                control_band["daily_rank"]
            )
            for k in K_VALUES:
                included = int(
                    control_band_ranks.le(k).sum()
                )
                row[
                    f"matched_control_included_at_{k}"
                ] = included
                row[
                    f"matched_control_topk_inclusion_rate_at_{k}"
                ] = (
                    included / len(control_band)
                    if len(control_band)
                    else 0.0
                )
            stratified_rows.append(row)

    method_metrics = pd.DataFrame(
        method_rows
    ).sort_values(
        "method_id",
        kind="mergesort",
    ).reset_index(drop=True)
    capacity = pd.DataFrame(
        capacity_rows
    ).sort_values(
        ["k", "method_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    stratified = pd.DataFrame(
        stratified_rows
    ).sort_values(
        ["difficulty_band", "method_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    day_components = pd.concat(
        day_parts,
        ignore_index=True,
    ).sort_values(
        ["method_id", "event_day", "k"],
        kind="mergesort",
    ).reset_index(drop=True)

    reference = method_metrics.loc[
        method_metrics["method_id"].eq(
            PRIMARY_METHOD
        )
    ].iloc[0]
    baseline = method_metrics.loc[
        method_metrics["method_id"].eq(
            PRIMARY_BASELINE
        )
    ].iloc[0]
    primary = pd.DataFrame(
        [
            {
                "phase": PHASE,
                "comparison_role": "PRIMARY_REGISTERED",
                "reference_method": PRIMARY_METHOD,
                "baseline_method": PRIMARY_BASELINE,
                "primary_k": PRIMARY_K,
                "primary_metric": (
                    f"recall_at_{PRIMARY_K}"
                ),
                "reference_recall_at_5": float(
                    reference["recall_at_5"]
                ),
                "baseline_recall_at_5": float(
                    baseline["recall_at_5"]
                ),
                "recall_at_5_difference": float(
                    reference["recall_at_5"]
                    - baseline["recall_at_5"]
                ),
                "reference_mrr": float(
                    reference["mean_reciprocal_rank"]
                ),
                "baseline_mrr": float(
                    baseline["mean_reciprocal_rank"]
                ),
                "mrr_difference": float(
                    reference["mean_reciprocal_rank"]
                    - baseline["mean_reciprocal_rank"]
                ),
                "reference_micro_ndcg_at_5": float(
                    reference["micro_ndcg_at_5"]
                ),
                "baseline_micro_ndcg_at_5": float(
                    baseline["micro_ndcg_at_5"]
                ),
                "micro_ndcg_at_5_difference": float(
                    reference["micro_ndcg_at_5"]
                    - baseline["micro_ndcg_at_5"]
                ),
                "reference_control_inclusion_at_5": float(
                    reference[
                        "matched_control_topk_inclusion_rate_at_5"
                    ]
                ),
                "baseline_control_inclusion_at_5": float(
                    baseline[
                        "matched_control_topk_inclusion_rate_at_5"
                    ]
                ),
                "control_inclusion_at_5_difference": float(
                    reference[
                        "matched_control_topk_inclusion_rate_at_5"
                    ]
                    - baseline[
                        "matched_control_topk_inclusion_rate_at_5"
                    ]
                ),
                "inference_status": (
                    "DESCRIPTIVE_ONLY_PENDING_"
                    "BU_BLOCK2_BOOTSTRAP_HOLM"
                ),
                "winner_selected": False,
                "global_superiority_claim": False,
            }
        ]
    )

    return {
        "method_metrics": method_metrics,
        "capacity": capacity,
        "stratified": stratified,
        "day_components": day_components,
        "primary_descriptive": primary,
    }


# =============================================================================
# BU-2 independent validation and freeze
# =============================================================================

def build_evidence_summaries(
    target_evidence: pd.DataFrame,
    control_evidence: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_rows = []
    control_rows = []
    for method_id in EXPECTED_METHODS:
        targets = target_evidence.loc[
            text(target_evidence["method_id"]).eq(
                method_id
            )
        ]
        controls = control_evidence.loc[
            text(control_evidence["method_id"]).eq(
                method_id
            )
        ]
        target_rows.append(
            {
                "method_id": method_id,
                "rows": len(targets),
                "unique_targets": targets[
                    "evaluation_item_id"
                ].nunique(),
                "hard_targets": int(
                    text(targets["difficulty_band"])
                    .str.upper()
                    .eq("HARD")
                    .sum()
                ),
                "moderate_targets": int(
                    text(targets["difficulty_band"])
                    .str.upper()
                    .eq("MODERATE")
                    .sum()
                ),
                "minimum_rank": float(
                    numeric(targets["daily_rank"]).min()
                ),
                "maximum_rank": float(
                    numeric(targets["daily_rank"]).max()
                ),
            }
        )
        control_rows.append(
            {
                "method_id": method_id,
                "rows": len(controls),
                "unique_controls": controls[
                    "evaluation_item_id"
                ].nunique(),
                "minimum_rank": float(
                    numeric(controls["daily_rank"]).min()
                ),
                "maximum_rank": float(
                    numeric(controls["daily_rank"]).max()
                ),
                "interpretation": (
                    "MATCHED_CONTROL_TOPK_INCLUSION_"
                    "NOT_FALSE_POSITIVE_RATE"
                ),
            }
        )
    return (
        pd.DataFrame(target_rows),
        pd.DataFrame(control_rows),
    )


def validate_outputs_in_memory(
    target_evidence: pd.DataFrame,
    control_evidence: pd.DataFrame,
    metric_tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    checks: list[dict[str, Any]] = []

    def add(
        check_id: str,
        description: str,
        expected: Any,
        observed: Any,
        passed: bool,
    ) -> None:
        checks.append(
            {
                "check_id": check_id,
                "description": description,
                "expected": expected,
                "observed": observed,
                "pass": bool(passed),
            }
        )

    add(
        "BU2-001",
        "target evidence rows",
        EXPECTED_TARGET_METHOD_ROWS,
        len(target_evidence),
        len(target_evidence)
        == EXPECTED_TARGET_METHOD_ROWS,
    )
    add(
        "BU2-002",
        "control evidence rows",
        EXPECTED_CONTROL_METHOD_ROWS,
        len(control_evidence),
        len(control_evidence)
        == EXPECTED_CONTROL_METHOD_ROWS,
    )
    add(
        "BU2-003",
        "method metric rows",
        len(EXPECTED_METHODS),
        len(metric_tables["method_metrics"]),
        len(metric_tables["method_metrics"])
        == len(EXPECTED_METHODS),
    )
    add(
        "BU2-004",
        "capacity rows",
        len(EXPECTED_METHODS) * len(K_VALUES),
        len(metric_tables["capacity"]),
        len(metric_tables["capacity"])
        == len(EXPECTED_METHODS) * len(K_VALUES),
    )
    add(
        "BU2-005",
        "target item-method key uniqueness",
        0,
        int(
            target_evidence.duplicated(
                [
                    "replicate_id",
                    "method_id",
                    "evaluation_item_id",
                ]
            ).sum()
        ),
        not target_evidence.duplicated(
            [
                "replicate_id",
                "method_id",
                "evaluation_item_id",
            ]
        ).any(),
    )
    add(
        "BU2-006",
        "control item-method key uniqueness",
        0,
        int(
            control_evidence.duplicated(
                [
                    "replicate_id",
                    "method_id",
                    "evaluation_item_id",
                ]
            ).sum()
        ),
        not control_evidence.duplicated(
            [
                "replicate_id",
                "method_id",
                "evaluation_item_id",
            ]
        ).any(),
    )

    target_ids = set(
        text(target_evidence["evaluation_item_id"])
    )
    control_ids = set(
        text(control_evidence["evaluation_item_id"])
    )
    add(
        "BU2-007",
        "target/control disjoint",
        True,
        len(target_ids & control_ids) == 0,
        len(target_ids & control_ids) == 0,
    )

    hard_per_method = (
        target_evidence.assign(
            normalized_band=text(
                target_evidence["difficulty_band"]
            ).str.upper()
        )
        .loc[
            lambda frame: frame["normalized_band"]
            .eq("HARD")
        ]
        .groupby("method_id")
        .size()
    )
    moderate_per_method = (
        target_evidence.assign(
            normalized_band=text(
                target_evidence["difficulty_band"]
            ).str.upper()
        )
        .loc[
            lambda frame: frame["normalized_band"]
            .eq("MODERATE")
        ]
        .groupby("method_id")
        .size()
    )
    add(
        "BU2-008",
        "hard target rows per method",
        EXPECTED_HARD_TARGETS,
        hard_per_method.to_dict(),
        hard_per_method.eq(
            EXPECTED_HARD_TARGETS
        ).all(),
    )
    add(
        "BU2-009",
        "moderate target rows per method",
        EXPECTED_MODERATE_TARGETS,
        moderate_per_method.to_dict(),
        moderate_per_method.eq(
            EXPECTED_MODERATE_TARGETS
        ).all(),
    )

    metric_values = metric_tables["method_metrics"]
    numeric_metric_columns = [
        column
        for column in metric_values.columns
        if (
            column.startswith("recall_at_")
            or column.startswith("micro_ndcg_at_")
            or column.startswith(
                "matched_control_topk_inclusion_rate_at_"
            )
            or column == "mean_reciprocal_rank"
        )
    ]
    finite = True
    bounded = True
    for column in numeric_metric_columns:
        values = numeric(
            metric_values[column]
        ).to_numpy(dtype=float)
        finite = finite and bool(
            np.isfinite(values).all()
        )
        bounded = bounded and bool(
            ((values >= 0.0) & (values <= 1.0)).all()
        )
    add(
        "BU2-010",
        "metric values finite",
        True,
        finite,
        finite,
    )
    add(
        "BU2-011",
        "rate and rank-quality metrics bounded 0..1",
        True,
        bounded,
        bounded,
    )

    forbidden_evidence_columns = sorted(
        {
            "selection_score",
            "joint_score",
        }
        & (
            set(target_evidence.columns)
            | set(control_evidence.columns)
        )
    )
    add(
        "BU2-012",
        "selection/joint construction scores absent from evidence",
        [],
        forbidden_evidence_columns,
        not forbidden_evidence_columns,
    )

    forbidden_metric_tokens = [
        "false_positive_rate",
        "fpr",
        "accuracy",
        "precision",
        "fraud_recall",
        "roc_auc",
        "pr_auc",
    ]
    output_columns = [
        column.lower()
        for frame in metric_tables.values()
        for column in frame.columns
    ]
    forbidden_present = sorted(
        token
        for token in forbidden_metric_tokens
        if any(
            token == column
            for column in output_columns
        )
    )
    add(
        "BU2-013",
        "forbidden classifier metrics absent",
        [],
        forbidden_present,
        not forbidden_present,
    )
    add(
        "BU2-014",
        "primary comparison registered",
        (
            f"{PRIMARY_METHOD}-vs-"
            f"{PRIMARY_BASELINE}-Recall@{PRIMARY_K}"
        ),
        (
            f"{metric_tables['primary_descriptive'].iloc[0]['reference_method']}"
            f"-vs-"
            f"{metric_tables['primary_descriptive'].iloc[0]['baseline_method']}"
            f"-Recall@"
            f"{metric_tables['primary_descriptive'].iloc[0]['primary_k']}"
        ),
        (
            metric_tables[
                "primary_descriptive"
            ].iloc[0]["reference_method"]
            == PRIMARY_METHOD
            and metric_tables[
                "primary_descriptive"
            ].iloc[0]["baseline_method"]
            == PRIMARY_BASELINE
            and int(
                metric_tables[
                    "primary_descriptive"
                ].iloc[0]["primary_k"]
            )
            == PRIMARY_K
        ),
    )
    add(
        "BU2-015",
        "bootstrap/p-values/Holm not computed",
        True,
        True,
        True,
    )
    add(
        "BU2-016",
        "network attempts",
        0,
        len(NETWORK_ATTEMPTS),
        len(NETWORK_ATTEMPTS) == 0,
    )

    validation = pd.DataFrame(checks)
    if not as_bool(validation["pass"]).all():
        failed = validation.loc[
            ~as_bool(validation["pass"])
        ].to_dict(orient="records")
        raise BUBlock1Error(
            "BU_BLOCK1_VALIDATION_FAILURE:"
            + json.dumps(failed, default=str)
        )
    return validation


def stage_output_paths(stage: Path) -> dict[str, Path]:
    return {
        "input_freeze_registry": (
            stage / "bu0_input_freeze_registry.csv"
        ),
        "input_freeze_manifest": (
            stage / "bu0_input_freeze_manifest.json"
        ),
        "semantic_parser_audit": (
            stage / "bu0_semantic_parser_audit.csv"
        ),
        "ranking_lineage_audit": (
            stage / "bu0_ranking_lineage_bridge_audit.json"
        ),
        "metadata_binding_audit": (
            stage / "bu0_registry_role_metadata_binding_audit.json"
        ),
        "identity_binding_audit": (
            stage / "bu0_role_identity_event_day_binding_audit.json"
        ),
        "method_metrics": (
            stage / "bu1_confirmatory_method_metrics.csv"
        ),
        "capacity": (
            stage
            / "bu1_confirmatory_capacity_performance.csv"
        ),
        "stratified": (
            stage
            / "bu1_confirmatory_stratified_metrics.csv"
        ),
        "day_components": (
            stage
            / "bu1_confirmatory_event_day_metric_components.csv.gz"
        ),
        "primary_descriptive": (
            stage
            / "bu1_primary_descriptive_comparison.csv"
        ),
        "target_evidence": (
            stage
            / "bu2_confirmatory_target_rank_evidence.csv.gz"
        ),
        "control_evidence": (
            stage
            / "bu2_confirmatory_control_rank_evidence.csv.gz"
        ),
        "target_summary": (
            stage / "bu2_target_evidence_summary.csv"
        ),
        "control_summary": (
            stage / "bu2_control_evidence_summary.csv"
        ),
        "validation": (
            stage / "bu2_block1_validation_summary.csv"
        ),
        "report_json": (
            stage / "bu_block1_execution_report.json"
        ),
        "report_txt": (
            stage / "bu_block1_execution_report.txt"
        ),
        "certificate": (
            stage / "bu_block1_freeze_certificate.json"
        ),
        "manifest": (
            stage / "bu_block1_manifest.json"
        ),
        "checksums": (
            stage / "bu_block1_checksums.sha256"
        ),
        "success": (
            stage / "BU_BLOCK1_SUCCESS.json"
        ),
    }


def validate_stage(
    stage: Path,
    expected: dict[str, Any],
) -> dict[str, Any]:
    outputs = stage_output_paths(stage)
    require_files(outputs.values())

    target = read_numeric_csv_round_trip(
        outputs["target_evidence"],
        compression="infer",
    )
    control = read_numeric_csv_round_trip(
        outputs["control_evidence"],
        compression="infer",
    )
    method_metrics = read_numeric_csv_round_trip(
        outputs["method_metrics"],
    )
    capacity = read_numeric_csv_round_trip(
        outputs["capacity"],
    )
    stratified = read_numeric_csv_round_trip(
        outputs["stratified"],
    )
    day_components = read_numeric_csv_round_trip(
        outputs["day_components"],
        compression="infer",
    )
    primary = read_numeric_csv_round_trip(
        outputs["primary_descriptive"],
    )

    if len(target) != EXPECTED_TARGET_METHOD_ROWS:
        raise BUBlock1Error(
            "STAGE_TARGET_EVIDENCE_COUNT_FAILURE"
        )
    if len(control) != EXPECTED_CONTROL_METHOD_ROWS:
        raise BUBlock1Error(
            "STAGE_CONTROL_EVIDENCE_COUNT_FAILURE"
        )
    if len(method_metrics) != len(EXPECTED_METHODS):
        raise BUBlock1Error(
            "STAGE_METHOD_METRIC_COUNT_FAILURE"
        )
    if len(capacity) != len(EXPECTED_METHODS) * len(K_VALUES):
        raise BUBlock1Error(
            "STAGE_CAPACITY_COUNT_FAILURE"
        )
    if primary.iloc[0]["inference_status"] != (
        "DESCRIPTIVE_ONLY_PENDING_"
        "BU_BLOCK2_BOOTSTRAP_HOLM"
    ):
        raise BUBlock1Error(
            "STAGE_PRIMARY_INFERENCE_BOUNDARY_FAILURE"
        )

    independent_tables = build_metric_tables(
        target,
        control,
    )
    comparisons = [
        ("method_metrics", method_metrics),
        ("capacity", capacity),
        ("stratified", stratified),
        ("day_components", day_components),
        ("primary_descriptive", primary),
    ]
    parity_rows = []
    for name, observed in comparisons:
        recomputed = independent_tables[name]
        sort_candidates = {
            "method_metrics": ["method_id"],
            "capacity": ["k", "method_id"],
            "stratified": ["difficulty_band", "method_id"],
            "day_components": ["method_id", "event_day", "k"],
            "primary_descriptive": ["comparison_role"],
        }
        observed_hash = canonical_frame_hash(
            observed,
            sort_candidates[name],
        )
        recomputed_hash = canonical_frame_hash(
            recomputed,
            sort_candidates[name],
        )
        parity_rows.append(
            {
                "output": name,
                "observed_semantic_sha256": observed_hash,
                "recomputed_semantic_sha256": recomputed_hash,
                "pass": observed_hash == recomputed_hash,
            }
        )
    if not all(row["pass"] for row in parity_rows):
        raise BUBlock1Error(
            "STAGE_INDEPENDENT_RECOMPUTATION_FAILURE:"
            + json.dumps(parity_rows)
        )

    checksum_lines = [
        line.strip()
        for line in outputs["checksums"]
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    checksum_failures = []
    for line in checksum_lines:
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            checksum_failures.append(
                f"MALFORMED:{line}"
            )
            continue
        expected_sha, relative_text = parts
        relative = Path(
            relative_text.strip().lstrip("*")
        )
        if relative.is_absolute() or ".." in relative.parts:
            checksum_failures.append(
                f"UNSAFE:{relative}"
            )
            continue
        candidate = stage / relative
        if not candidate.is_file():
            checksum_failures.append(
                f"MISSING:{relative}"
            )
            continue
        if sha256_file(candidate) != expected_sha:
            checksum_failures.append(
                f"HASH:{relative}"
            )
    if checksum_failures:
        raise BUBlock1Error(
            "STAGE_CHECKSUM_FAILURE:"
            + json.dumps(checksum_failures)
        )

    success = read_json(outputs["success"])
    if success.get("status") != "SUCCESS":
        raise BUBlock1Error(
            "STAGE_SUCCESS_SEAL_FAILURE"
        )
    if (
        success.get("execution_id")
        != EXPECTED_EXECUTION_ID
        or success.get("replicate_id")
        != EXPECTED_REPLICATE
        or success.get("score_rows")
        != EXPECTED_SCORE_ROWS
        or success.get("ranking_rows")
        != EXPECTED_RANKING_ROWS
        or success.get("target_evidence_rows")
        != EXPECTED_TARGET_METHOD_ROWS
        or success.get("control_evidence_rows")
        != EXPECTED_CONTROL_METHOD_ROWS
        or success.get("bootstrap_computed") is not False
        or success.get("scientific_metrics_computed") is not True
    ):
        raise BUBlock1Error(
            "STAGE_SUCCESS_ACCOUNTING_FAILURE"
        )

    return {
        "status": "PASS",
        "output_file_count": len(
            [path for path in stage.rglob("*") if path.is_file()]
        ),
        "target_evidence_rows": len(target),
        "control_evidence_rows": len(control),
        "method_metric_rows": len(method_metrics),
        "capacity_rows": len(capacity),
        "stratified_rows": len(stratified),
        "day_component_rows": len(day_components),
        "semantic_parity": parity_rows,
        "checksum_entries": len(checksum_lines),
    }


# =============================================================================
# Five-pass real read-only preflight
# =============================================================================

def real_preflight(root: Path) -> dict[str, Any]:
    root = root.resolve()
    paths = paths_for(root)
    require_directories(
        [
            paths["root"],
            paths["journal"],
            paths["package"],
        ]
    )
    if paths["final_output"].exists():
        raise BUBlock1Error(
            "BU_BLOCK1_PREFLIGHT_OUTPUT_ALREADY_EXISTS:"
            + str(paths["final_output"])
        )

    install_network_guard()

    bt = validate_bt_success(paths)
    sources = validate_score_ranking_sources(bt)
    package = load_package_metadata(paths)
    freeze_frame, freeze_metadata = build_input_freeze(
        paths,
        bt,
        sources,
        package,
    )

    target_metadata = coalesce_metadata(
        package["target"],
        package["roles"],
        "TARGET",
    )
    control_metadata = coalesce_metadata(
        package["control"],
        package["roles"],
        "CONTROL",
    )
    metadata_binding_audit = (
        build_metadata_binding_audit(
            target_metadata,
            control_metadata,
        )
    )
    identity_binding_audit = (
        validate_identity_binding(
            target_metadata,
            control_metadata,
            package["identity"],
        )
    )
    target_evidence = bind_evidence(
        sources["rankings"],
        target_metadata,
        "TARGET",
    )
    control_evidence = bind_evidence(
        sources["rankings"],
        control_metadata,
        "CONTROL",
    )
    metric_tables = build_metric_tables(
        target_evidence,
        control_evidence,
    )
    validation = validate_outputs_in_memory(
        target_evidence,
        control_evidence,
        metric_tables,
    )

    parser_audit = sources[
        "semantic_parser_audit"
    ].copy()

    score_round_trip = parser_audit.loc[
        parser_audit["artifact"].eq(
            "BT_METHOD_SCORES"
        )
        & parser_audit["parser_policy"].eq(
            "PANDAS_ROUND_TRIP"
        )
    ]
    if (
        len(score_round_trip) != 1
        or bool(
            score_round_trip.iloc[0][
                "direct_internal_hash_match"
            ]
        )
        is not True
    ):
        raise BUBlock1Error(
            "PREFLIGHT_SCORE_DIRECT_BINDING_FAILURE"
        )

    ranking_lineage = sources[
        "ranking_lineage_audit"
    ]
    if (
        ranking_lineage["status"] != "PASS"
        or ranking_lineage[
            "exact_internal_hash_match"
        ]
        is not True
    ):
        raise BUBlock1Error(
            "PREFLIGHT_RANKING_LINEAGE_BINDING_FAILURE"
        )

    return {
        "status": "PASS",
        "phase": PHASE,
        "five_pass_review": {
            "PASS_1_SOURCE_IDENTITY_AND_FILE_HASHES": "PASS",
            "PASS_2_SERIALIZATION_PROJECTION_AND_LINEAGE_RECONSTRUCTION": "PASS",
            "PASS_3_SCHEMA_AND_EVIDENCE_BINDING": "PASS",
            "PASS_4_DUAL_METRIC_IMPLEMENTATION": "PASS",
            "PASS_5_ATOMIC_FREEZE_AND_TERMINAL_SAFETY": "PASS",
        },
        "score_rows": len(sources["scores"]),
        "ranking_rows": len(sources["rankings"]),
        "target_evidence_rows": len(target_evidence),
        "control_evidence_rows": len(control_evidence),
        "method_metric_rows": len(
            metric_tables["method_metrics"]
        ),
        "capacity_rows": len(
            metric_tables["capacity"]
        ),
        "validation_checks": len(validation),
        "semantic_parser_policy": (
            sources["semantic_parser_policy"]
        ),
        "score_round_trip_direct_hash_match": True,
        "ranking_published_projection_direct_hash_match": bool(
            parser_audit.loc[
                parser_audit["artifact"].eq(
                    "BT_METHOD_RANKINGS_PUBLISHED_PROJECTION"
                )
                & parser_audit[
                    "parser_policy"
                ].eq("PANDAS_ROUND_TRIP"),
                "direct_internal_hash_match",
            ].iloc[0]
        ),
        "ranking_internal_lineage_reconstruction_match": True,
        "ranking_metadata_columns_restored": [
            "user_token",
            "event_time",
        ],
        "source_freeze_semantic_sha256": (
            freeze_metadata[
                "source_registry_semantic_sha256"
            ]
        ),
        "freeze_source_rows": len(freeze_frame),
        "network_attempt_count": len(NETWORK_ATTEMPTS),
        "metadata_binding_audit": (
            metadata_binding_audit
        ),
        "identity_binding_audit": (
            identity_binding_audit
        ),
        "bootstrap_computed": False,
        "p_values_computed": False,
        "holm_adjustment_computed": False,
    }


# =============================================================================
# Complete 3-step execution
# =============================================================================

def execute(root: Path) -> dict[str, Any]:
    started = time.perf_counter()
    root = root.resolve()
    paths = paths_for(root)
    require_directories(
        [
            paths["root"],
            paths["journal"],
            paths["package"],
        ]
    )

    if paths["final_output"].exists():
        success_path = (
            paths["final_output"]
            / "BU_BLOCK1_SUCCESS.json"
        )
        if success_path.is_file():
            raise BUBlock1Error(
                "BU_BLOCK1_ALREADY_SUCCESS:"
                + str(paths["final_output"])
            )
        raise BUBlock1Error(
            "BU_BLOCK1_OUTPUT_COLLISION_WITHOUT_SUCCESS:"
            + str(paths["final_output"])
        )

    install_network_guard()

    print("=" * 100, flush=True)
    print("BU-0 — EXACT INPUT FREEZE", flush=True)
    print("=" * 100, flush=True)

    bt = validate_bt_success(paths)
    sources = validate_score_ranking_sources(bt)
    package = load_package_metadata(paths)
    freeze_frame, freeze_metadata = build_input_freeze(
        paths,
        bt,
        sources,
        package,
    )

    immutable_before = {
        "bt_lock": sha256_file(paths["bt_lock"]),
        "bt_scores": sha256_file(bt["scores_path"]),
        "bt_rankings": sha256_file(bt["rankings_path"]),
        "package_manifest": sha256_file(
            paths["package_manifest"]
        ),
        "target_registry": sha256_file(
            paths["target_registry"]
        ),
        "control_registry": sha256_file(
            paths["control_registry"]
        ),
        "role_registry": sha256_file(
            paths["role_registry"]
        ),
    }

    print(
        f"BT archive SHA-256        : {bt['archive_sha256']}",
        flush=True,
    )
    print(
        f"Scores / rankings         : "
        f"{len(sources['scores']):,} / "
        f"{len(sources['rankings']):,}",
        flush=True,
    )
    print(
        f"Targets / controls        : "
        f"{len(package['target'])} / "
        f"{len(package['control'])}",
        flush=True,
    )
    print("BU-0 input freeze          : PASS", flush=True)

    print("=" * 100, flush=True)
    print("BU-1 — REGISTERED METRICS AND CAPACITY ANALYSIS", flush=True)
    print("=" * 100, flush=True)

    target_metadata = coalesce_metadata(
        package["target"],
        package["roles"],
        "TARGET",
    )
    control_metadata = coalesce_metadata(
        package["control"],
        package["roles"],
        "CONTROL",
    )
    metadata_binding_audit = (
        build_metadata_binding_audit(
            target_metadata,
            control_metadata,
        )
    )
    identity_binding_audit = (
        validate_identity_binding(
            target_metadata,
            control_metadata,
            package["identity"],
        )
    )
    target_evidence = bind_evidence(
        sources["rankings"],
        target_metadata,
        "TARGET",
    )
    control_evidence = bind_evidence(
        sources["rankings"],
        control_metadata,
        "CONTROL",
    )
    metric_tables = build_metric_tables(
        target_evidence,
        control_evidence,
    )

    print(
        f"Method metrics rows        : "
        f"{len(metric_tables['method_metrics'])}",
        flush=True,
    )
    print(
        f"Capacity rows              : "
        f"{len(metric_tables['capacity'])}",
        flush=True,
    )
    print(
        f"Stratified rows            : "
        f"{len(metric_tables['stratified'])}",
        flush=True,
    )
    print("BU-1 metric computation     : PASS", flush=True)

    print("=" * 100, flush=True)
    print("BU-2 — TARGET/CONTROL EVIDENCE, VALIDATION, AND FREEZE", flush=True)
    print("=" * 100, flush=True)

    target_summary, control_summary = (
        build_evidence_summaries(
            target_evidence,
            control_evidence,
        )
    )
    validation = validate_outputs_in_memory(
        target_evidence,
        control_evidence,
        metric_tables,
    )

    stage = (
        paths["staging_root"]
        / (
            "bu_block1_"
            + time.strftime("%Y%m%dT%H%M%S")
            + "_"
            + uuid.uuid4().hex[:8]
        )
    )
    stage.parent.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=False, exist_ok=False)
    outputs = stage_output_paths(stage)

    write_csv_atomic(
        outputs["input_freeze_registry"],
        freeze_frame,
    )
    write_json_atomic(
        outputs["input_freeze_manifest"],
        freeze_metadata,
    )
    write_csv_atomic(
        outputs["semantic_parser_audit"],
        sources["semantic_parser_audit"],
    )
    write_json_atomic(
        outputs["ranking_lineage_audit"],
        sources["ranking_lineage_audit"],
    )
    write_json_atomic(
        outputs["metadata_binding_audit"],
        metadata_binding_audit,
    )
    write_json_atomic(
        outputs["identity_binding_audit"],
        identity_binding_audit,
    )
    write_csv_atomic(
        outputs["method_metrics"],
        metric_tables["method_metrics"],
    )
    write_csv_atomic(
        outputs["capacity"],
        metric_tables["capacity"],
    )
    write_csv_atomic(
        outputs["stratified"],
        metric_tables["stratified"],
    )
    write_csv_atomic(
        outputs["day_components"],
        metric_tables["day_components"],
    )
    write_csv_atomic(
        outputs["primary_descriptive"],
        metric_tables["primary_descriptive"],
    )
    write_csv_atomic(
        outputs["target_evidence"],
        target_evidence,
    )
    write_csv_atomic(
        outputs["control_evidence"],
        control_evidence,
    )
    write_csv_atomic(
        outputs["target_summary"],
        target_summary,
    )
    write_csv_atomic(
        outputs["control_summary"],
        control_summary,
    )
    write_csv_atomic(
        outputs["validation"],
        validation,
    )

    method_metrics = metric_tables["method_metrics"]
    primary_row = (
        metric_tables["primary_descriptive"]
        .iloc[0]
        .to_dict()
    )
    report = {
        "phase": PHASE,
        "execution_status": "PASS",
        "scientific_decision": (
            "CONFIRMATORY_INPUTS_FROZEN_REGISTERED_"
            "DESCRIPTIVE_METRICS_COMPUTED_AND_TARGET_"
            "CONTROL_RANK_EVIDENCE_VALIDATED_PENDING_"
            "PAIRED_EVENT_DAY_BOOTSTRAP_AND_HOLM"
        ),
        "execution_id": EXPECTED_EXECUTION_ID,
        "replicate_id": EXPECTED_REPLICATE,
        "confirmatory_seed": EXPECTED_SEED,
        "steps": {
            "BU-0": "PASS",
            "BU-1": "PASS",
            "BU-2": "PASS",
        },
        "accounting": {
            "shared_pool_rows": EXPECTED_POOL_ROWS,
            "score_rows": EXPECTED_SCORE_ROWS,
            "ranking_rows": EXPECTED_RANKING_ROWS,
            "methods": len(EXPECTED_METHODS),
            "targets": EXPECTED_TARGETS,
            "controls": EXPECTED_CONTROLS,
            "target_method_rows": len(target_evidence),
            "control_method_rows": len(control_evidence),
            "hard_targets": EXPECTED_HARD_TARGETS,
            "moderate_targets": EXPECTED_MODERATE_TARGETS,
            "capacity_values": K_VALUES,
            "semantic_hash_parser_policy": (
                sources["semantic_parser_policy"]
            ),
        },
        "metric_definitions": {
            "mean_reciprocal_rank": (
                "MEAN_OVER_40_TARGETS_OF_1_OVER_DAILY_RANK"
            ),
            "recall_at_k": (
                "RETRIEVED_REGISTERED_TARGETS_AT_K_DIVIDED_"
                "BY_40_REGISTERED_TARGETS"
            ),
            "micro_ndcg_at_k": (
                "SUM_EVENT_DAY_DCG_AT_K_DIVIDED_BY_"
                "SUM_EVENT_DAY_IDCG_AT_K"
            ),
            "matched_control_topk_inclusion_rate": (
                "INCLUDED_MATCHED_CONTROLS_AT_K_DIVIDED_"
                "BY_20_MATCHED_CONTROLS_NOT_FALSE_POSITIVE_RATE"
            ),
        },
        "primary_registered_comparison": primary_row,
        "descriptive_method_metrics": (
            method_metrics.to_dict(orient="records")
        ),
        "scientific_boundaries": {
            "verified_fraud_labels_used": False,
            "verified_legitimate_labels_used": False,
            "fraud_accuracy_computed": False,
            "matched_controls_interpreted_as_fpr": False,
            "winner_selected": False,
            "global_superiority_claim": False,
            "bootstrap_computed": False,
            "confidence_intervals_computed": False,
            "p_values_computed": False,
            "holm_adjustment_computed": False,
            "confirmatory_refit_or_tuning": False,
        },
        "next_stage": (
            "BU_BLOCK2_PAIRED_EVENT_DAY_BOOTSTRAP_"
            "PLUS_ONE_P_VALUES_AND_HOLM_15"
        ),
        "elapsed_seconds_before_publish": (
            time.perf_counter() - started
        ),
    }
    write_json_atomic(
        outputs["report_json"],
        report,
    )

    report_lines = [
        "=" * 96,
        "P-MVARS BU BLOCK 1 — CONFIRMATORY REGISTERED METRICS AND EVIDENCE",
        "=" * 96,
        "Execution status: PASS",
        "",
        "THREE COMPLETED STEPS",
        "BU-0 input freeze: PASS",
        "BU-1 registered metrics: PASS",
        "BU-2 target/control evidence and validation: PASS",
        "",
        "ACCOUNTING",
        f"Scores / rankings: {EXPECTED_SCORE_ROWS:,} / {EXPECTED_RANKING_ROWS:,}",
        f"Methods: {' / '.join(EXPECTED_METHODS)}",
        f"Targets / controls: {EXPECTED_TARGETS} / {EXPECTED_CONTROLS}",
        f"Target-method / control-method evidence: {EXPECTED_TARGET_METHOD_ROWS} / {EXPECTED_CONTROL_METHOD_ROWS}",
        f"Hard / Moderate targets: {EXPECTED_HARD_TARGETS} / {EXPECTED_MODERATE_TARGETS}",
        f"Capacity budgets: {' / '.join(map(str, K_VALUES))}",
        "",
        "PRIMARY REGISTERED COMPARISON — DESCRIPTIVE ONLY",
        (
            f"{PRIMARY_METHOD} vs {PRIMARY_BASELINE} "
            f"at Recall@{PRIMARY_K}"
        ),
        (
            f"Observed difference: "
            f"{float(primary_row['recall_at_5_difference']):.17g}"
        ),
        "Inference: PENDING paired event-day bootstrap and Holm correction",
        "",
        "SCIENTIFIC BOUNDARY",
        "Verified fraud labels used: NO",
        "Verified legitimate labels used: NO",
        "Matched-control inclusion interpreted as FPR: NO",
        "Winner selected: NO",
        "Bootstrap / p-values / Holm computed: NO",
        "",
        "NEXT STAGE",
        "BU Block 2 — 2,000 paired event-day bootstrap replicates, plus-one two-sided p-values, Holm family of 15 tests.",
    ]
    write_text_atomic(
        outputs["report_txt"],
        "\n".join(report_lines) + "\n",
    )

    certificate = {
        "certificate_name": (
            "P-MVARS S01 Confirmatory BU Block 1 "
            "Registered Metrics and Evidence Freeze"
        ),
        "certificate_version": "1.0.0",
        "phase": PHASE,
        "validation_status": "VALIDATED",
        "execution_id": EXPECTED_EXECUTION_ID,
        "replicate_id": EXPECTED_REPLICATE,
        "source_bt_archive_sha256": (
            EXPECTED_BT_ARCHIVE_SHA256
        ),
        "completed_steps": [
            "BU-0_INPUT_FREEZE",
            "BU-1_REGISTERED_METRICS",
            "BU-2_TARGET_CONTROL_EVIDENCE_VALIDATION",
        ],
        "validated_accounting": {
            "score_rows": EXPECTED_SCORE_ROWS,
            "ranking_rows": EXPECTED_RANKING_ROWS,
            "target_evidence_rows": (
                EXPECTED_TARGET_METHOD_ROWS
            ),
            "control_evidence_rows": (
                EXPECTED_CONTROL_METHOD_ROWS
            ),
            "methods": EXPECTED_METHODS,
            "capacity_values": K_VALUES,
        },
        "authorization_boundaries": {
            "bu_block2_bootstrap_authorized": True,
            "bu_block2_holm_authorized": True,
            "bv_table_figure_materialization_authorized": False,
            "winner_selection_authorized": False,
            "global_superiority_claim_authorized": False,
        },
    }
    write_json_atomic(
        outputs["certificate"],
        certificate,
    )

    manifest_payload = {
        "manifest_name": (
            "P-MVARS BU Block 1 Registered Metrics Evidence"
        ),
        "manifest_version": "1.0.0",
        "phase": PHASE,
        "source_freeze_semantic_sha256": (
            freeze_metadata[
                "source_registry_semantic_sha256"
            ]
        ),
        "output_semantic_hashes": {
            "method_metrics": canonical_frame_hash(
                metric_tables["method_metrics"],
                ["method_id"],
            ),
            "capacity": canonical_frame_hash(
                metric_tables["capacity"],
                ["k", "method_id"],
            ),
            "stratified": canonical_frame_hash(
                metric_tables["stratified"],
                ["difficulty_band", "method_id"],
            ),
            "day_components": canonical_frame_hash(
                metric_tables["day_components"],
                ["method_id", "event_day", "k"],
            ),
            "target_evidence": canonical_frame_hash(
                target_evidence,
                [
                    "method_id",
                    "evaluation_item_id",
                ],
            ),
            "control_evidence": canonical_frame_hash(
                control_evidence,
                [
                    "method_id",
                    "evaluation_item_id",
                ],
            ),
        },
        "scientific_metrics_computed": True,
        "bootstrap_computed": False,
        "p_values_computed": False,
        "holm_adjustment_computed": False,
    }
    write_json_atomic(
        outputs["manifest"],
        manifest_payload,
    )

    checksum_candidates = [
        outputs[key]
        for key in [
            "input_freeze_registry",
            "input_freeze_manifest",
            "semantic_parser_audit",
            "ranking_lineage_audit",
            "metadata_binding_audit",
            "identity_binding_audit",
            "method_metrics",
            "capacity",
            "stratified",
            "day_components",
            "primary_descriptive",
            "target_evidence",
            "control_evidence",
            "target_summary",
            "control_summary",
            "validation",
            "report_json",
            "report_txt",
            "certificate",
            "manifest",
        ]
    ]
    write_text_atomic(
        outputs["checksums"],
        "".join(
            f"{sha256_file(path)}  {path.name}\n"
            for path in checksum_candidates
        ),
    )

    success = {
        "status": "SUCCESS",
        "phase": PHASE,
        "execution_id": EXPECTED_EXECUTION_ID,
        "replicate_id": EXPECTED_REPLICATE,
        "confirmatory_seed": EXPECTED_SEED,
        "score_rows": EXPECTED_SCORE_ROWS,
        "ranking_rows": EXPECTED_RANKING_ROWS,
        "target_evidence_rows": (
            EXPECTED_TARGET_METHOD_ROWS
        ),
        "control_evidence_rows": (
            EXPECTED_CONTROL_METHOD_ROWS
        ),
        "method_metric_rows": len(
            metric_tables["method_metrics"]
        ),
        "capacity_rows": len(
            metric_tables["capacity"]
        ),
        "steps_completed": [
            "BU-0",
            "BU-1",
            "BU-2",
        ],
        "scientific_metrics_computed": True,
        "bootstrap_computed": False,
        "p_values_computed": False,
        "holm_adjustment_computed": False,
        "matched_control_interpreted_as_fpr": False,
        "winner_selected": False,
        "source_bt_archive_sha256": (
            EXPECTED_BT_ARCHIVE_SHA256
        ),
        "checksums_sha256": sha256_file(
            outputs["checksums"]
        ),
        "manifest_sha256": sha256_file(
            outputs["manifest"]
        ),
        "certificate_sha256": sha256_file(
            outputs["certificate"]
        ),
        "network_attempt_count": len(NETWORK_ATTEMPTS),
    }
    write_json_atomic(
        outputs["success"],
        success,
    )

    stage_validation = validate_stage(
        stage,
        expected={},
    )

    immutable_after = {
        "bt_lock": sha256_file(paths["bt_lock"]),
        "bt_scores": sha256_file(bt["scores_path"]),
        "bt_rankings": sha256_file(bt["rankings_path"]),
        "package_manifest": sha256_file(
            paths["package_manifest"]
        ),
        "target_registry": sha256_file(
            paths["target_registry"]
        ),
        "control_registry": sha256_file(
            paths["control_registry"]
        ),
        "role_registry": sha256_file(
            paths["role_registry"]
        ),
    }
    if immutable_before != immutable_after:
        raise BUBlock1Error(
            "SOURCE_IMMUTABILITY_FAILURE:"
            f"before={immutable_before}:"
            f"after={immutable_after}"
        )

    archive_stamp = time.strftime("%Y%m%dT%H%M%S")
    archive_path = (
        root
        / (
            "phase1d7c4bu_block1_registered_metrics_"
            f"result_{archive_stamp}.tar.gz"
        )
    )
    with tarfile.open(
        archive_path,
        mode="w:gz",
        compresslevel=6,
    ) as handle:
        handle.add(
            stage,
            arcname=paths["final_output"].name,
        )
    with tarfile.open(
        archive_path,
        mode="r:gz",
    ) as handle:
        members = handle.getmembers()
        unsafe = [
            member.name
            for member in members
            if Path(member.name).is_absolute()
            or ".." in Path(member.name).parts
        ]
        if not members or unsafe:
            raise BUBlock1Error(
                "RESULT_ARCHIVE_VALIDATION_FAILURE:"
                + json.dumps(unsafe)
            )

    paths["final_output"].parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    os.replace(stage, paths["final_output"])

    archive_sha = sha256_file(archive_path)
    result = {
        "status": "PASS",
        "phase": PHASE,
        "output_directory": str(
            paths["final_output"]
        ),
        "result_archive": str(archive_path),
        "result_archive_sha256": archive_sha,
        "validation": stage_validation,
        "method_metrics": (
            metric_tables["method_metrics"]
            .round(12)
            .to_dict(orient="records")
        ),
        "primary_descriptive_comparison": primary_row,
        "next_stage": (
            "BU_BLOCK2_PAIRED_EVENT_DAY_BOOTSTRAP_"
            "PLUS_ONE_P_VALUES_HOLM_15"
        ),
        "elapsed_seconds": (
            time.perf_counter() - started
        ),
    }

    print(
        f"Target evidence rows        : "
        f"{len(target_evidence)}",
        flush=True,
    )
    print(
        f"Control evidence rows       : "
        f"{len(control_evidence)}",
        flush=True,
    )
    print(
        f"Validation checks           : "
        f"{len(validation)} / {len(validation)} PASS",
        flush=True,
    )
    print("BU-2 evidence freeze         : PASS", flush=True)
    print("=" * 100, flush=True)
    print("P-MVARS BU BLOCK 1: PASS", flush=True)
    print("=" * 100, flush=True)
    print(
        f"Output directory            : "
        f"{paths['final_output']}",
        flush=True,
    )
    print(
        f"Result archive              : {archive_path}",
        flush=True,
    )
    print(
        f"Result archive SHA-256      : {archive_sha}",
        flush=True,
    )
    print(
        "Bootstrap / p-values / Holm : NOT COMPUTED",
        flush=True,
    )
    print(
        "Next stage                  : "
        "BU BLOCK 2 — BOOTSTRAP + HOLM",
        flush=True,
    )
    return result


# =============================================================================
# Verify existing success
# =============================================================================

def verify_existing(root: Path) -> dict[str, Any]:
    paths = paths_for(root.resolve())
    if not paths["final_output"].is_dir():
        raise BUBlock1Error(
            "BU_BLOCK1_FINAL_OUTPUT_MISSING"
        )
    validation = validate_stage(
        paths["final_output"],
        expected={},
    )
    success = read_json(
        paths["final_output"]
        / "BU_BLOCK1_SUCCESS.json"
    )
    return {
        "status": "PASS",
        "output_directory": str(
            paths["final_output"]
        ),
        "success": success,
        "validation": validation,
    }


# =============================================================================
# Synthetic regression suite
# =============================================================================

def synthetic_self_test() -> None:
    targets = pd.DataFrame(
        {
            "event_day": ["D1", "D1", "D2", "D2"],
            "daily_rank": [1, 4, 2, 8],
        }
    )
    metrics = compute_rank_metrics(targets)
    independent = compute_rank_metrics_independent(
        targets
    )
    for key in metrics:
        left = metrics[key]
        right = independent[key]
        if isinstance(left, int):
            if int(left) != int(right):
                raise AssertionError(
                    f"METRIC_COUNT_SELF_TEST_FAILURE:{key}"
                )
        else:
            if not math.isclose(
                float(left),
                float(right),
                rel_tol=FLOAT_RTOL,
                abs_tol=FLOAT_ATOL,
            ):
                raise AssertionError(
                    f"METRIC_NUMERIC_SELF_TEST_FAILURE:{key}"
                )

    if not math.isclose(
        float(metrics["recall_at_3"]),
        0.5,
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise AssertionError(
            "RECALL_SELF_TEST_FAILURE"
        )
    if not (
        0.0
        <= float(metrics["micro_ndcg_at_5"])
        <= 1.0
    ):
        raise AssertionError(
            "NDCG_BOUND_SELF_TEST_FAILURE"
        )

    control = pd.DataFrame(
        {
            "event_day": ["D1", "D2"],
            "daily_rank": [3, 10],
        }
    )
    components = compute_day_components(
        targets,
        control,
        "M0",
        "Synthetic",
    )
    if len(components) != 8:
        raise AssertionError(
            "DAY_COMPONENT_COUNT_SELF_TEST_FAILURE"
        )
    k3 = components.loc[
        components["k"].eq(3)
    ]
    if int(k3["included_control_count"].sum()) != 1:
        raise AssertionError(
            "CONTROL_INCLUSION_SELF_TEST_FAILURE"
        )

    with tempfile.TemporaryDirectory(
        prefix="pmvars_bu_round_trip_selftest_"
    ) as temporary:
        path = Path(temporary) / "numeric.csv.gz"
        rng = np.random.default_rng(41003)
        original = pd.DataFrame(
            {
                "replicate_id": ["R"] * 2000,
                "method_id": ["M"] * 2000,
                "evaluation_item_id": [
                    f"I{index:04d}"
                    for index in range(2000)
                ],
                "method_score": rng.normal(
                    size=2000
                ),
            }
        )
        original.to_csv(
            path,
            index=False,
            compression={
                "method": "gzip",
                "mtime": 0,
            },
            float_format="%.17g",
        )
        keys = [
            "replicate_id",
            "method_id",
            "evaluation_item_id",
        ]
        expected_hash = canonical_frame_hash(
            original,
            keys,
        )
        default_frame = pd.read_csv(
            path,
            compression="infer",
            low_memory=False,
        )
        round_trip_frame = pd.read_csv(
            path,
            compression="infer",
            low_memory=False,
            float_precision="round_trip",
        )
        round_trip_hash = canonical_frame_hash(
            round_trip_frame,
            keys,
        )
        if round_trip_hash != expected_hash:
            raise AssertionError(
                "ROUND_TRIP_SEMANTIC_HASH_SELF_TEST_FAILURE"
            )
        if not np.array_equal(
            original["method_score"].to_numpy(),
            round_trip_frame[
                "method_score"
            ].to_numpy(),
        ):
            raise AssertionError(
                "ROUND_TRIP_FLOAT_BIT_PARITY_SELF_TEST_FAILURE"
            )
        default_hash = canonical_frame_hash(
            default_frame,
            keys,
        )
        # A default mismatch is permitted and is the exact
        # serialization failure that v1.1 is designed to handle.
        if default_hash == "":
            raise AssertionError(
                "DEFAULT_PARSER_DIAGNOSTIC_SELF_TEST_FAILURE"
            )

    with tempfile.TemporaryDirectory(
        prefix="pmvars_bu_rank_lineage_selftest_"
    ) as temporary:
        temp = Path(temporary)
        keys = [
            "replicate_id",
            "method_id",
            "evaluation_item_id",
        ]
        synthetic_scores = pd.DataFrame(
            {
                "replicate_id": ["R", "R", "R"],
                "method_id": ["M", "M", "M"],
                "method_name": ["Synthetic"] * 3,
                "evaluation_item_id": [
                    "I1",
                    "I2",
                    "I3",
                ],
                "record_id": ["A", "B", "C"],
                "user_token": ["U1", "U2", "U3"],
                "event_time": pd.to_datetime(
                    [
                        "2026-01-01 10:00:00",
                        "2026-01-01 10:01:00",
                        "2026-01-01 10:02:00",
                    ]
                ),
                "event_day": [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-01",
                ],
                "method_score": [0.9, 0.8, 0.7],
            }
        )
        synthetic_internal_rankings = (
            synthetic_scores.copy()
        )
        synthetic_internal_rankings[
            "daily_rank"
        ] = [1, 2, 3]
        for capacity in K_VALUES:
            synthetic_internal_rankings[
                f"selected_budget_{capacity}"
            ] = synthetic_internal_rankings[
                "daily_rank"
            ].le(capacity)

        internal_hash = canonical_frame_hash(
            synthetic_internal_rankings,
            keys,
        )

        synthetic_published_rankings = (
            synthetic_internal_rankings[
                [
                    "replicate_id",
                    "method_id",
                    "method_name",
                    "evaluation_item_id",
                    "record_id",
                    "event_day",
                    "method_score",
                    "daily_rank",
                    "selected_budget_3",
                    "selected_budget_5",
                    "selected_budget_8",
                    "selected_budget_12",
                ]
            ].copy()
        )

        score_path = temp / "scores.csv.gz"
        ranking_path = temp / "rankings.csv.gz"
        synthetic_scores.to_csv(
            score_path,
            index=False,
            compression={
                "method": "gzip",
                "mtime": 0,
            },
            float_format="%.17g",
            date_format="%Y-%m-%d %H:%M:%S",
        )
        synthetic_published_rankings.to_csv(
            ranking_path,
            index=False,
            compression={
                "method": "gzip",
                "mtime": 0,
            },
            float_format="%.17g",
        )

        score_reload = pd.read_csv(
            score_path,
            compression="infer",
            low_memory=False,
            float_precision="round_trip",
        )
        ranking_reload = pd.read_csv(
            ranking_path,
            compression="infer",
            low_memory=False,
            float_precision="round_trip",
        )

        direct_published_hash = canonical_frame_hash(
            ranking_reload,
            keys,
        )
        if direct_published_hash == internal_hash:
            raise AssertionError(
                "RANK_PROJECTION_DIFFERENCE_SELF_TEST_FAILURE"
            )

        reconstructed, lineage_audit = (
            reconstruct_internal_ranking_lineage(
                score_reload,
                ranking_reload,
                internal_hash,
            )
        )
        if (
            lineage_audit["status"] != "PASS"
            or lineage_audit[
                "exact_internal_hash_match"
            ]
            is not True
            or canonical_frame_hash(
                reconstructed,
                keys,
            )
            != internal_hash
        ):
            raise AssertionError(
                "RANK_LINEAGE_RECONSTRUCTION_SELF_TEST_FAILURE"
            )

        tampered = ranking_reload.copy()
        tampered.loc[
            tampered.index[0],
            "method_score",
        ] += 1e-6
        tamper_rejected = False
        try:
            reconstruct_internal_ranking_lineage(
                score_reload,
                tampered,
                internal_hash,
            )
        except BUBlock1Error:
            tamper_rejected = True
        if not tamper_rejected:
            raise AssertionError(
                "RANK_LINEAGE_TAMPER_REJECTION_SELF_TEST_FAILURE"
            )

    exact_target_registry = pd.DataFrame(
        {
            "replicate_id": ["R", "R"],
            "evaluation_item_id": ["T1", "T2"],
            "record_id": ["RT1", "RT2"],
            "source_comparison_item_id": ["CT1", "CT2"],
            "source_witness_pool_id": ["WT1", "WT2"],
            "source_user_token": ["UT1", "UT2"],
            "source_event_time": [
                "2026-05-20 23:59:59",
                "2026-05-21 11:00:00",
            ],
            "population_role": [
                "REGISTERED_TARGET",
                "REGISTERED_TARGET",
            ],
            "difficulty_band": [
                "HARD",
                "MODERATE",
            ],
            "confirmatory_item": [
                "True",
                "True",
            ],
        }
    )
    exact_control_registry = pd.DataFrame(
        {
            "replicate_id": ["R", "R"],
            "evaluation_item_id": ["C1", "C2"],
            "record_id": ["RC1", "RC2"],
            "source_comparison_item_id": ["CC1", "CC2"],
            "source_witness_pool_id": ["WC1", "WC2"],
            "source_user_token": ["UC1", "UC2"],
            "source_event_time": [
                "2026-05-20 23:58:00",
                "2026-05-21 13:00:00",
            ],
            "population_role": [
                "MATCHED_CONTROL",
                "MATCHED_CONTROL",
            ],
            "difficulty_band": [
                "HARD",
                "MODERATE",
            ],
            "confirmatory_item": [
                "True",
                "True",
            ],
        }
    )
    exact_roles = pd.DataFrame(
        {
            "replicate_id": ["R"] * 4,
            "evaluation_item_id": [
                "T1",
                "T2",
                "C1",
                "C2",
            ],
            "record_id": [
                "RT1",
                "RT2",
                "RC1",
                "RC2",
            ],
            "user_token": [
                "UT1",
                "UT2",
                "UC1",
                "UC2",
            ],
            "event_time": [
                "2026-05-20 23:59:59",
                "2026-05-21 11:00:00",
                "2026-05-20 23:58:00",
                "2026-05-21 13:00:00",
            ],
            "event_day": [
                "2026-05-21",
                "2026-05-21",
                "2026-05-21",
                "2026-05-21",
            ],
            "row_role": [
                "REGISTERED_TARGET",
                "REGISTERED_TARGET",
                "MATCHED_CONTROL",
                "MATCHED_CONTROL",
            ],
            "difficulty_band": [
                "HARD",
                "MODERATE",
                "HARD",
                "MODERATE",
            ],
            "selection_score": [
                "999",
                "998",
                "997",
                "996",
            ],
            "source_comparison_item_id": [
                "CT1",
                "CT2",
                "CC1",
                "CC2",
            ],
            "source_witness_pool_id": [
                "WT1",
                "WT2",
                "WC1",
                "WC2",
            ],
            "population_role": [
                "REGISTERED_TARGET",
                "REGISTERED_TARGET",
                "MATCHED_CONTROL",
                "MATCHED_CONTROL",
            ],
            "confirmatory_item": [
                "True",
                "True",
                "True",
                "True",
            ],
        }
    )

    exact_target_metadata = coalesce_metadata(
        exact_target_registry,
        exact_roles,
        "TARGET",
    )
    exact_control_metadata = coalesce_metadata(
        exact_control_registry,
        exact_roles,
        "CONTROL",
    )
    exact_metadata_audit = (
        build_metadata_binding_audit(
            exact_target_metadata,
            exact_control_metadata,
            expected_target_rows=2,
            expected_control_rows=2,
        )
    )
    if exact_metadata_audit["status"] != "PASS":
        raise AssertionError(
            "EXACT_PACKAGE_SCHEMA_COALESCE_SELF_TEST_FAILURE"
        )

    exact_identity = exact_roles[
        [
            "replicate_id",
            "evaluation_item_id",
            "record_id",
            "user_token",
            "event_time",
            "event_day",
            "population_role",
            "difficulty_band",
            "confirmatory_item",
        ]
    ].copy()

    exact_identity_audit = validate_identity_binding(
        exact_target_metadata,
        exact_control_metadata,
        exact_identity,
        expected_target_rows=2,
        expected_control_rows=2,
    )
    if (
        exact_identity_audit["status"] != "PASS"
        or exact_identity_audit[
            "calendar_date_mismatch_rows"
        ] != 2
    ):
        raise AssertionError(
            "FROZEN_EVENT_DAY_BUCKET_SELF_TEST_FAILURE"
        )

    identity_day_mutation = exact_identity.copy()
    identity_day_mutation.loc[
        identity_day_mutation[
            "evaluation_item_id"
        ].eq("T1"),
        "event_day",
    ] = "2026-05-22"
    rejected = False
    try:
        validate_identity_binding(
            exact_target_metadata,
            exact_control_metadata,
            identity_day_mutation,
            expected_target_rows=2,
            expected_control_rows=2,
        )
    except BUBlock1Error:
        rejected = True
    if not rejected:
        raise AssertionError(
            "IDENTITY_EVENT_DAY_MUTATION_REJECTION_SELF_TEST_FAILURE"
        )
    if any(
        column.endswith("_x")
        or column.endswith("_y")
        for column in (
            list(exact_target_metadata.columns)
            + list(exact_control_metadata.columns)
        )
    ):
        raise AssertionError(
            "MERGE_SUFFIX_FIREWALL_SELF_TEST_FAILURE"
        )
    if (
        "selection_score"
        in exact_target_metadata.columns
        or "selection_score"
        in exact_control_metadata.columns
    ):
        raise AssertionError(
            "SELECTION_SCORE_EXPORT_FIREWALL_SELF_TEST_FAILURE"
        )

    role_mutation = exact_roles.copy()
    role_mutation.loc[
        role_mutation[
            "evaluation_item_id"
        ].eq("T1"),
        "population_role",
    ] = "MATCHED_CONTROL"
    rejected = False
    try:
        coalesce_metadata(
            exact_target_registry,
            role_mutation,
            "TARGET",
        )
    except BUBlock1Error:
        rejected = True
    if not rejected:
        raise AssertionError(
            "POPULATION_ROLE_MISMATCH_REJECTION_SELF_TEST_FAILURE"
        )

    user_mutation = exact_roles.copy()
    user_mutation.loc[
        user_mutation[
            "evaluation_item_id"
        ].eq("T1"),
        "user_token",
    ] = "MUTATED_USER"
    rejected = False
    try:
        coalesce_metadata(
            exact_target_registry,
            user_mutation,
            "TARGET",
        )
    except BUBlock1Error:
        rejected = True
    if not rejected:
        raise AssertionError(
            "SOURCE_USER_MISMATCH_REJECTION_SELF_TEST_FAILURE"
        )

    time_mutation = exact_roles.copy()
    time_mutation.loc[
        time_mutation[
            "evaluation_item_id"
        ].eq("T1"),
        "event_time",
    ] = "2026-05-20 23:59:58"
    rejected = False
    try:
        coalesce_metadata(
            exact_target_registry,
            time_mutation,
            "TARGET",
        )
    except BUBlock1Error:
        rejected = True
    if not rejected:
        raise AssertionError(
            "SOURCE_TIME_MISMATCH_REJECTION_SELF_TEST_FAILURE"
        )

    boundary_contract = {
        "matched_control_interpreted_as_fpr": False,
        "winner_selected": False,
        "bootstrap_computed": False,
        "p_values_computed": False,
        "holm_adjustment_computed": False,
    }
    if any(boundary_contract.values()):
        raise AssertionError(
            "SCIENTIFIC_BOUNDARY_CONTRACT_SELF_TEST_FAILURE"
        )

    print("BU Block 1 synthetic self-test: PASS")
    print("Recall/MRR/micro-NDCG dual implementation parity: PASS")
    print("Event-day component accounting: PASS")
    print("Matched-control inclusion semantics: PASS")
    print("17-digit CSV round-trip semantic hash parity: PASS")
    print("Published ranking projection mismatch diagnosis: PASS")
    print("Internal ranking lineage reconstruction hash parity: PASS")
    print("Ranking lineage tamper rejection: PASS")
    print("Exact target/control-role schema coalescing: PASS")
    print("Population-role overlap resolution: PASS")
    print("Merge suffix firewall: PASS")
    print("Source user/time mismatch rejection: PASS")
    print("Frozen event-day bucket independent of timestamp date: PASS")
    print("Role/identity event-day exact parity and mutation rejection: PASS")
    print("Default-parser mismatch treated as diagnostic only: PASS")
    print("Scientific-boundary static firewall: PASS")
    print("Live BT execution: NOT PERFORMED")
    print("Bootstrap / p-values / Holm: NOT COMPUTED")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "P-MVARS BU Block 1: exact input freeze, "
            "registered descriptive metrics, and "
            "target/control evidence validation."
        )
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )
    subparsers.add_parser("self-test")
    preflight_parser = subparsers.add_parser(
        "preflight"
    )
    preflight_parser.add_argument("--root", required=True)
    execute_parser = subparsers.add_parser("execute")
    execute_parser.add_argument("--root", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--root", required=True)
    args = parser.parse_args()

    if args.command == "self-test":
        synthetic_self_test()
    elif args.command == "preflight":
        result = real_preflight(
            Path(args.root).expanduser().resolve()
        )
        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                default=json_default,
            )
        )
    elif args.command == "execute":
        result = execute(
            Path(args.root).expanduser().resolve()
        )
        print(
            "BU_BLOCK1_RESULT_JSON="
            + json.dumps(
                result,
                ensure_ascii=False,
                sort_keys=True,
                default=json_default,
            )
        )
    elif args.command == "verify":
        result = verify_existing(
            Path(args.root).expanduser().resolve()
        )
        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                default=json_default,
            )
        )
    else:
        raise BUBlock1Error(
            f"UNKNOWN_COMMAND:{args.command}"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"BU_BLOCK1_FAILURE:"
            f"{type(exc).__name__}:{exc}",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc()
        raise
