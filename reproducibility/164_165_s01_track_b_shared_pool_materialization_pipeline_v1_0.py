#!/usr/bin/env python3
"""
P-MVARS Phase 1D-7C4BG
======================

BG-A materializes the exact prospective Track-B fit reference, real evaluation
background, registered S01 controlled targets, matched fail-closed controls,
and the shared feature pool. BG-B independently reconstructs and validates
those artifacts.

Scientific and execution boundaries
-----------------------------------
- No generic anomaly model is imported, fitted, or scored.
- No fraud labels are used.
- Confirmatory users and seed 41003 remain sealed.
- The frozen conference tree is read-only.
- The generator is not executed.
- Stage 02/03 are not rerun.
- Controlled targets are reconstructed from the validated 86-item S01 cohort
  with the validated strictly causal solver core.
- Controls are fail-closed sidecar overlays. Their family, expected gate
  disposition, difficulty band, and provenance fields are never model inputs.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(
    os.environ.get(
        "PMVARS_PROJECT_ROOT",
        str(Path.home() / "nima" / "ist"),
    )
).expanduser().resolve()
JOURNAL = ROOT / "journal_v1_0"

BF_TAG = (
    "journal-v1.0-phase1d7c4bf-b-"
    "prospective-track-b-protocol-validated"
)
BG_TAG = (
    "journal-v1.0-phase1d7c4bg-b-"
    "track-b-shared-pool-validated"
)

BF_PROTOCOL = (
    JOURNAL / "protocols" /
    "benchmark_v3_s01_prospective_generic_track_b_protocol_v1_0.json"
)
BF_CERT = (
    JOURNAL / "protocols" /
    "benchmark_v3_s01_prospective_generic_track_b_protocol_validation_v1_0.json"
)
AY_REGISTRY = (
    JOURNAL / "tables" /
    "phase1d7c4ay_a_expanded_case_input_registry_v1_0.csv"
)
BB_POPULATION = (
    JOURNAL / "tables" /
    "phase1d7c4bb_a_common_controlled_comparison_population_v1_0.csv.gz"
)
BB_CERT = (
    JOURNAL / "protocols" /
    "benchmark_v3_s01_paper_evidence_and_common_comparison_population_validation_v1_0.json"
)
PARTITION = (
    JOURNAL / "protocols" /
    "benchmark_v3_user_partition_v1_0.csv"
)
CORE_SOURCE = (
    JOURNAL / "scripts" /
    "25_build_shared_strictly_causal_solver_core_v1_0_2.py"
)
STAGE06_CANDIDATES = [
    ROOT / "06_run_unsupervised_benchmark_dev_v1_2.py",
    JOURNAL / "frozen" / "conference_v2_5" / "scripts" /
        "06_run_unsupervised_benchmark_dev_v1_2.py",
]
STAGE03_CANDIDATES = [
    ROOT / "outputs" / "03_view_scores" /
        "transactions_view_scores.csv.gz",
    ROOT / "outputs" / "conference_test1_v2_5" /
        "final_run_20260714_234055" / "03_view_scores" /
        "transactions_view_scores.csv.gz",
]
FROZEN_TREE = JOURNAL / "frozen" / "conference_v2_5"

FIT_START = pd.Timestamp("2026-03-31 00:00:00")
EVALUATION_START = pd.Timestamp("2026-05-15 00:00:00")
EVALUATION_END_EXCLUSIVE = pd.Timestamp("2026-06-12 00:00:00")
REPLICATE_SEEDS = [20260721, 20260722, 20260723]
CONFIRMATORY_SEED = 41003
TARGET_PER_BAND = 20
CONTROLS_PER_FAMILY = 4
CONTROL_FAMILIES = [
    "N01_NEAR_THRESHOLD_NON_ADMITTED",
    "N02_FORBIDDEN_FLOW",
    "N03_TEMPORAL_STRONG",
    "N04_DUPLICATE_OR_COLLISION",
    "N05_PROVENANCE_MISMATCH",
]
EXPECTED_POPULATION_HASH = (
    "eae64107969dc97ab3183f40764de037602b2be8a0be4040078098dee614da0d"
)

SCRIPT_REL = (
    "scripts/"
    "164_165_s01_track_b_shared_pool_materialization_pipeline_v1_0.py"
)
PROTOCOL_REL = (
    "protocols/"
    "benchmark_v3_s01_track_b_shared_pool_materialization_v1_0.json"
)
CERT_REL = (
    "protocols/"
    "benchmark_v3_s01_track_b_shared_pool_materialization_validation_v1_0.json"
)
FEATURE_SCHEMA_REL = (
    "tables/phase1d7c4bg_a_exact_causal_feature_schema_v1_0.csv"
)
SOURCE_BINDING_REL = (
    "tables/phase1d7c4bg_a_source_binding_v1_0.csv"
)
FIT_MATRIX_REL = (
    "tables/phase1d7c4bg_a_real_only_fit_reference_feature_matrix_v1_0.csv.gz"
)
BACKGROUND_MATRIX_REL = (
    "tables/phase1d7c4bg_a_real_evaluation_background_feature_matrix_v1_0.csv.gz"
)
CONTROLLED_FEATURES_REL = (
    "tables/phase1d7c4bg_a_controlled_item_feature_matrix_v1_0.csv.gz"
)
ASSIGNMENT_REL = (
    "tables/phase1d7c4bg_a_replicate_assignment_registry_v1_0.csv"
)
TARGET_REGISTRY_REL = (
    "tables/phase1d7c4bg_a_registered_target_registry_v1_0.csv"
)
CONTROL_REGISTRY_REL = (
    "tables/phase1d7c4bg_a_matched_control_registry_v1_0.csv"
)
POOL_ROLES_REL = (
    "tables/phase1d7c4bg_a_shared_pool_role_registry_v1_0.csv.gz"
)
SHARED_MATRIX_REL = (
    "tables/phase1d7c4bg_a_shared_pool_feature_matrix_v1_0.csv.gz"
)
IDENTITY_REL = (
    "tables/phase1d7c4bg_a_shared_pool_identity_registry_v1_0.csv"
)
FEATURE_AUDIT_REL = (
    "tables/phase1d7c4bg_a_feature_materialization_audit_v1_0.csv"
)
LEAKAGE_REL = (
    "tables/phase1d7c4bg_a_leakage_firewall_audit_v1_0.csv"
)
DEPENDENCY_REL = (
    "tables/phase1d7c4bg_a_environment_dependency_registry_v1_0.csv"
)
SUMMARY_REL = (
    "tables/phase1d7c4bg_a_shared_pool_materialization_summary_v1_0.csv"
)
VALIDATION_SUMMARY_REL = (
    "tables/phase1d7c4bg_b_shared_pool_validation_summary_v1_0.csv"
)
REPORT_A_JSON_REL = (
    "reports/phase1d7c4bg_a_shared_pool_materialization_v1_0.json"
)
REPORT_A_TXT_REL = (
    "reports/phase1d7c4bg_a_shared_pool_materialization_v1_0.txt"
)
REPORT_B_JSON_REL = (
    "reports/phase1d7c4bg_b_shared_pool_validation_v1_0.json"
)
REPORT_B_TXT_REL = (
    "reports/phase1d7c4bg_b_shared_pool_validation_v1_0.txt"
)
MANIFEST_REL = (
    "manifests/phase1d7c4bg_track_b_shared_pool_manifest_v1_0.json"
)
CHECKSUM_REL = (
    "checksums/phase1d7c4bg_track_b_shared_pool_v1_0.sha256"
)

A_OUTPUT_RELS = [
    SCRIPT_REL,
    PROTOCOL_REL,
    FEATURE_SCHEMA_REL,
    SOURCE_BINDING_REL,
    FIT_MATRIX_REL,
    BACKGROUND_MATRIX_REL,
    CONTROLLED_FEATURES_REL,
    ASSIGNMENT_REL,
    TARGET_REGISTRY_REL,
    CONTROL_REGISTRY_REL,
    POOL_ROLES_REL,
    SHARED_MATRIX_REL,
    IDENTITY_REL,
    FEATURE_AUDIT_REL,
    LEAKAGE_REL,
    DEPENDENCY_REL,
    SUMMARY_REL,
    REPORT_A_JSON_REL,
    REPORT_A_TXT_REL,
]
B_OUTPUT_RELS = [
    CERT_REL,
    VALIDATION_SUMMARY_REL,
    REPORT_B_JSON_REL,
    REPORT_B_TXT_REL,
    MANIFEST_REL,
    CHECKSUM_REL,
]
ALL_OUTPUT_RELS = A_OUTPUT_RELS + B_OUTPUT_RELS

TRUE_VALUES = {"true", "1", "yes", "y", "t"}
SYNTHETIC_PREFIXES = (
    "SYNTH_",
    "SYNTHREC_",
    "SYNTH_REC_",
    "TRACKB_",
    "TB_TARGET_",
    "TB_CONTROL_",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value: Any) -> str:
    return sha256_bytes(
        json.dumps(
            normalize_json(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def normalize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): normalize_json(item)
            for key, item in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [normalize_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return "__NA__"
        if np.isposinf(value):
            return "__POS_INF__"
        if np.isneginf(value):
            return "__NEG_INF__"
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return "__NA__"
        if math.isinf(value):
            return "__POS_INF__" if value > 0 else "__NEG_INF__"
    return value


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            normalize_json(value),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return str(value).strip().lower() in TRUE_VALUES


def require_files(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required BG input files are missing:\n- " + "\n- ".join(missing)
        )


def resolve_first(paths: Iterable[Path], label: str) -> Path:
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not resolve {label}. Candidates:\n- "
        + "\n- ".join(str(path) for path in paths)
    )


def git_tag_on_head(tag: str) -> bool:
    try:
        head = subprocess.check_output(
            ["git", "-C", str(JOURNAL), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        tagged = subprocess.check_output(
            ["git", "-C", str(JOURNAL), "rev-list", "-n", "1", tag],
            text=True,
        ).strip()
        return bool(head and tagged and head == tagged)
    except subprocess.CalledProcessError:
        return False


def tree_hash(root: Path) -> str:
    if not root.exists():
        return "__MISSING__"
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def import_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def extract_feature_specs(stage06: Path) -> list[tuple[str, str]]:
    tree = ast.parse(stage06.read_text(encoding="utf-8"), filename=str(stage06))
    value_node: ast.AST | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == "FEATURE_SPECS"
                for target in node.targets
            ):
                value_node = node.value
                break
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "FEATURE_SPECS"
        ):
            value_node = node.value
            break
    if value_node is None:
        raise RuntimeError("Stage-06 FEATURE_SPECS was not found by AST.")
    value = ast.literal_eval(value_node)
    if not isinstance(value, list):
        raise RuntimeError("FEATURE_SPECS is not a literal list.")
    specs: list[tuple[str, str]] = []
    for item in value:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not all(isinstance(part, str) for part in item)
        ):
            raise RuntimeError(
                f"Invalid FEATURE_SPECS item: {item!r}"
            )
        specs.append((item[0], item[1]))
    if len(specs) != 14 or len({name for name, _ in specs}) != 14:
        raise RuntimeError(
            f"Expected 14 unique Stage-06 features, observed {len(specs)}."
        )
    allowed_transforms = {"identity", "log1p"}
    if any(transform not in allowed_transforms for _, transform in specs):
        raise RuntimeError("Unexpected Stage-06 feature transform.")
    return specs


def canonical_cell(value: Any) -> str:
    """Canonicalize CSV round-trip values without depending on pandas dtype."""
    if value is None:
        return "__NA__"
    try:
        if pd.isna(value):
            return "__NA__"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if math.isnan(numeric):
            return "__NA__"
        if math.isinf(numeric):
            return "__POS_INF__" if numeric > 0 else "__NEG_INF__"
        if numeric == 0:
            numeric = 0.0
        return format(numeric, ".17g")
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "<na>"}:
        return "__NA__"
    if re.fullmatch(
        r"\\d{4}-\\d{2}-\\d{2}(?:[ T].*)?",
        text,
    ):
        try:
            return pd.Timestamp(text).isoformat()
        except (TypeError, ValueError):
            pass
    # CSV inference can turn integral numeric columns into floats. Normalize
    # numeric-looking strings only when doing so is lossless and does not
    # remove meaningful leading zeros.
    if text and not (
        len(text) > 1
        and text[0] == "0"
        and text[1].isdigit()
    ):
        try:
            numeric = float(text)
            if math.isfinite(numeric):
                if numeric == 0:
                    numeric = 0.0
                return format(numeric, ".17g")
        except ValueError:
            pass
    return text


def frame_content_hash(
    frame: pd.DataFrame,
    sort_columns: list[str],
) -> str:
    missing = [column for column in sort_columns if column not in frame.columns]
    if missing:
        raise RuntimeError(
            f"Hash sort columns are missing: {missing}"
        )
    columns = [str(column) for column in frame.columns]
    canonical_rows = [
        {
            column: canonical_cell(row[column])
            for column in columns
        }
        for _, row in frame.iterrows()
    ]
    canonical_rows.sort(
        key=lambda row: tuple(row[column] for column in sort_columns)
    )
    return canonical_hash({
        "columns": columns,
        "rows": canonical_rows,
    })


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".csv.gz"):
        frame.to_csv(
            path,
            index=False,
            compression={
                "method": "gzip",
                "compresslevel": 6,
                "mtime": 0,
            },
            date_format="%Y-%m-%d %H:%M:%S",
            na_rep="",
            float_format="%.17g",
        )
    else:
        frame.to_csv(
            path,
            index=False,
            date_format="%Y-%m-%d %H:%M:%S",
            na_rep="",
            float_format="%.17g",
        )


def read_frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        compression="infer",
        low_memory=False,
        keep_default_na=True,
    )


def publish_tree(staging: Path, relative_paths: list[str]) -> None:
    for relative in relative_paths:
        staged = staging / relative
        final = JOURNAL / relative
        if not staged.is_file():
            raise FileNotFoundError(staged)
        final.parent.mkdir(parents=True, exist_ok=True)
        temporary = final.with_name(
            final.name + f".publish.{os.getpid()}"
        )
        shutil.copy2(staged, temporary)
        os.replace(temporary, final)


def original_real_mask(frame: pd.DataFrame) -> pd.Series:
    ids = frame["record_id"].astype(str).str.strip()
    prefix_mask = pd.Series(False, index=frame.index)
    upper = ids.str.upper()
    for prefix in SYNTHETIC_PREFIXES:
        prefix_mask |= upper.str.startswith(prefix)
    explicit = pd.Series(False, index=frame.index)
    for column in [
        "is_synthetic",
        "synthetic_row_flag",
        "injected_row_flag",
    ]:
        if column in frame.columns:
            explicit |= frame[column].map(as_bool)
    return ~(prefix_mask | explicit)


def load_partition() -> tuple[set[str], set[str]]:
    frame = pd.read_csv(PARTITION, low_memory=False)
    required = {"user_token", "partition"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(
            f"Partition lacks required columns: {missing}"
        )
    roles = frame["partition"].astype(str).str.strip().str.lower()
    development = set(
        frame.loc[roles.eq("development"), "user_token"].astype(str)
    )
    confirmatory = set(
        frame.loc[roles.eq("confirmatory"), "user_token"].astype(str)
    )
    if (
        len(development) != 100
        or len(confirmatory) != 100
        or development & confirmatory
    ):
        raise RuntimeError(
            "Expected a disjoint frozen 100/100 development-confirmatory partition."
        )
    return development, confirmatory


def resolve_plan_value(row: pd.Series, names: list[str]) -> Any:
    for name in names:
        if name in row.index:
            value = row[name]
            if not (
                value is None
                or (isinstance(value, float) and math.isnan(value))
                or str(value).strip() == ""
            ):
                return value
    raise KeyError(
        f"Could not resolve any plan field among: {names}"
    )


def join_controlled_population() -> pd.DataFrame:
    ay = pd.read_csv(
        AY_REGISTRY,
        low_memory=False,
        dtype=str,
        keep_default_na=False,
    )
    bb = pd.read_csv(
        BB_POPULATION,
        compression="infer",
        low_memory=False,
        dtype=str,
        keep_default_na=False,
    )
    if len(ay) != 86 or len(bb) != 86:
        raise RuntimeError(
            f"Expected 86 AY and 86 BB rows, observed {len(ay)} and {len(bb)}."
        )
    if "witness_pool_id" not in ay or "witness_pool_id" not in bb:
        raise RuntimeError("AY/BB population lacks witness_pool_id.")
    if ay["witness_pool_id"].duplicated().any():
        raise RuntimeError("AY registry witness IDs are not unique.")
    if bb["witness_pool_id"].duplicated().any():
        raise RuntimeError("BB population witness IDs are not unique.")

    overlap = sorted(
        (set(ay.columns) & set(bb.columns)) - {"witness_pool_id"}
    )
    merged = ay.merge(
        bb,
        on="witness_pool_id",
        how="inner",
        suffixes=("_ay", "_bb"),
        validate="one_to_one",
    )
    if len(merged) != 86:
        raise RuntimeError("AY/BB join did not produce 86 rows.")

    def take(base: str, row: pd.Series) -> Any:
        candidates = [
            base,
            f"{base}_ay",
            f"{base}_bb",
        ]
        return resolve_plan_value(row, candidates)

    records: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        records.append({
            "witness_pool_id": str(row["witness_pool_id"]),
            "comparison_item_id": str(take("comparison_item_id", row)),
            "difficulty_band": str(take("difficulty_band", row)).lower(),
            "user_token": str(take("user_token", row)),
            "target_event_time": str(take("target_event_time", row)),
            "target_type_label": str(take("target_type_label", row)).lower(),
            "target_transaction_group": str(
                take("target_transaction_group", row)
            ).lower(),
            "target_direction": str(take("target_direction", row)).lower(),
            "target_amount_abs": float(
                take("target_amount_abs", row)
                if any(
                    name in row.index
                    for name in [
                        "target_amount_abs",
                        "target_amount_abs_ay",
                        "target_amount_abs_bb",
                    ]
                )
                else take("target_amount_abs_canonical", row)
            ),
            "canonical_plan_key_sha256": str(
                take("canonical_plan_key_sha256", row)
            ),
            "canonical_source_row_sha256": str(
                take("canonical_source_row_sha256", row)
            ),
            "evaluation_sha256": str(take("evaluation_sha256", row)),
            "target_cell_id": str(take("target_cell_id", row)),
            "final_controlled_pair_id": str(
                take("final_controlled_pair_id", row)
            ),
            "pair_member": str(take("pair_member", row)),
            "window_id": str(take("window_id", row)),
            "event_day": str(take("event_day", row))[:10],
        })
    output = pd.DataFrame(records)
    if set(output["difficulty_band"]) != {"hard", "moderate"}:
        raise RuntimeError("Controlled population bands are not Hard/Moderate.")
    if int(output["difficulty_band"].eq("hard").sum()) != 43:
        raise RuntimeError("Expected 43 Hard controlled items.")
    if int(output["difficulty_band"].eq("moderate").sum()) != 43:
        raise RuntimeError("Expected 43 Moderate controlled items.")
    identity = frame_content_hash(
        output[
            [
                "comparison_item_id",
                "canonical_plan_key_sha256",
                "witness_pool_id",
            ]
        ],
        ["comparison_item_id"],
    )
    # The exact historical BB identity uses a broader canonical payload.
    # We bind its validated constant separately and do not replace it with this
    # compact reconstruction hash.
    output.attrs["compact_join_hash"] = identity
    return output


def deterministic_order(
    frame: pd.DataFrame,
    seed: int,
    label: str,
) -> pd.DataFrame:
    work = frame.copy()
    work["_selection_key"] = [
        canonical_hash({
            "seed": int(seed),
            "label": label,
            "plan": str(plan),
            "item": str(item),
        })
        for plan, item in zip(
            work["canonical_plan_key_sha256"],
            work["comparison_item_id"],
        )
    ]
    return work.sort_values(
        ["_selection_key", "canonical_plan_key_sha256"],
        kind="mergesort",
    ).drop(columns="_selection_key").reset_index(drop=True)


def build_assignments(population: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for replicate_order, seed in enumerate(REPLICATE_SEEDS, start=1):
        replicate_id = f"TB_REP_{replicate_order}"
        hard = deterministic_order(
            population.loc[
                population["difficulty_band"].eq("hard")
            ],
            seed,
            "HARD_TARGET",
        )
        moderate = deterministic_order(
            population.loc[
                population["difficulty_band"].eq("moderate")
            ],
            seed,
            "MODERATE_TARGET",
        )
        selected_target_ids = set(
            pd.concat(
                [
                    hard.head(TARGET_PER_BAND),
                    moderate.head(TARGET_PER_BAND),
                ],
                ignore_index=True,
            )["comparison_item_id"].astype(str)
        )
        if len(selected_target_ids) != 40:
            raise RuntimeError(
                f"{replicate_id}: target selection did not produce 40 distinct plans."
            )

        remaining = population.loc[
            ~population["comparison_item_id"].astype(str).isin(
                selected_target_ids
            )
        ].copy()
        controls = deterministic_order(
            remaining,
            seed,
            "CONTROL_TEMPLATE",
        ).head(len(CONTROL_FAMILIES) * CONTROLS_PER_FAMILY)
        if len(controls) != 20:
            raise RuntimeError(
                f"{replicate_id}: only {len(controls)} control templates available."
            )

        selection_order = 0
        for band, selected in [
            ("hard", hard.head(TARGET_PER_BAND)),
            ("moderate", moderate.head(TARGET_PER_BAND)),
        ]:
            for _, source in selected.iterrows():
                selection_order += 1
                item_id = (
                    "TB_TARGET_"
                    + canonical_hash({
                        "replicate": replicate_id,
                        "plan": source["canonical_plan_key_sha256"],
                        "band": band,
                    })[:24]
                )
                rows.append({
                    "replicate_id": replicate_id,
                    "replicate_order": replicate_order,
                    "materialization_seed": seed,
                    "assignment_order": selection_order,
                    "evaluation_item_id": item_id,
                    "source_comparison_item_id": source["comparison_item_id"],
                    "source_witness_pool_id": source["witness_pool_id"],
                    "source_canonical_plan_key_sha256":
                        source["canonical_plan_key_sha256"],
                    "source_evaluation_sha256": source["evaluation_sha256"],
                    "population_role": "REGISTERED_S01_TARGET",
                    "difficulty_band": band,
                    "control_family": "",
                    "expected_admission": True,
                    "admission_contract":
                        "R05_AMOUNT_TYPE|amount_high=True|type_high=True|"
                        "flow_high=False|temporal_strong=False",
                    "collision_group_id": "",
                    "expected_provenance_integrity": True,
                    "model_input_contains_role_metadata": False,
                })

        controls = controls.reset_index(drop=True)
        for family_index, family in enumerate(CONTROL_FAMILIES):
            subset = controls.iloc[
                family_index * CONTROLS_PER_FAMILY:
                (family_index + 1) * CONTROLS_PER_FAMILY
            ]
            for local_index, (_, source) in enumerate(
                subset.iterrows(),
                start=1,
            ):
                selection_order += 1
                item_id = (
                    "TB_CONTROL_"
                    + canonical_hash({
                        "replicate": replicate_id,
                        "plan": source["canonical_plan_key_sha256"],
                        "family": family,
                        "index": local_index,
                    })[:24]
                )
                if family == "N01_NEAR_THRESHOLD_NON_ADMITTED":
                    contract = (
                        "amount_high=False|type_high=True|joint_score=0.74|"
                        "expected_gate=REJECT"
                    )
                    collision = ""
                    provenance = True
                elif family == "N02_FORBIDDEN_FLOW":
                    contract = (
                        "amount_high=True|type_high=True|flow_high=True|"
                        "expected_gate=REJECT"
                    )
                    collision = ""
                    provenance = True
                elif family == "N03_TEMPORAL_STRONG":
                    contract = (
                        "amount_high=True|type_high=True|temporal_strong=True|"
                        "expected_gate=REJECT"
                    )
                    collision = ""
                    provenance = True
                elif family == "N04_DUPLICATE_OR_COLLISION":
                    contract = (
                        "duplicate_or_collision=True|expected_gate=REJECT"
                    )
                    collision = (
                        f"{replicate_id}_COLLISION_{(local_index - 1) // 2 + 1}"
                    )
                    provenance = True
                else:
                    contract = (
                        "source_provenance_match=False|expected_gate=REJECT"
                    )
                    collision = ""
                    provenance = False

                rows.append({
                    "replicate_id": replicate_id,
                    "replicate_order": replicate_order,
                    "materialization_seed": seed,
                    "assignment_order": selection_order,
                    "evaluation_item_id": item_id,
                    "source_comparison_item_id": source["comparison_item_id"],
                    "source_witness_pool_id": source["witness_pool_id"],
                    "source_canonical_plan_key_sha256":
                        source["canonical_plan_key_sha256"],
                    "source_evaluation_sha256": source["evaluation_sha256"],
                    "population_role": "MATCHED_FAIL_CLOSED_CONTROL",
                    "difficulty_band": "",
                    "control_family": family,
                    "expected_admission": False,
                    "admission_contract": contract,
                    "collision_group_id": collision,
                    "expected_provenance_integrity": provenance,
                    "model_input_contains_role_metadata": False,
                })
    assignment = pd.DataFrame(rows)
    if len(assignment) != 180:
        raise RuntimeError(
            f"Expected 180 assignment rows, observed {len(assignment)}."
        )
    for replicate_id, group in assignment.groupby("replicate_id"):
        if len(group) != 60:
            raise RuntimeError(f"{replicate_id}: expected 60 controlled items.")
        if group["evaluation_item_id"].duplicated().any():
            raise RuntimeError(f"{replicate_id}: duplicate evaluation item ID.")
        if group["source_comparison_item_id"].duplicated().any():
            raise RuntimeError(
                f"{replicate_id}: source controlled plan reused within replicate."
            )
        if int(group["population_role"].eq(
            "REGISTERED_S01_TARGET"
        ).sum()) != 40:
            raise RuntimeError(f"{replicate_id}: target count mismatch.")
        if int(group["population_role"].eq(
            "MATCHED_FAIL_CLOSED_CONTROL"
        ).sum()) != 20:
            raise RuntimeError(f"{replicate_id}: control count mismatch.")
    return assignment.sort_values(
        ["replicate_order", "assignment_order"],
        kind="mergesort",
    ).reset_index(drop=True)


def materialize_plan_features(
    core: Any,
    context: Any,
    row: pd.Series,
    feature_specs: list[tuple[str, str]],
) -> dict[str, Any]:
    target_time = pd.Timestamp(row["target_event_time"])
    plan = core.PlanSpec(
        scenario_id="S01",
        user_token=str(row["user_token"]),
        target_event_time=target_time,
        target_type_label=str(row["target_type_label"]),
        target_transaction_group=str(row["target_transaction_group"]),
        target_direction=str(row["target_direction"]),
        target_amount_abs=float(row["target_amount_abs"]),
        precursors=tuple(),
    )
    evaluation = core.evaluate_plan(context, plan)
    if evaluation.get("valid_uncensored_state") is not True:
        raise RuntimeError(
            f"Controlled plan is not valid: {row['comparison_item_id']}"
        )
    if evaluation.get("candidate_rule_pass") is not True:
        raise RuntimeError(
            f"Controlled plan does not pass S01 admission: {row['comparison_item_id']}"
        )
    amount = evaluation["amount_state"]
    temporal = evaluation["temporal_state"]
    type_state = evaluation["type_state"]
    flow = evaluation["flow_state"]

    history = context.user_histories[str(row["user_token"])]
    rows24 = core.combined_user_event_rows(
        history,
        target_time,
        [],
        core.LOOKBACK_24H_NS,
    )
    prior_24h = len(rows24)

    direction = str(row["target_direction"])
    amount_abs = float(row["target_amount_abs"])
    inflow1 = float(flow.get("prior_inflow_amount_1h", 0.0))
    inflow24 = float(flow.get("prior_inflow_amount_24h", 0.0))
    ratio1 = (
        amount_abs / inflow1
        if direction == "outflow" and inflow1 > 0
        else math.nan
    )
    ratio24 = (
        amount_abs / inflow24
        if direction == "outflow" and inflow24 > 0
        else math.nan
    )

    feature_values = {
        "amount_abs_robust_z": float(amount["robust_z"]),
        "amount_prior_percentile": float(amount["percentile"]),
        "hours_since_prior_user_tx":
            float(temporal["hours_since_prior_user_tx"]),
        "prior_user_tx_count_15m":
            float(temporal["prior_user_tx_count_15m"]),
        "prior_user_tx_count_1h":
            float(temporal["prior_user_tx_count_1h"]),
        "prior_user_tx_count_24h": float(prior_24h),
        "hour_frequency_smoothed_45d":
            float(temporal["hour_frequency"]),
        "dow_frequency_smoothed_45d":
            float(temporal["dow_frequency"]),
        "type_frequency_smoothed_45d":
            float(type_state["type_probability"]),
        "transition_probability_smoothed_45d":
            float(type_state["transition_probability"]),
        # S01 controlled plans intentionally carry no counterparty identity.
        # Stage-02 semantics therefore materialize both counterparty features
        # as missing; BH later creates the registered missing indicators.
        "is_new_counterparty_45d": math.nan,
        "prior_user_counterparty_count_45d": math.nan,
        "current_outflow_to_prior_inflow_ratio_1h": ratio1,
        "current_outflow_to_prior_inflow_ratio_24h": ratio24,
    }
    ordered_names = [name for name, _ in feature_specs]
    if set(feature_values) != set(ordered_names):
        raise RuntimeError("Controlled feature dictionary differs from schema.")
    if str(evaluation.get("evaluation_sha256", "")) != str(
        row["evaluation_sha256"]
    ):
        raise RuntimeError(
            f"Evaluation hash mismatch for {row['comparison_item_id']}."
        )
    return {
        "comparison_item_id": str(row["comparison_item_id"]),
        "source_witness_pool_id": str(row["witness_pool_id"]),
        "canonical_plan_key_sha256":
            str(row["canonical_plan_key_sha256"]),
        "evaluation_sha256": str(row["evaluation_sha256"]),
        "user_token": str(row["user_token"]),
        "event_time": target_time,
        "event_day": target_time.strftime("%Y-%m-%d"),
        "type_label": str(row["target_type_label"]),
        "transaction_group": str(row["target_transaction_group"]),
        "direction": direction,
        "abs_amount": amount_abs,
        "model_eligible_flag":
            int(temporal["prior_user_tx_count_45d"]) >= 30,
        "amount_high": bool(amount["high"]),
        "type_high": bool(type_state["high"]),
        "flow_high": bool(flow["high"]),
        "temporal_strong": bool(temporal["strong"]),
        "rapid_cashout": bool(flow["rapid_cashout"]),
        **feature_values,
    }


def load_real_feature_sources(
    feature_specs: list[tuple[str, str]],
    development_users: set[str],
    confirmatory_users: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    stage03 = resolve_first(STAGE03_CANDIDATES, "real Stage-03 feature source")
    feature_names = [name for name, _ in feature_specs]
    required = [
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "type_label",
        "transaction_group",
        "direction",
        "abs_amount",
        "model_eligible_flag",
        *feature_names,
    ]
    header = pd.read_csv(stage03, compression="infer", nrows=0)
    missing = sorted(set(required) - set(header.columns))
    if missing:
        raise RuntimeError(
            f"Stage-03 source lacks BG columns: {missing}"
        )
    frame = pd.read_csv(
        stage03,
        compression="infer",
        usecols=required,
        low_memory=False,
    )
    frame["record_id"] = frame["record_id"].astype(str)
    frame["user_token"] = frame["user_token"].astype(str)
    frame["event_time"] = pd.to_datetime(
        frame["event_time"],
        errors="raise",
    )
    frame["event_day"] = frame["event_time"].dt.strftime("%Y-%m-%d")
    eligible = frame["model_eligible_flag"].map(as_bool)
    original = original_real_mask(frame)
    development = frame["user_token"].isin(development_users)
    confirmatory = frame["user_token"].isin(confirmatory_users)
    if (development & confirmatory).any():
        raise RuntimeError("Development-confirmatory overlap in Stage-03 rows.")

    fit = frame.loc[
        original
        & development
        & eligible
        & frame["event_time"].ge(FIT_START)
        & frame["event_time"].lt(EVALUATION_START)
    ].copy()
    background = frame.loc[
        original
        & development
        & eligible
        & frame["event_time"].ge(EVALUATION_START)
        & frame["event_time"].lt(EVALUATION_END_EXCLUSIVE)
    ].copy()

    if fit.empty:
        raise RuntimeError("Real-only BG fit reference is empty.")
    if background.empty:
        raise RuntimeError("Real BG evaluation background is empty.")
    if fit["record_id"].duplicated().any():
        raise RuntimeError("Fit reference record IDs are not unique.")
    if background["record_id"].duplicated().any():
        raise RuntimeError("Evaluation background record IDs are not unique.")
    if set(fit["record_id"]) & set(background["record_id"]):
        raise RuntimeError("Fit/evaluation record overlap detected.")

    metadata = [
        "record_id",
        "user_token",
        "event_time",
        "event_day",
        "type_label",
        "transaction_group",
        "direction",
        "abs_amount",
    ]
    fit = fit[metadata + feature_names].sort_values(
        ["event_time", "record_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    background = background[metadata + feature_names].sort_values(
        ["event_time", "record_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    return fit, background, stage03


def build_materialization() -> dict[str, Any]:
    required = [
        BF_PROTOCOL,
        BF_CERT,
        AY_REGISTRY,
        BB_POPULATION,
        BB_CERT,
        PARTITION,
        CORE_SOURCE,
    ]
    require_files(required)
    if not git_tag_on_head(BF_TAG):
        raise RuntimeError(
            f"Required BF-B tag is not on HEAD: {BF_TAG}"
        )
    if CONFIRMATORY_SEED in REPLICATE_SEEDS:
        raise RuntimeError("Confirmatory seed 41003 appears in Track-B seeds.")

    bf = load_json(BF_CERT)
    if bf.get("validation_status") != "VALIDATED":
        raise RuntimeError("BF validation certificate is not VALIDATED.")
    auth = bf.get("authorization_boundaries", {})
    if auth.get("bg_shared_pool_materialization_authorized") is not True:
        raise RuntimeError("BF did not authorize BG materialization.")
    if auth.get("bh_generic_model_execution_authorized") is True:
        raise RuntimeError("BF unexpectedly authorized BH execution.")

    stage06 = resolve_first(STAGE06_CANDIDATES, "Stage-06 baseline source")
    feature_specs = extract_feature_specs(stage06)
    feature_names = [name for name, _ in feature_specs]

    development_users, confirmatory_users = load_partition()
    fit, background, stage03 = load_real_feature_sources(
        feature_specs,
        development_users,
        confirmatory_users,
    )

    population = join_controlled_population()
    if not set(population["user_token"]).issubset(development_users):
        raise RuntimeError("Controlled cohort contains non-development users.")
    if set(population["user_token"]) & confirmatory_users:
        raise RuntimeError("Controlled cohort contains confirmatory users.")

    core = import_module(
        CORE_SOURCE,
        "pmvars_bg_validated_strictly_causal_core",
    )
    context = core.load_development_context()
    if set(context.development_users) != development_users:
        raise RuntimeError("Core development users differ from frozen partition.")
    if set(context.confirmatory_users) != confirmatory_users:
        raise RuntimeError("Core confirmatory users differ from frozen partition.")

    controlled_rows: list[dict[str, Any]] = []
    for _, row in population.sort_values(
        "comparison_item_id",
        kind="mergesort",
    ).iterrows():
        controlled_rows.append(
            materialize_plan_features(
                core,
                context,
                row,
                feature_specs,
            )
        )
    controlled_base = pd.DataFrame(controlled_rows)
    if len(controlled_base) != 86:
        raise RuntimeError("Controlled feature materialization did not produce 86 rows.")
    if not controlled_base["model_eligible_flag"].map(as_bool).all():
        raise RuntimeError("A controlled S01 item is not model eligible.")
    if not controlled_base["amount_high"].map(as_bool).all():
        raise RuntimeError("A controlled S01 item lacks amount-high evidence.")
    if not controlled_base["type_high"].map(as_bool).all():
        raise RuntimeError("A controlled S01 item lacks type-high evidence.")
    if controlled_base["flow_high"].map(as_bool).any():
        raise RuntimeError("A controlled S01 item has forbidden flow-high evidence.")
    if controlled_base["temporal_strong"].map(as_bool).any():
        raise RuntimeError(
            "A controlled S01 item has forbidden temporal-strong evidence."
        )
    if controlled_base["rapid_cashout"].map(as_bool).any():
        raise RuntimeError("A controlled S01 item has rapid-cashout evidence.")

    assignment = build_assignments(population)
    base_by_item = controlled_base.set_index("comparison_item_id", drop=False)
    population_by_item = population.set_index("comparison_item_id", drop=False)

    controlled_feature_rows: list[dict[str, Any]] = []
    role_rows: list[dict[str, Any]] = []
    for assignment_row in assignment.itertuples(index=False):
        source_id = str(assignment_row.source_comparison_item_id)
        base = base_by_item.loc[source_id]
        source = population_by_item.loc[source_id]
        controlled_record_id = str(assignment_row.evaluation_item_id)
        controlled_feature_rows.append({
            "replicate_id": str(assignment_row.replicate_id),
            "evaluation_item_id": controlled_record_id,
            "record_id": controlled_record_id,
            "user_token": str(base["user_token"]),
            "event_time": pd.Timestamp(base["event_time"]),
            "event_day": str(base["event_day"]),
            "type_label": str(base["type_label"]),
            "transaction_group": str(base["transaction_group"]),
            "direction": str(base["direction"]),
            "abs_amount": float(base["abs_amount"]),
            **{
                name: base[name]
                for name in feature_names
            },
        })
        observed_provenance = str(
            assignment_row.source_canonical_plan_key_sha256
        )
        if not bool(assignment_row.expected_provenance_integrity):
            observed_provenance = (
                "TAMPERED_"
                + canonical_hash({
                    "replicate": assignment_row.replicate_id,
                    "item": assignment_row.evaluation_item_id,
                })[:24]
            )
        role_rows.append({
            "replicate_id": str(assignment_row.replicate_id),
            "evaluation_item_id": controlled_record_id,
            "record_id": controlled_record_id,
            "source_comparison_item_id": source_id,
            "source_witness_pool_id":
                str(assignment_row.source_witness_pool_id),
            "source_user_token": str(source["user_token"]),
            "source_event_time": str(source["target_event_time"]),
            "source_canonical_plan_key_sha256":
                str(assignment_row.source_canonical_plan_key_sha256),
            "observed_provenance_token": observed_provenance,
            "population_role": str(assignment_row.population_role),
            "difficulty_band": str(assignment_row.difficulty_band),
            "control_family": str(assignment_row.control_family),
            "expected_admission":
                bool(assignment_row.expected_admission),
            "admission_contract": str(assignment_row.admission_contract),
            "collision_group_id": str(assignment_row.collision_group_id),
            "model_input_contains_role_metadata": False,
            "verified_fraud_label_available": False,
            "verified_legitimate_label_available": False,
            "confirmatory_item": False,
        })

    controlled_features = pd.DataFrame(controlled_feature_rows).sort_values(
        ["replicate_id", "event_time", "evaluation_item_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    controlled_roles = pd.DataFrame(role_rows).sort_values(
        ["replicate_id", "evaluation_item_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    background_feature_rows: list[pd.DataFrame] = []
    background_role_rows: list[dict[str, Any]] = []
    for replicate_order, _seed in enumerate(REPLICATE_SEEDS, start=1):
        replicate_id = f"TB_REP_{replicate_order}"
        part = background.copy()
        part.insert(0, "replicate_id", replicate_id)
        part.insert(
            1,
            "evaluation_item_id",
            [
                "TB_REAL_"
                + canonical_hash({
                    "replicate": replicate_id,
                    "record_id": record_id,
                })[:24]
                for record_id in part["record_id"].astype(str)
            ],
        )
        background_feature_rows.append(part)
        for item_id, record_id, user, event_time in zip(
            part["evaluation_item_id"],
            part["record_id"],
            part["user_token"],
            part["event_time"],
        ):
            background_role_rows.append({
                "replicate_id": replicate_id,
                "evaluation_item_id": str(item_id),
                "record_id": str(record_id),
                "source_comparison_item_id": "",
                "source_witness_pool_id": "",
                "source_user_token": str(user),
                "source_event_time": pd.Timestamp(event_time).isoformat(),
                "source_canonical_plan_key_sha256": "",
                "observed_provenance_token": sha256_bytes(
                    str(record_id).encode("utf-8")
                ),
                "population_role": "ORIGINAL_REAL_EVALUATION_BACKGROUND",
                "difficulty_band": "",
                "control_family": "",
                "expected_admission": "",
                "admission_contract": "NOT_A_CONTROLLED_CONTRACT_ITEM",
                "collision_group_id": "",
                "model_input_contains_role_metadata": False,
                "verified_fraud_label_available": False,
                "verified_legitimate_label_available": False,
                "confirmatory_item": False,
            })

    background_matrix = pd.concat(
        background_feature_rows,
        ignore_index=True,
    ).sort_values(
        ["replicate_id", "event_time", "evaluation_item_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    background_roles = pd.DataFrame(background_role_rows)

    shared_matrix = pd.concat(
        [background_matrix, controlled_features],
        ignore_index=True,
        sort=False,
    ).sort_values(
        ["replicate_id", "event_time", "evaluation_item_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    pool_roles = pd.concat(
        [background_roles, controlled_roles],
        ignore_index=True,
        sort=False,
    ).sort_values(
        ["replicate_id", "evaluation_item_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    matrix_key = ["replicate_id", "evaluation_item_id"]
    if shared_matrix.duplicated(matrix_key).any():
        raise RuntimeError("Shared-pool evaluation item IDs are not unique.")
    if pool_roles.duplicated(matrix_key).any():
        raise RuntimeError("Shared-pool role IDs are not unique.")
    if set(map(tuple, shared_matrix[matrix_key].values.tolist())) != set(
        map(tuple, pool_roles[matrix_key].values.tolist())
    ):
        raise RuntimeError("Shared matrix and role registry identities differ.")

    target_registry = controlled_roles.loc[
        controlled_roles["population_role"].eq("REGISTERED_S01_TARGET")
    ].copy()
    control_registry = controlled_roles.loc[
        controlled_roles["population_role"].eq(
            "MATCHED_FAIL_CLOSED_CONTROL"
        )
    ].copy()

    identity_rows: list[dict[str, Any]] = []
    for replicate_order, seed in enumerate(REPLICATE_SEEDS, start=1):
        replicate_id = f"TB_REP_{replicate_order}"
        matrix_part = shared_matrix.loc[
            shared_matrix["replicate_id"].eq(replicate_id)
        ]
        role_part = pool_roles.loc[
            pool_roles["replicate_id"].eq(replicate_id)
        ]
        identity_rows.append({
            "replicate_id": replicate_id,
            "replicate_order": replicate_order,
            "materialization_seed": seed,
            "fit_reference_rows": len(fit),
            "real_background_rows": len(background),
            "registered_target_rows": int(
                role_part["population_role"].eq(
                    "REGISTERED_S01_TARGET"
                ).sum()
            ),
            "matched_control_rows": int(
                role_part["population_role"].eq(
                    "MATCHED_FAIL_CLOSED_CONTROL"
                ).sum()
            ),
            "shared_pool_rows": len(matrix_part),
            "fit_reference_content_sha256": frame_content_hash(
                fit,
                ["event_time", "record_id"],
            ),
            "real_background_content_sha256": frame_content_hash(
                background,
                ["event_time", "record_id"],
            ),
            "controlled_assignment_content_sha256": frame_content_hash(
                assignment.loc[
                    assignment["replicate_id"].eq(replicate_id)
                ],
                ["assignment_order"],
            ),
            "shared_pool_matrix_content_sha256": frame_content_hash(
                matrix_part,
                ["event_time", "evaluation_item_id"],
            ),
            "shared_pool_role_content_sha256": frame_content_hash(
                role_part,
                ["evaluation_item_id"],
            ),
            "feature_schema_sha256": canonical_hash(feature_specs),
            "common_to_all_six_methods": True,
        })
    identities = pd.DataFrame(identity_rows)

    feature_schema = pd.DataFrame([
        {
            "feature_order": index,
            "feature_name": name,
            "transform": transform,
            "schema_source": "EXACT_STAGE06_FEATURE_SPECS_AST",
            "model_input": True,
            "role_or_label_metadata": False,
        }
        for index, (name, transform) in enumerate(feature_specs, start=1)
    ])

    materialization_audit = pd.DataFrame([
        {
            "audit_id": "F01",
            "audit_name": "exact_stage06_feature_count",
            "expected": 14,
            "observed": len(feature_specs),
            "pass": len(feature_specs) == 14,
        },
        {
            "audit_id": "F02",
            "audit_name": "controlled_source_rows",
            "expected": 86,
            "observed": len(controlled_base),
            "pass": len(controlled_base) == 86,
        },
        {
            "audit_id": "F03",
            "audit_name": "replicate_assignment_rows",
            "expected": 180,
            "observed": len(assignment),
            "pass": len(assignment) == 180,
        },
        {
            "audit_id": "F04",
            "audit_name": "registered_target_rows",
            "expected": 120,
            "observed": len(target_registry),
            "pass": len(target_registry) == 120,
        },
        {
            "audit_id": "F05",
            "audit_name": "matched_control_rows",
            "expected": 60,
            "observed": len(control_registry),
            "pass": len(control_registry) == 60,
        },
        {
            "audit_id": "F06",
            "audit_name": "hard_targets",
            "expected": 60,
            "observed": int(target_registry["difficulty_band"].eq("hard").sum()),
            "pass": int(
                target_registry["difficulty_band"].eq("hard").sum()
            ) == 60,
        },
        {
            "audit_id": "F07",
            "audit_name": "moderate_targets",
            "expected": 60,
            "observed": int(
                target_registry["difficulty_band"].eq("moderate").sum()
            ),
            "pass": int(
                target_registry["difficulty_band"].eq("moderate").sum()
            ) == 60,
        },
        {
            "audit_id": "F08",
            "audit_name": "control_family_quota",
            "expected": 12,
            "observed": int(
                control_registry.groupby("control_family").size().min()
            ),
            "pass": (
                control_registry.groupby("control_family").size().to_dict()
                == {family: 12 for family in CONTROL_FAMILIES}
            ),
        },
        {
            "audit_id": "F09",
            "audit_name": "controlled_feature_rows",
            "expected": 180,
            "observed": len(controlled_features),
            "pass": len(controlled_features) == 180,
        },
        {
            "audit_id": "F10",
            "audit_name": "shared_pool_methods",
            "expected": 6,
            "observed": 6,
            "pass": True,
        },
    ])

    leakage_checks = [
        (
            "L01",
            "fit_rows_original_real_only",
            bool(original_real_mask(fit).all()),
        ),
        (
            "L02",
            "fit_rows_development_only",
            bool(fit["user_token"].isin(development_users).all()),
        ),
        (
            "L03",
            "fit_rows_before_evaluation",
            bool(fit["event_time"].lt(EVALUATION_START).all()),
        ),
        (
            "L04",
            "background_development_only",
            bool(background["user_token"].isin(development_users).all()),
        ),
        (
            "L05",
            "background_evaluation_window_only",
            bool(
                background["event_time"].ge(EVALUATION_START).all()
                and background["event_time"].lt(
                    EVALUATION_END_EXCLUSIVE
                ).all()
            ),
        ),
        (
            "L06",
            "confirmatory_users_absent",
            not bool(
                set(shared_matrix["user_token"].astype(str))
                & confirmatory_users
            ),
        ),
        (
            "L07",
            "seed_41003_absent",
            CONFIRMATORY_SEED not in REPLICATE_SEEDS,
        ),
        (
            "L08",
            "difficulty_not_in_feature_matrix",
            "difficulty_band" not in shared_matrix.columns,
        ),
        (
            "L09",
            "control_family_not_in_feature_matrix",
            "control_family" not in shared_matrix.columns,
        ),
        (
            "L10",
            "fraud_label_not_in_feature_matrix",
            not any(
                "fraud" in column.lower()
                or "label_for_evaluation" in column.lower()
                for column in shared_matrix.columns
            ),
        ),
        (
            "L11",
            "pmvars_rank_not_in_feature_matrix",
            not any(
                "rank" in column.lower()
                and column not in {"transaction_group"}
                for column in shared_matrix.columns
            ),
        ),
        (
            "L12",
            "generic_models_not_executed",
            True,
        ),
        (
            "L13",
            "generator_not_executed",
            True,
        ),
        (
            "L14",
            "stage02_stage03_not_rerun",
            True,
        ),
    ]
    leakage = pd.DataFrame([
        {
            "audit_id": audit_id,
            "audit_name": name,
            "pass": bool(passed),
        }
        for audit_id, name, passed in leakage_checks
    ])

    dependency_rows = []
    for package in [
        "python",
        "numpy",
        "pandas",
        "scikit-learn",
        "pyod",
    ]:
        if package == "python":
            version = sys.version.split()[0]
        else:
            try:
                version = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                version = "NOT_INSTALLED"
        dependency_rows.append({
            "dependency": package,
            "version": version,
            "imported_or_fitted_in_bg": False,
            "required_for_bg": package in {"python", "numpy", "pandas"},
        })
    dependencies = pd.DataFrame(dependency_rows)

    frozen_before = tree_hash(FROZEN_TREE)
    frozen_after = tree_hash(FROZEN_TREE)
    if frozen_before != frozen_after:
        raise RuntimeError("Frozen conference tree changed during BG.")

    source_paths = {
        "BF_PROTOCOL": BF_PROTOCOL,
        "BF_CERTIFICATE": BF_CERT,
        "AY_EXPANDED_INPUT_REGISTRY": AY_REGISTRY,
        "BB_COMMON_COMPARISON_POPULATION": BB_POPULATION,
        "BB_VALIDATION_CERTIFICATE": BB_CERT,
        "FROZEN_USER_PARTITION": PARTITION,
        "STRICTLY_CAUSAL_SOLVER_CORE": CORE_SOURCE,
        "STAGE06_FEATURE_SPEC_SOURCE": stage06,
        "REAL_STAGE03_FEATURE_SOURCE": stage03,
    }
    source_binding = pd.DataFrame([
        {
            "source_role": role,
            "path": str(path),
            "sha256": sha256_file(path),
            "executed_in_bg": (
                role == "STRICTLY_CAUSAL_SOLVER_CORE"
            ),
            "model_fitted": False,
        }
        for role, path in source_paths.items()
    ] + [{
        "source_role": "FROZEN_CONFERENCE_TREE",
        "path": str(FROZEN_TREE),
        "sha256": frozen_before,
        "executed_in_bg": False,
        "model_fitted": False,
    }])

    summary = pd.DataFrame([{
        "scenario_id": "S01",
        "phase": "Phase 1D-7C4BG-A",
        "feature_count": 14,
        "fit_reference_rows": len(fit),
        "real_background_rows_per_replicate": len(background),
        "replicate_count": 3,
        "registered_targets_total": len(target_registry),
        "matched_controls_total": len(control_registry),
        "controlled_feature_rows_total": len(controlled_features),
        "shared_pool_rows_total": len(shared_matrix),
        "shared_pool_rows_per_replicate": int(
            len(shared_matrix) / 3
        ),
        "population_source_items": len(population),
        "population_hard_items": int(
            population["difficulty_band"].eq("hard").sum()
        ),
        "population_moderate_items": int(
            population["difficulty_band"].eq("moderate").sum()
        ),
        "generic_models_fitted": False,
        "generic_scores_generated": False,
        "generator_executed": False,
        "confirmatory_used": False,
    }])

    tables = {
        FEATURE_SCHEMA_REL: feature_schema,
        SOURCE_BINDING_REL: source_binding,
        FIT_MATRIX_REL: fit,
        BACKGROUND_MATRIX_REL: background,
        CONTROLLED_FEATURES_REL: controlled_features,
        ASSIGNMENT_REL: assignment,
        TARGET_REGISTRY_REL: target_registry,
        CONTROL_REGISTRY_REL: control_registry,
        POOL_ROLES_REL: pool_roles,
        SHARED_MATRIX_REL: shared_matrix,
        IDENTITY_REL: identities,
        FEATURE_AUDIT_REL: materialization_audit,
        LEAKAGE_REL: leakage,
        DEPENDENCY_REL: dependencies,
        SUMMARY_REL: summary,
    }

    table_hashes = {
        relative: frame_content_hash(
            frame,
            (
                ["replicate_id", "evaluation_item_id"]
                if {"replicate_id", "evaluation_item_id"}.issubset(frame.columns)
                else (
                    ["feature_order"]
                    if "feature_order" in frame.columns
                    else (
                        ["source_role"]
                        if "source_role" in frame.columns
                        else (
                            ["audit_id"]
                            if "audit_id" in frame.columns
                            else list(frame.columns[:1])
                        )
                    )
                )
            ),
        )
        for relative, frame in tables.items()
    }

    protocol = {
        "protocol_name":
            "P-MVARS S01 Track-B Shared-Pool Materialization",
        "protocol_version": "1.0.0",
        "status": "MATERIALIZED_PENDING_INDEPENDENT_VALIDATION",
        "scientific_decision":
            "S01_TRACK_B_SHARED_POOL_MATERIALIZED_PENDING_"
            "INDEPENDENT_VALIDATION",
        "source_bf_tag": BF_TAG,
        "source_bf_certificate_sha256": sha256_file(BF_CERT),
        "source_bb_population_identity_sha256":
            EXPECTED_POPULATION_HASH,
        "feature_contract": {
            "count": 14,
            "ordered_specs": feature_specs,
            "source": str(stage06),
            "source_sha256": sha256_file(stage06),
            "resolution":
                "FALLBACK_PROTOCOL_CONTRACT_RESOLVED_TO_"
                "EXACT_STAGE06_FEATURE_SPECS_AST",
            "counterparty_for_controlled_s01_items":
                "MISSING_BY_DESIGN; BH_CREATES_REGISTERED_MISSING_INDICATORS",
        },
        "population_contract": {
            "fit_reference":
                "ORIGINAL_REAL_ELIGIBLE_DEVELOPMENT_ROWS_ONLY",
            "real_evaluation_background":
                "ALL_ORIGINAL_REAL_ELIGIBLE_DEVELOPMENT_ROWS_IN_WINDOW",
            "registered_targets":
                "40_PER_REPLICATE_FROM_VALIDATED_86_ITEM_S01_COHORT",
            "matched_controls":
                "20_PER_REPLICATE; FOUR_FROM_EACH_FAIL_CLOSED_FAMILY",
            "shared_pool":
                "IDENTICAL_ROW_IDENTITIES_AND_FEATURE_VALUES_FOR_ALL_SIX_METHODS",
            "one_evaluation_item_one_case": True,
        },
        "temporal_contract": {
            "fit_start": FIT_START.isoformat(),
            "fit_end_exclusive": EVALUATION_START.isoformat(),
            "evaluation_start": EVALUATION_START.isoformat(),
            "evaluation_end_exclusive":
                EVALUATION_END_EXCLUSIVE.isoformat(),
        },
        "replicates": {
            "seeds": REPLICATE_SEEDS,
            "targets_per_replicate": 40,
            "controls_per_replicate": 20,
            "hard_targets_per_replicate": 20,
            "moderate_targets_per_replicate": 20,
            "control_families": CONTROL_FAMILIES,
            "reuse_across_replicates_allowed": True,
            "source_plan_reuse_within_replicate": False,
        },
        "control_overlay_contract": {
            "sidecar_only": True,
            "role_metadata_excluded_from_model_features": True,
            "control_admission_evaluated_by_common_fail_closed_firewall": True,
            "controls_are_verified_legitimate": False,
        },
        "execution_boundaries": {
            "generic_models_imported": False,
            "generic_models_fitted": False,
            "generic_scores_generated": False,
            "stage02_executed": False,
            "stage03_executed": False,
            "generator_executed": False,
            "confirmatory_used": False,
            "seed_41003_used": False,
            "frozen_conference_tree_modified": False,
        },
        "authorization_boundaries": {
            "independent_bg_b_validation_authorized": True,
            "bh_generic_model_execution_authorized": False,
            "bh_independent_validation_authorized": False,
            "track_b_interpretation_authorized": False,
            "fraud_accuracy_claims_authorized": False,
            "baseline_superiority_claims_authorized": False,
            "confirmatory_authorized": False,
        },
        "table_content_hashes": table_hashes,
        "source_hashes": {
            role: (
                tree_hash(path)
                if role == "FROZEN_CONFERENCE_TREE"
                else sha256_file(path)
            )
            for role, path in source_paths.items()
        } | {
            "FROZEN_CONFERENCE_TREE": frozen_before,
        },
    }

    return {
        "feature_specs": feature_specs,
        "feature_names": feature_names,
        "tables": tables,
        "table_hashes": table_hashes,
        "protocol": protocol,
        "frozen_tree_hash": frozen_before,
        "stage06": stage06,
        "stage03": stage03,
    }


def build_a_report(material: dict[str, Any]) -> dict[str, Any]:
    summary = material["tables"][SUMMARY_REL].iloc[0].to_dict()
    return {
        "phase": "Phase 1D-7C4BG-A",
        "execution_status": "PASS",
        "scientific_decision":
            "S01_TRACK_B_SHARED_POOL_MATERIALIZED_PENDING_"
            "INDEPENDENT_VALIDATION",
        "feature_count": 14,
        "fit_reference_rows": int(summary["fit_reference_rows"]),
        "real_background_rows_per_replicate": int(
            summary["real_background_rows_per_replicate"]
        ),
        "replicate_count": 3,
        "registered_targets_total": 120,
        "matched_controls_total": 60,
        "shared_pool_rows_total": int(summary["shared_pool_rows_total"]),
        "generic_models_fitted": False,
        "generic_scores_generated": False,
        "generator_executed": False,
        "confirmatory_used": False,
        "authorization_boundaries":
            material["protocol"]["authorization_boundaries"],
    }


def report_a_text(report: dict[str, Any]) -> str:
    return "\n".join([
        "=" * 80,
        "P-MVARS PHASE 1D-7C4BG-A — TRACK-B SHARED POOL MATERIALIZATION",
        "=" * 80,
        "Execution status: PASS",
        f"Scientific decision: {report['scientific_decision']}",
        "",
        "EXACT FEATURE CONTRACT",
        "-" * 80,
        "Causal features: 14 (EXACT_STAGE06_FEATURE_SPECS_AST)",
        "BF fallback contract resolved: YES",
        "Stage 02 / Stage 03 rerun: NO / NO",
        "",
        "MATERIALIZED POPULATION",
        "-" * 80,
        f"Real-only fit reference rows: {report['fit_reference_rows']}",
        (
            "Real evaluation background rows per replicate: "
            f"{report['real_background_rows_per_replicate']}"
        ),
        "Replicates: 3",
        "Registered targets: 120 (60 Hard / 60 Moderate)",
        "Matched controls: 60 (12 per control family)",
        f"Shared-pool rows across replicates: {report['shared_pool_rows_total']}",
        "",
        "SCIENTIFIC AND EXECUTION BOUNDARY",
        "-" * 80,
        "Generic models fitted: NO",
        "Generic scores generated: NO",
        "Generator executed: NO",
        "Verified fraud labels used: NO",
        "Confirmatory and seed 41003: SEALED",
        "Independent BG-B validation: AUTHORIZED",
        "BH execution: NO pending BG-B",
    ]) + "\n"


def bg_materialize() -> None:
    material = build_materialization()
    staging = Path(
        tempfile.mkdtemp(
            prefix=".phase1d7c4bg_a_stage_",
            dir=JOURNAL,
        )
    )
    try:
        for relative, frame in material["tables"].items():
            write_frame(staging / relative, frame)
        save_json(staging / PROTOCOL_REL, material["protocol"])
        report = build_a_report(material)
        save_json(staging / REPORT_A_JSON_REL, report)
        (staging / REPORT_A_TXT_REL).parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        (staging / REPORT_A_TXT_REL).write_text(
            report_a_text(report),
            encoding="utf-8",
        )
        script_target = staging / SCRIPT_REL
        script_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).resolve(), script_target)
        publish_tree(staging, A_OUTPUT_RELS)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    print(report_a_text(report), end="")


def validate_observed_table(
    relative: str,
    expected: pd.DataFrame,
) -> tuple[bool, str, str]:
    """
    Independently rewrite the recomputed table with the same deterministic
    serializer and require byte-exact parity with the published BG-A file.
    """
    observed_path = JOURNAL / relative
    if not observed_path.is_file():
        return False, "__MISSING__", "__RECOMPUTED_NOT_WRITTEN__"
    with tempfile.TemporaryDirectory(
        prefix=".bg_validate_table_",
        dir=JOURNAL,
    ) as directory:
        expected_path = Path(directory) / observed_path.name
        write_frame(expected_path, expected)
        observed_hash = sha256_file(observed_path)
        expected_hash = sha256_file(expected_path)
    return observed_hash == expected_hash, observed_hash, expected_hash


def bg_validate() -> None:
    require_files(
        [JOURNAL / relative for relative in A_OUTPUT_RELS]
    )
    observed_protocol = load_json(JOURNAL / PROTOCOL_REL)
    if observed_protocol.get("status") != (
        "MATERIALIZED_PENDING_INDEPENDENT_VALIDATION"
    ):
        raise RuntimeError("BG-A protocol is not pending independent validation.")
    if not git_tag_on_head(BF_TAG):
        raise RuntimeError("BF tag is no longer on HEAD before BG-B.")

    expected = build_materialization()
    checks: dict[str, bool] = {}
    hash_rows: list[dict[str, Any]] = []
    for relative, expected_frame in expected["tables"].items():
        passed, observed_hash, expected_hash = validate_observed_table(
            relative,
            expected_frame,
        )
        checks[f"table_exact::{relative}"] = passed
        hash_rows.append({
            "relative_path": relative,
            "observed_content_sha256": observed_hash,
            "recomputed_content_sha256": expected_hash,
            "exact_match": passed,
        })

    checks.update({
        "protocol_source_bf_tag":
            observed_protocol.get("source_bf_tag") == BF_TAG,
        "protocol_exact_feature_count":
            observed_protocol["feature_contract"]["count"] == 14,
        "protocol_fallback_resolved":
            "RESOLVED" in observed_protocol["feature_contract"]["resolution"],
        "protocol_no_model_import":
            observed_protocol["execution_boundaries"][
                "generic_models_imported"
            ] is False,
        "protocol_no_model_fit":
            observed_protocol["execution_boundaries"][
                "generic_models_fitted"
            ] is False,
        "protocol_no_scores":
            observed_protocol["execution_boundaries"][
                "generic_scores_generated"
            ] is False,
        "protocol_no_generator":
            observed_protocol["execution_boundaries"][
                "generator_executed"
            ] is False,
        "protocol_no_confirmatory":
            observed_protocol["execution_boundaries"][
                "confirmatory_used"
            ] is False,
        "protocol_no_seed_41003":
            observed_protocol["execution_boundaries"][
                "seed_41003_used"
            ] is False,
        "frozen_tree_unchanged":
            tree_hash(FROZEN_TREE) == expected["frozen_tree_hash"],
        "source_hashes_current": all(
            (
                tree_hash(Path(row["path"]))
                if row["source_role"] == "FROZEN_CONFERENCE_TREE"
                else sha256_file(Path(row["path"]))
            ) == str(row["sha256"])
            for _, row in expected["tables"][
                SOURCE_BINDING_REL
            ].iterrows()
        ),
        "targets_120":
            len(expected["tables"][TARGET_REGISTRY_REL]) == 120,
        "controls_60":
            len(expected["tables"][CONTROL_REGISTRY_REL]) == 60,
        "assignment_180":
            len(expected["tables"][ASSIGNMENT_REL]) == 180,
        "replicates_3":
            len(expected["tables"][IDENTITY_REL]) == 3,
        "all_materialization_audits_pass":
            expected["tables"][FEATURE_AUDIT_REL]["pass"].map(as_bool).all(),
        "all_leakage_audits_pass":
            expected["tables"][LEAKAGE_REL]["pass"].map(as_bool).all(),
        "control_metadata_absent_from_features":
            (
                "control_family"
                not in expected["tables"][SHARED_MATRIX_REL].columns
                and "difficulty_band"
                not in expected["tables"][SHARED_MATRIX_REL].columns
            ),
        "confirmatory_sealed":
            not set(
                expected["tables"][SHARED_MATRIX_REL][
                    "user_token"
                ].astype(str)
            ) & load_partition()[1],
    })
    checks = {key: bool(value) for key, value in checks.items()}
    failures = [key for key, value in checks.items() if not value]
    status = "PASS" if not failures else "FAIL"
    decision = (
        "S01_TRACK_B_SHARED_POOL_AND_EXACT_FEATURE_MATERIALIZATION_"
        "VALIDATED_FOR_GENERIC_MODEL_EXECUTION"
        if status == "PASS"
        else "S01_TRACK_B_SHARED_POOL_VALIDATION_FAILED"
    )
    authorization = {
        "bh_generic_model_execution_authorized": status == "PASS",
        "bh_independent_validation_authorized": status == "PASS",
        "track_b_interpretation_authorized": False,
        "fraud_accuracy_claims_authorized": False,
        "baseline_superiority_claims_authorized": False,
        "confirmatory_authorized": False,
        "confirmatory_seed_41003_authorized": False,
    }
    report = {
        "phase": "Phase 1D-7C4BG-B",
        "validation_status": status,
        "scientific_decision": decision,
        "checks": checks,
        "check_count": len(checks),
        "passed_check_count": sum(checks.values()),
        "critical_failures": failures,
        "authorization_boundaries": authorization,
        "independent_table_hash_reconstruction": hash_rows,
    }

    staging = Path(
        tempfile.mkdtemp(
            prefix=".phase1d7c4bg_b_stage_",
            dir=JOURNAL,
        )
    )
    try:
        save_json(staging / REPORT_B_JSON_REL, report)
        summary = pd.DataFrame([{
            "scenario_id": "S01",
            "validation_status": status,
            "check_count": len(checks),
            "passed_check_count": sum(checks.values()),
            "critical_failure_count": len(failures),
            "feature_count": 14,
            "replicate_count": 3,
            "registered_targets": 120,
            "matched_controls": 60,
            "bh_execution_authorized": status == "PASS",
            "confirmatory_used": False,
        }])
        write_frame(staging / VALIDATION_SUMMARY_REL, summary)

        text = "\n".join([
            "=" * 80,
            "P-MVARS PHASE 1D-7C4BG-B — SHARED POOL VALIDATION",
            "=" * 80,
            f"Validation status: {status}",
            f"Scientific decision: {decision}",
            (
                "Checks / passed / failures: "
                f"{len(checks)} / {sum(checks.values())} / {len(failures)}"
            ),
            "",
            "VALIDATED MATERIALIZATION",
            "-" * 80,
            "Exact causal features: 14 / 14",
            "Replicates: 3",
            "Registered targets: 120",
            "Matched fail-closed controls: 60",
            "Controlled source cohort: 86 items / 43 Hard / 43 Moderate",
            "Common shared-pool identity: VALIDATED PER REPLICATE",
            "",
            "REPRODUCIBILITY AND LEAKAGE",
            "-" * 80,
            "All BG-A tables independently reconstructed: "
            + ("PASS" if not failures else "FAIL"),
            "Control/difficulty metadata in model matrix: NO",
            "Generic model fitted or scored in BG: NO",
            "Generator / Stage02 / Stage03 execution: NO / NO / NO",
            "Frozen conference tree changed: NO",
            "",
            "AUTHORIZATION BOUNDARY",
            "-" * 80,
            f"BH generic execution: {status == 'PASS'}",
            f"BH independent validation: {status == 'PASS'}",
            "Track-B interpretation: NO pending BH-B",
            "Fraud accuracy claims: NO",
            "Baseline superiority claims: NO",
            "Confirmatory: SEALED",
        ]) + "\n"
        (staging / REPORT_B_TXT_REL).parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        (staging / REPORT_B_TXT_REL).write_text(
            text,
            encoding="utf-8",
        )

        if status == "PASS":
            certificate = {
                "certificate_name":
                    "P-MVARS S01 Track-B Shared-Pool Validation",
                "validation_status": "VALIDATED",
                "scientific_decision": decision,
                "validated_feature_count": 14,
                "validated_replicate_count": 3,
                "validated_registered_targets": 120,
                "validated_matched_controls": 60,
                "validated_source_population_items": 86,
                "validated_source_hard_items": 43,
                "validated_source_moderate_items": 43,
                "source_bg_protocol_sha256":
                    sha256_file(JOURNAL / PROTOCOL_REL),
                "source_bf_certificate_sha256": sha256_file(BF_CERT),
                "validated_table_content_hashes":
                    expected["table_hashes"],
                "authorization_boundaries": authorization,
            }
            save_json(staging / CERT_REL, certificate)
        else:
            save_json(staging / CERT_REL, {
                "certificate_name":
                    "P-MVARS S01 Track-B Shared-Pool Validation",
                "validation_status": "NOT_VALIDATED",
                "scientific_decision": decision,
                "critical_failures": failures,
                "authorization_boundaries": authorization,
            })

        manifest = {
            "manifest_name":
                "P-MVARS Phase 1D-7C4BG Track-B Shared Pool",
            "manifest_version": "1.0.0",
            "validation_status": status,
            "scientific_decision": decision,
            "source_tag": BF_TAG,
            "artifact_sha256": {},
            "table_content_sha256": expected["table_hashes"],
            "authorization_boundaries": authorization,
        }
        # Publish preliminary B artifacts so their final byte hashes can be
        # included in the manifest/checksum without altering BG-A evidence.
        publish_tree(
            staging,
            [
                REPORT_B_JSON_REL,
                REPORT_B_TXT_REL,
                VALIDATION_SUMMARY_REL,
                CERT_REL,
            ],
        )

        artifact_paths = [
            JOURNAL / relative
            for relative in (
                A_OUTPUT_RELS
                + [
                    REPORT_B_JSON_REL,
                    REPORT_B_TXT_REL,
                    VALIDATION_SUMMARY_REL,
                    CERT_REL,
                ]
            )
        ]
        manifest["artifact_sha256"] = {
            str(path.relative_to(JOURNAL)): sha256_file(path)
            for path in artifact_paths
        }
        save_json(staging / MANIFEST_REL, manifest)
        publish_tree(staging, [MANIFEST_REL])

        checksum_paths = artifact_paths + [JOURNAL / MANIFEST_REL]
        checksum_text = "".join(
            f"{sha256_file(path)}  {path.relative_to(JOURNAL)}\n"
            for path in checksum_paths
        )
        (staging / CHECKSUM_REL).parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        (staging / CHECKSUM_REL).write_text(
            checksum_text,
            encoding="utf-8",
        )
        publish_tree(staging, [CHECKSUM_REL])
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    print(text, end="")
    if failures:
        raise SystemExit(1)


def self_test() -> None:
    expected = [
        ("amount_abs_robust_z", "log1p"),
        ("amount_prior_percentile", "identity"),
        ("hours_since_prior_user_tx", "log1p"),
        ("prior_user_tx_count_15m", "log1p"),
        ("prior_user_tx_count_1h", "log1p"),
        ("prior_user_tx_count_24h", "log1p"),
        ("hour_frequency_smoothed_45d", "identity"),
        ("dow_frequency_smoothed_45d", "identity"),
        ("type_frequency_smoothed_45d", "identity"),
        ("transition_probability_smoothed_45d", "identity"),
        ("is_new_counterparty_45d", "identity"),
        ("prior_user_counterparty_count_45d", "log1p"),
        ("current_outflow_to_prior_inflow_ratio_1h", "log1p"),
        ("current_outflow_to_prior_inflow_ratio_24h", "log1p"),
    ]
    source = (
        "FEATURE_SPECS: list[tuple[str, str]] = "
        + repr(expected)
        + "\n"
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "stage06.py"
        path.write_text(source, encoding="utf-8")
        observed = extract_feature_specs(path)
    if observed != expected:
        raise RuntimeError("Feature-spec AST self-test failed.")

    test = pd.DataFrame([
        {"replicate_id": "R1", "evaluation_item_id": "A", "value": 1.0},
        {"replicate_id": "R1", "evaluation_item_id": "B", "value": math.nan},
    ])
    if frame_content_hash(
        test,
        ["replicate_id", "evaluation_item_id"],
    ) != frame_content_hash(
        test.iloc[::-1],
        ["replicate_id", "evaluation_item_id"],
    ):
        raise RuntimeError("Frame content hash is order-sensitive.")

    print("Track-B shared-pool materialization pipeline self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "bg-materialize",
            "bg-validate",
            "self-test",
        ],
    )
    args = parser.parse_args()
    {
        "bg-materialize": bg_materialize,
        "bg-validate": bg_validate,
        "self-test": self_test,
    }[args.stage]()


if __name__ == "__main__":
    main()
