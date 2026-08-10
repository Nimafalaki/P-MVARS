#!/usr/bin/env python3
from __future__ import annotations

import bisect
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


ROOT = Path.home() / "nima" / "ist"
JOURNAL = ROOT / "journal_v1_0"

PROTOCOL = (
    JOURNAL
    / "protocols"
    / "benchmark_v3_preregistered_protocol_v1_2.json"
)
MATRIX = (
    JOURNAL
    / "protocols"
    / "benchmark_v3_frozen_contract_matrix_v1_0.json"
)
ROUTE_CONTRACT = (
    JOURNAL
    / "protocols"
    / "benchmark_v3_uncensored_route_solver_contract_v1_0.json"
)
PARTITION = (
    JOURNAL
    / "protocols"
    / "benchmark_v3_user_partition_v1_0.csv"
)
PARTITION_MANIFEST = (
    JOURNAL
    / "protocols"
    / "benchmark_v3_user_partition_v1_0.json"
)
ELIGIBLE_DATES = (
    JOURNAL
    / "protocols"
    / "benchmark_v3_eligible_dates_v1_0.csv"
)
ROUTE_CONTRACT_VALIDATION = (
    JOURNAL
    / "reports"
    / "phase1d6d_uncensored_route_solver_contract_validation.json"
)
STAGE03 = (
    ROOT
    / "outputs"
    / "03_view_scores"
    / "transactions_view_scores.csv.gz"
)
S08_ANALYTICAL_PLANS = (
    JOURNAL
    / "outputs"
    / "phase1d5e_r1_s08_corrected_easy_diagnostic_v1_1"
    / "s08_corrected_candidate_plans.csv.gz"
)
REAL_ROW_REPLAY_CSV = (
    JOURNAL
    / "outputs"
    / "phase1d6e_r2_shared_strictly_causal_core_v1_0_2"
    / "real_row_replay_parity.csv.gz"
)
REAL_ROW_REPLAY_SUMMARY_CSV = (
    JOURNAL
    / "tables"
    / "phase1d6e_r2_real_row_replay_summary.csv"
)
GOLDEN_FIXTURES_JSON = (
    JOURNAL
    / "outputs"
    / "phase1d6e_r2_shared_strictly_causal_core_v1_0_2"
    / "golden_contract_fixtures.json"
)

CANONICAL_CANDIDATES = [
    ROOT
    / "outputs"
    / "01_data_audit"
    / "transactions_canonical.csv.gz",
    ROOT
    / "outputs"
    / "conference_test1_v2_5"
    / "final_run_20260714_234055"
    / "01_data_audit"
    / "transactions_canonical.csv.gz",
]

FORMULA_PARITY_CSV = (
    JOURNAL
    / "tables"
    / "phase1d6e_r2_shared_core_formula_parity.csv"
)
UNIT_TESTS_CSV = (
    JOURNAL
    / "tables"
    / "phase1d6e_r2_shared_core_unit_tests.csv"
)
REPRESENTATIVE_EVALUATION_JSON = (
    JOURNAL
    / "outputs"
    / "phase1d6e_r2_shared_strictly_causal_core_v1_0_2"
    / "representative_plan_evaluation_v1_0_2.json"
)
REPORT_JSON = (
    JOURNAL
    / "reports"
    / "phase1d6e_r2_shared_strictly_causal_solver_core.json"
)
REPORT_TXT = (
    JOURNAL
    / "reports"
    / "phase1d6e_r2_shared_strictly_causal_solver_core.txt"
)

TRUE_VALUES = {"true", "1", "yes", "y", "t"}
EPS = 1e-12

LOOKBACK_45D_NS = int(pd.Timedelta(days=45).value)
LOOKBACK_24H_NS = int(pd.Timedelta(hours=24).value)
LOOKBACK_6H_NS = int(pd.Timedelta(hours=6).value)
LOOKBACK_1H_NS = int(pd.Timedelta(hours=1).value)
LOOKBACK_15M_NS = int(pd.Timedelta(minutes=15).value)
MINUTE_NS = int(pd.Timedelta(minutes=1).value)

SCORE_THRESHOLD = 0.75
CONFIDENCE_THRESHOLD = 0.60
UNUSUAL_HOUR_RARITY_THRESHOLD = 0.65

MIN_USER_TYPE = 10
MIN_GLOBAL_TYPE = 50
MIN_USER_GROUP = 15

OUTGOING_TRANSFER_TYPES = {"transfer", "card_to_card"}
OUTGOING_TRANSFER_GROUPS = {
    "outgoing_transfer",
    "transfer",
    "card_to_card",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(
        f"Object of type {value.__class__.__name__} "
        "is not JSON serializable"
    )


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            indent=2,
            ensure_ascii=False,
            default=json_default,
            sort_keys=True,
        )
        handle.write("\n")


def canonical_json_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=json_default,
    ).encode("utf-8")
    return sha256_bytes(payload)


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin(TRUE_VALUES)
        .fillna(False)
    )


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(math.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").astype(float)


def require_columns(
    frame: pd.DataFrame,
    columns: Iterable[str],
    source: str,
) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise KeyError(
            f"{source} is missing required columns: {missing}"
        )


def normalize_label(value: Any) -> str:
    return str(value).strip().lower()


def clip01_scalar(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def surprise_scalar(probability: float) -> float:
    if not math.isfinite(probability) or probability <= 0:
        return math.nan
    clipped = min(1.0, max(EPS, probability))
    surprise = -math.log(clipped)
    return clip01_scalar(
        1.0 - math.exp(-surprise / 3.0)
    )


def bounded_log_scalar(value: float, scale: float) -> float:
    if not math.isfinite(value) or value < 0:
        return math.nan
    return clip01_scalar(
        1.0 - math.exp(-value / scale)
    )


def history_confidence(
    count: int,
    target_count: float = 100.0,
) -> float:
    return clip01_scalar(
        math.log1p(max(0, count))
        / math.log1p(target_count)
    )


def count_confidence(
    count: int,
    target_count: float = 50.0,
) -> float:
    return clip01_scalar(
        math.log1p(max(0, count))
        / math.log1p(target_count)
    )


def quantile_sorted(
    values: np.ndarray,
    q: float,
) -> float:
    if values.size == 0:
        return math.nan
    return float(
        np.quantile(values, q, method="linear")
    )


def immutable_array(
    values: Sequence[Any],
    dtype: Any | None = None,
) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    array.setflags(write=False)
    return array


def normalize_view(value: Any) -> str:
    text = normalize_label(value)
    aliases = {
        "transaction_type": "type",
        "transaction-type": "type",
        "fund_flow": "flow",
        "fund-flow": "flow",
        "strong_temporal": "temporal",
        "temporal_strong": "temporal",
    }
    return aliases.get(text, text)


@dataclass(frozen=True)
class HypotheticalEvent:
    event_time: pd.Timestamp
    type_label: str
    transaction_group: str
    direction: str
    amount_abs: float
    role: str = "precursor"

    def normalized(self) -> "HypotheticalEvent":
        return HypotheticalEvent(
            event_time=pd.Timestamp(self.event_time),
            type_label=normalize_label(self.type_label),
            transaction_group=normalize_label(
                self.transaction_group
            ),
            direction=normalize_label(self.direction),
            amount_abs=float(self.amount_abs),
            role=normalize_label(self.role),
        )


@dataclass(frozen=True)
class PlanSpec:
    scenario_id: str
    user_token: str
    target_event_time: pd.Timestamp
    target_type_label: str
    target_transaction_group: str
    target_direction: str
    target_amount_abs: float
    precursors: tuple[HypotheticalEvent, ...] = ()

    def normalized(self) -> "PlanSpec":
        precursors = tuple(
            sorted(
                (
                    event.normalized()
                    for event in self.precursors
                ),
                key=lambda item: (
                    item.event_time.value,
                    item.type_label,
                    item.transaction_group,
                    item.direction,
                    item.amount_abs,
                ),
            )
        )
        return PlanSpec(
            scenario_id=str(self.scenario_id).strip().upper(),
            user_token=str(self.user_token),
            target_event_time=pd.Timestamp(
                self.target_event_time
            ),
            target_type_label=normalize_label(
                self.target_type_label
            ),
            target_transaction_group=normalize_label(
                self.target_transaction_group
            ),
            target_direction=normalize_label(
                self.target_direction
            ),
            target_amount_abs=float(
                self.target_amount_abs
            ),
            precursors=precursors,
        )


@dataclass(frozen=True)
class UserHistory:
    user_token: str
    times_ns: np.ndarray
    types: np.ndarray
    groups: np.ndarray
    directions: np.ndarray
    amounts: np.ndarray
    logs: np.ndarray
    hours: np.ndarray
    dows: np.ndarray
    source_row_ids: np.ndarray
    record_ids: np.ndarray
    occupied_ns: frozenset[int]
    batch_times_ns: np.ndarray
    batch_unique_types: tuple[str | None, ...]


@dataclass(frozen=True)
class ReferenceSeries:
    times_ns: np.ndarray
    logs: np.ndarray


@dataclass(frozen=True)
class DevelopmentContext:
    development_users: frozenset[str]
    confirmatory_users: frozenset[str]
    eligible_dates: frozenset[pd.Timestamp]
    canonical_path: Path
    user_histories: dict[str, UserHistory]
    global_type_references: dict[str, ReferenceSeries]
    canonical_records: dict[str, dict[str, Any]]
    scenario_contracts: dict[str, dict[str, Any]]
    explicit_difficulty_basis: dict[str, tuple[str, ...]]
    search_registry: dict[str, dict[str, Any]]
    registered_precursor_patterns: dict[str, tuple[int, ...]]
    source_hashes: dict[str, str]


def history_hash(history: UserHistory) -> str:
    digest = hashlib.sha256()
    for array in [
        history.times_ns,
        history.types,
        history.groups,
        history.directions,
        history.amounts,
        history.logs,
        history.hours,
        history.dows,
        history.source_row_ids,
        history.record_ids,
        history.batch_times_ns,
    ]:
        digest.update(
            np.ascontiguousarray(array).tobytes()
        )
    digest.update(
        json.dumps(
            list(history.batch_unique_types),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(
        json.dumps(
            sorted(history.occupied_ns),
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return digest.hexdigest()


def build_user_history(
    user_token: str,
    frame: pd.DataFrame,
) -> UserHistory:
    group = frame.loc[
        frame["user_token"]
        .astype(str)
        .eq(user_token)
    ].copy()
    group = group.sort_values(
        [
            "event_time",
            "source_row_id",
            "record_id",
        ],
        kind="mergesort",
    )

    times = pd.to_datetime(
        group["event_time"],
        errors="raise",
    ).to_numpy(dtype="datetime64[ns]")
    times_ns = times.astype("int64")
    types = (
        group["type_label"]
        .astype(str)
        .str.lower()
        .to_numpy(dtype=object)
    )
    groups = (
        group["transaction_group"]
        .astype(str)
        .str.lower()
        .to_numpy(dtype=object)
    )
    directions = (
        group["direction"]
        .astype(str)
        .str.lower()
        .to_numpy(dtype=object)
    )
    amounts = pd.to_numeric(
        group["abs_amount"],
        errors="raise",
    ).to_numpy(dtype=float)
    logs = np.log1p(amounts)
    hours = (
        pd.DatetimeIndex(times)
        .hour
        .to_numpy(dtype=np.int16)
    )
    dows = (
        pd.DatetimeIndex(times)
        .dayofweek
        .to_numpy(dtype=np.int8)
    )
    source_row_ids = (
        group["source_row_id"]
        .astype(str)
        .to_numpy(dtype=object)
    )
    record_ids = (
        group["record_id"]
        .astype(str)
        .to_numpy(dtype=object)
    )

    batch_times: list[int] = []
    batch_unique_types: list[str | None] = []

    start = 0
    while start < len(group):
        end = start + 1
        while (
            end < len(group)
            and times_ns[end] == times_ns[start]
        ):
            end += 1
        unique_types = sorted(
            set(types[start:end].tolist())
        )
        batch_times.append(int(times_ns[start]))
        batch_unique_types.append(
            unique_types[0]
            if len(unique_types) == 1
            else None
        )
        start = end

    return UserHistory(
        user_token=user_token,
        times_ns=immutable_array(
            times_ns,
            dtype=np.int64,
        ),
        types=immutable_array(
            types,
            dtype=object,
        ),
        groups=immutable_array(
            groups,
            dtype=object,
        ),
        directions=immutable_array(
            directions,
            dtype=object,
        ),
        amounts=immutable_array(
            amounts,
            dtype=float,
        ),
        logs=immutable_array(
            logs,
            dtype=float,
        ),
        hours=immutable_array(
            hours,
            dtype=np.int16,
        ),
        dows=immutable_array(
            dows,
            dtype=np.int8,
        ),
        source_row_ids=immutable_array(
            source_row_ids,
            dtype=object,
        ),
        record_ids=immutable_array(
            record_ids,
            dtype=object,
        ),
        occupied_ns=frozenset(
            int(value)
            for value in times_ns.tolist()
        ),
        batch_times_ns=immutable_array(
            batch_times,
            dtype=np.int64,
        ),
        batch_unique_types=tuple(
            batch_unique_types
        ),
    )


def build_global_type_references(
    canonical_development: pd.DataFrame,
) -> dict[str, ReferenceSeries]:
    references: dict[str, ReferenceSeries] = {}
    for type_label, group in canonical_development.groupby(
        canonical_development[
            "type_label"
        ].astype(str).str.lower(),
        sort=True,
    ):
        ordered = group.sort_values(
            [
                "event_time",
                "source_row_id",
                "record_id",
            ],
            kind="mergesort",
        )
        times_ns = (
            pd.to_datetime(
                ordered["event_time"],
                errors="raise",
            )
            .to_numpy(dtype="datetime64[ns]")
            .astype("int64")
        )
        logs = np.log1p(
            pd.to_numeric(
                ordered["abs_amount"],
                errors="raise",
            ).to_numpy(dtype=float)
        )
        references[str(type_label)] = ReferenceSeries(
            times_ns=immutable_array(
                times_ns,
                dtype=np.int64,
            ),
            logs=immutable_array(
                logs,
                dtype=float,
            ),
        )
    return references


def resolve_canonical_path() -> Path:
    for candidate in CANONICAL_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate transactions_canonical.csv.gz."
    )


def load_development_context() -> DevelopmentContext:
    required_paths = [
        PROTOCOL,
        MATRIX,
        ROUTE_CONTRACT,
        PARTITION,
        PARTITION_MANIFEST,
        ELIGIBLE_DATES,
        ROUTE_CONTRACT_VALIDATION,
        STAGE03,
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file is missing: {path}"
            )

    protocol = load_json(PROTOCOL)
    matrix = load_json(MATRIX)
    route_contract = load_json(ROUTE_CONTRACT)
    partition_manifest = load_json(
        PARTITION_MANIFEST
    )
    route_validation = load_json(
        ROUTE_CONTRACT_VALIDATION
    )

    if protocol.get("protocol_version") != "1.2.0":
        raise RuntimeError(
            "Protocol must be v1.2.0."
        )
    if matrix.get("matrix_version") != "1.0.0":
        raise RuntimeError(
            "Contract matrix must be v1.0.0."
        )
    if route_contract.get(
        "contract_version"
    ) != "1.0.0":
        raise RuntimeError(
            "Route-solver contract must be v1.0.0."
        )
    if partition_manifest.get("status") != "FROZEN":
        raise RuntimeError(
            "User partition must be frozen."
        )
    if route_validation.get(
        "validation_status"
    ) != "PASS":
        raise RuntimeError(
            "Route-solver contract validation must PASS."
        )

    partition = pd.read_csv(
        PARTITION,
        low_memory=False,
    )
    require_columns(
        partition,
        ["user_token", "partition"],
        "Frozen partition",
    )
    development_users = frozenset(
        partition.loc[
            partition["partition"]
            .astype(str)
            .eq("development"),
            "user_token",
        ].astype(str)
    )
    confirmatory_users = frozenset(
        partition.loc[
            partition["partition"]
            .astype(str)
            .eq("confirmatory"),
            "user_token",
        ].astype(str)
    )
    if (
        len(development_users) != 100
        or len(confirmatory_users) != 100
        or bool(
            development_users
            & confirmatory_users
        )
    ):
        raise RuntimeError(
            "Invalid frozen 100/100 partition."
        )

    eligible_table = pd.read_csv(
        ELIGIBLE_DATES,
        low_memory=False,
    )
    require_columns(
        eligible_table,
        ["eligible_date"],
        "Eligible-date registry",
    )
    eligible_dates = frozenset(
        pd.Timestamp(value).normalize()
        for value in pd.to_datetime(
            eligible_table["eligible_date"],
            errors="raise",
        )
    )
    if len(eligible_dates) != 28:
        raise RuntimeError(
            "Exactly 28 eligible dates are required."
        )

    canonical_path = resolve_canonical_path()
    canonical = pd.read_csv(
        canonical_path,
        compression="infer",
        low_memory=False,
        parse_dates=["event_time"],
    )
    require_columns(
        canonical,
        [
            "record_id",
            "source_row_id",
            "user_token",
            "event_time",
            "abs_amount",
            "direction",
            "type_label",
            "transaction_group",
        ],
        "Canonical input",
    )

    canonical["type_label"] = (
        canonical["type_label"]
        .astype(str)
        .str.lower()
    )
    canonical["transaction_group"] = (
        canonical["transaction_group"]
        .astype(str)
        .str.lower()
    )
    canonical["direction"] = (
        canonical["direction"]
        .astype(str)
        .str.lower()
    )

    # Mandatory partition-first filtering: confirmatory rows are removed
    # before user histories, global references, or scenario logic exist.
    canonical_development = canonical.loc[
        canonical["user_token"]
        .astype(str)
        .isin(development_users)
    ].copy()

    if canonical_development[
        "user_token"
    ].astype(str).isin(confirmatory_users).any():
        raise RuntimeError(
            "Confirmatory rows leaked after "
            "development-first filtering."
        )

    canonical_development = (
        canonical_development.sort_values(
            [
                "event_time",
                "source_row_id",
                "record_id",
            ],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    user_histories = {
        user_token: build_user_history(
            user_token,
            canonical_development,
        )
        for user_token in sorted(
            development_users
        )
    }
    global_type_references = (
        build_global_type_references(
            canonical_development
        )
    )

    if canonical_development["record_id"].astype(str).duplicated().any():
        raise RuntimeError(
            "Canonical development record_id values must be unique."
        )
    canonical_records = {
        str(row.record_id): {
            "record_id": str(row.record_id),
            "source_row_id": str(row.source_row_id),
            "user_token": str(row.user_token),
            "event_time": pd.Timestamp(row.event_time),
            "abs_amount": float(row.abs_amount),
            "direction": normalize_label(row.direction),
            "type_label": normalize_label(row.type_label),
            "transaction_group": normalize_label(row.transaction_group),
        }
        for row in canonical_development[
            [
                "record_id",
                "source_row_id",
                "user_token",
                "event_time",
                "abs_amount",
                "direction",
                "type_label",
                "transaction_group",
            ]
        ].itertuples(index=False)
    }

    registered_precursor_patterns = {
        str(pattern_id): tuple(int(value) for value in offsets)
        for pattern_id, offsets in route_contract[
            "precursor_pattern_set"
        ].items()
    }
    for pattern_id, offsets in registered_precursor_patterns.items():
        if (
            len(offsets) != 5
            or len(set(offsets)) != 5
            or not all(0 < value < 60 for value in offsets)
        ):
            raise RuntimeError(
                f"Invalid frozen precursor pattern {pattern_id}: {offsets}"
            )

    scenario_contracts = {
        str(item["scenario_id"]): item
        for item in matrix.get(
            "scenario_contracts",
            []
        )
    }
    if set(scenario_contracts) != {
        f"S{number:02d}"
        for number in range(1, 9)
    }:
        raise RuntimeError(
            "Frozen matrix scenario registry is incomplete."
        )

    explicit_basis = {
        str(scenario_id): tuple(
            normalize_view(view)
            for view in views
        )
        for scenario_id, views in (
            route_contract[
                "explicit_difficulty_basis"
            ].items()
        )
    }
    search_registry = {
        str(scenario_id): dict(value)
        for scenario_id, value in (
            route_contract[
                "scenario_search_registry"
            ].items()
        )
    }

    source_hashes = {
        "protocol_sha256": sha256_file(PROTOCOL),
        "contract_matrix_sha256": sha256_file(
            MATRIX
        ),
        "route_contract_sha256": sha256_file(
            ROUTE_CONTRACT
        ),
        "partition_sha256": sha256_file(
            PARTITION
        ),
        "eligible_dates_sha256": sha256_file(
            ELIGIBLE_DATES
        ),
        "canonical_sha256": sha256_file(
            canonical_path
        ),
        "stage03_sha256": sha256_file(
            STAGE03
        ),
    }

    return DevelopmentContext(
        development_users=development_users,
        confirmatory_users=confirmatory_users,
        eligible_dates=eligible_dates,
        canonical_path=canonical_path,
        user_histories=user_histories,
        global_type_references=(
            global_type_references
        ),
        canonical_records=canonical_records,
        scenario_contracts=scenario_contracts,
        explicit_difficulty_basis=(
            explicit_basis
        ),
        search_registry=search_registry,
        registered_precursor_patterns=(
            registered_precursor_patterns
        ),
        source_hashes=source_hashes,
    )


def strict_window_indices(
    times_ns: np.ndarray,
    target_ns: int,
    lookback_ns: int,
) -> tuple[int, int]:
    left = int(
        np.searchsorted(
            times_ns,
            target_ns - lookback_ns,
            side="left",
        )
    )
    right = int(
        np.searchsorted(
            times_ns,
            target_ns,
            side="left",
        )
    )
    return left, right


def real_rows_before_target(
    history: UserHistory,
    target_ns: int,
    lookback_ns: int,
) -> slice:
    left, right = strict_window_indices(
        history.times_ns,
        target_ns,
        lookback_ns,
    )
    return slice(left, right)


def amount_score_from_reference(
    amount_abs: float,
    sorted_log_values: np.ndarray,
) -> dict[str, float]:
    if (
        sorted_log_values.size == 0
        or not math.isfinite(amount_abs)
        or amount_abs <= 0
    ):
        return {
            "score": math.nan,
            "robust_z": math.nan,
            "percentile": math.nan,
            "median_log": math.nan,
            "iqr_log": math.nan,
        }

    current_log = math.log1p(float(amount_abs))
    q1 = quantile_sorted(
        sorted_log_values,
        0.25,
    )
    median = quantile_sorted(
        sorted_log_values,
        0.50,
    )
    q3 = quantile_sorted(
        sorted_log_values,
        0.75,
    )
    iqr = q3 - q1

    rank_right = bisect.bisect_right(
        sorted_log_values.tolist(),
        current_log,
    )
    percentile = (
        rank_right - 0.5
    ) / len(sorted_log_values)
    percentile = clip01_scalar(percentile)
    tail_distance = clip01_scalar(
        2.0 * abs(percentile - 0.5)
    )

    robust_scale = iqr / 1.349
    if robust_scale > EPS:
        robust_z = abs(
            (current_log - median)
            / robust_scale
        )
        z_component = bounded_log_scalar(
            robust_z,
            3.0,
        )
        score = (
            0.70 * z_component
            + 0.30 * tail_distance
        )
    else:
        robust_z = math.nan
        score = tail_distance

    return {
        "score": clip01_scalar(score),
        "robust_z": robust_z,
        "percentile": percentile,
        "median_log": median,
        "iqr_log": iqr,
    }


def get_synthetic_before(
    precursors: Sequence[HypotheticalEvent],
    target_time: pd.Timestamp,
) -> list[HypotheticalEvent]:
    return [
        event.normalized()
        for event in precursors
        if pd.Timestamp(event.event_time)
        < target_time
    ]


def collect_user_type_logs(
    history: UserHistory,
    target_ns: int,
    target_type: str,
    synthetic_before: Sequence[
        HypotheticalEvent
    ],
) -> np.ndarray:
    window = real_rows_before_target(
        history,
        target_ns,
        LOOKBACK_45D_NS,
    )
    values = history.logs[window][
        history.types[window]
        == target_type
    ]
    additions = [
        math.log1p(event.amount_abs)
        for event in synthetic_before
        if (
            event.type_label == target_type
            and event.amount_abs > 0
        )
    ]
    if additions:
        values = np.concatenate(
            [
                np.asarray(values, dtype=float),
                np.asarray(
                    additions,
                    dtype=float,
                ),
            ]
        )
    return np.sort(
        np.asarray(values, dtype=float)
    )


def collect_user_group_logs(
    history: UserHistory,
    target_ns: int,
    target_group: str,
    synthetic_before: Sequence[
        HypotheticalEvent
    ],
) -> np.ndarray:
    window = real_rows_before_target(
        history,
        target_ns,
        LOOKBACK_45D_NS,
    )
    values = history.logs[window][
        history.groups[window]
        == target_group
    ]
    additions = [
        math.log1p(event.amount_abs)
        for event in synthetic_before
        if (
            event.transaction_group
            == target_group
            and event.amount_abs > 0
        )
    ]
    if additions:
        values = np.concatenate(
            [
                np.asarray(values, dtype=float),
                np.asarray(
                    additions,
                    dtype=float,
                ),
            ]
        )
    return np.sort(
        np.asarray(values, dtype=float)
    )


def collect_global_type_logs(
    context: DevelopmentContext,
    target_ns: int,
    target_type: str,
    synthetic_before: Sequence[
        HypotheticalEvent
    ],
) -> np.ndarray:
    reference = context.global_type_references.get(
        target_type
    )
    if reference is None:
        values = np.asarray([], dtype=float)
    else:
        left, right = strict_window_indices(
            reference.times_ns,
            target_ns,
            LOOKBACK_45D_NS,
        )
        values = reference.logs[left:right]

    additions = [
        math.log1p(event.amount_abs)
        for event in synthetic_before
        if (
            event.type_label == target_type
            and event.amount_abs > 0
        )
    ]
    if additions:
        values = np.concatenate(
            [
                np.asarray(values, dtype=float),
                np.asarray(
                    additions,
                    dtype=float,
                ),
            ]
        )
    return np.sort(
        np.asarray(values, dtype=float)
    )


def compute_amount_state(
    context: DevelopmentContext,
    history: UserHistory,
    target_time: pd.Timestamp,
    target_type: str,
    target_group: str,
    target_amount_abs: float,
    synthetic_before: Sequence[
        HypotheticalEvent
    ],
) -> dict[str, Any]:
    target_ns = int(target_time.value)

    user_type_logs = collect_user_type_logs(
        history,
        target_ns,
        target_type,
        synthetic_before,
    )
    if len(user_type_logs) >= MIN_USER_TYPE:
        reference_logs = user_type_logs
        reference_source = "user_type"
    else:
        global_type_logs = collect_global_type_logs(
            context,
            target_ns,
            target_type,
            synthetic_before,
        )
        if len(global_type_logs) >= MIN_GLOBAL_TYPE:
            reference_logs = global_type_logs
            reference_source = "global_type_development_only"
        else:
            user_group_logs = collect_user_group_logs(
                history,
                target_ns,
                target_group,
                synthetic_before,
            )
            if len(user_group_logs) >= MIN_USER_GROUP:
                reference_logs = user_group_logs
                reference_source = "user_group"
            else:
                reference_logs = np.asarray(
                    [],
                    dtype=float,
                )
                reference_source = "unavailable"

    metrics = amount_score_from_reference(
        target_amount_abs,
        reference_logs,
    )
    confidence = count_confidence(
        len(reference_logs),
        50.0,
    )
    available = (
        len(reference_logs) > 0
        and math.isfinite(metrics["score"])
    )
    high = bool(
        available
        and metrics["score"]
        >= SCORE_THRESHOLD
        and confidence
        >= CONFIDENCE_THRESHOLD
    )

    return {
        "available": available,
        "score": metrics["score"],
        "confidence": confidence,
        "high": high,
        "reference_source": reference_source,
        "reference_count": int(
            len(reference_logs)
        ),
        "robust_z": metrics["robust_z"],
        "percentile": metrics["percentile"],
        "median_log": metrics["median_log"],
        "iqr_log": metrics["iqr_log"],
    }


def combined_user_event_rows(
    history: UserHistory,
    target_time: pd.Timestamp,
    synthetic_before: Sequence[
        HypotheticalEvent
    ],
    lookback_ns: int,
) -> list[dict[str, Any]]:
    target_ns = int(target_time.value)
    left, right = strict_window_indices(
        history.times_ns,
        target_ns,
        lookback_ns,
    )
    rows = [
        {
            "time_ns": int(
                history.times_ns[index]
            ),
            "type_label": str(
                history.types[index]
            ),
            "transaction_group": str(
                history.groups[index]
            ),
            "direction": str(
                history.directions[index]
            ),
            "amount_abs": float(
                history.amounts[index]
            ),
            "is_synthetic": False,
        }
        for index in range(left, right)
    ]
    rows.extend(
        {
            "time_ns": int(
                event.event_time.value
            ),
            "type_label": event.type_label,
            "transaction_group": (
                event.transaction_group
            ),
            "direction": event.direction,
            "amount_abs": event.amount_abs,
            "is_synthetic": True,
        }
        for event in synthetic_before
        if (
            target_ns - lookback_ns
            <= int(event.event_time.value)
            < target_ns
        )
    )
    rows.sort(
        key=lambda row: (
            row["time_ns"],
            row["is_synthetic"],
            row["type_label"],
            row["transaction_group"],
            row["direction"],
            row["amount_abs"],
        )
    )
    return rows


def compute_temporal_state(
    history: UserHistory,
    target_time: pd.Timestamp,
    synthetic_before: Sequence[
        HypotheticalEvent
    ],
    same_timestamp_ambiguous: bool = False,
) -> dict[str, Any]:
    target_ns = int(target_time.value)
    rows45 = combined_user_event_rows(
        history,
        target_time,
        synthetic_before,
        LOOKBACK_45D_NS,
    )
    n_user = len(rows45)

    target_hour = int(target_time.hour)
    target_dow = int(target_time.dayofweek)

    hour_count = sum(
        pd.Timestamp(
            row["time_ns"],
            unit="ns",
        ).hour
        == target_hour
        for row in rows45
    )
    dow_count = sum(
        pd.Timestamp(
            row["time_ns"],
            unit="ns",
        ).dayofweek
        == target_dow
        for row in rows45
    )

    hour_frequency = (
        hour_count + 1.0
    ) / (n_user + 24.0)
    dow_frequency = (
        dow_count + 1.0
    ) / (n_user + 7.0)
    hour_rarity = surprise_scalar(
        hour_frequency
    )
    dow_rarity = surprise_scalar(
        dow_frequency
    )

    prior_times_ns = [
        row["time_ns"]
        for row in rows45
    ]
    if prior_times_ns:
        gap_hours = (
            target_ns - max(prior_times_ns)
        ) / float(LOOKBACK_1H_NS)
        rapid_gap = clip01_scalar(
            math.exp(
                -max(0.0, gap_hours)
                / 0.50
            )
        )
    else:
        gap_hours = math.nan
        rapid_gap = math.nan

    def count_window(window_ns: int) -> int:
        return sum(
            target_ns - window_ns
            <= row["time_ns"]
            < target_ns
            for row in rows45
        )

    prior_15m = count_window(
        LOOKBACK_15M_NS
    )
    prior_1h = count_window(
        LOOKBACK_1H_NS
    )
    prior_6h = count_window(
        LOOKBACK_6H_NS
    )

    horizon_hours = 45.0 * 24.0
    expected_15m = max(
        n_user * 0.25 / horizon_hours,
        1.0,
    )
    expected_1h = max(
        n_user * 1.0 / horizon_hours,
        1.0,
    )
    expected_6h = max(
        n_user * 6.0 / horizon_hours,
        1.0,
    )

    intensity_15m = (
        prior_15m + 1.0
    ) / expected_15m
    intensity_1h = (
        prior_1h + 1.0
    ) / expected_1h
    intensity_6h = (
        prior_6h + 1.0
    ) / expected_6h

    def intensity_component(
        intensity: float,
    ) -> float:
        excess = max(
            0.0,
            intensity - 1.0,
        )
        return clip01_scalar(
            1.0
            - math.exp(
                -excess / 3.0
            )
        )

    burst = max(
        intensity_component(
            intensity_15m
        ),
        intensity_component(
            intensity_1h
        ),
        intensity_component(
            intensity_6h
        ),
    )
    clock_rarity = (
        0.70 * hour_rarity
        + 0.30 * dow_rarity
    )

    if math.isfinite(rapid_gap):
        score = (
            0.40 * clock_rarity
            + 0.30 * rapid_gap
            + 0.30 * burst
        )
    else:
        score = math.nan

    confidence = history_confidence(
        n_user,
        100.0,
    )
    available = math.isfinite(score)
    high = bool(
        available
        and score >= SCORE_THRESHOLD
        and confidence
        >= CONFIDENCE_THRESHOLD
    )
    unusual_hour = bool(
        math.isfinite(hour_rarity)
        and hour_rarity
        >= UNUSUAL_HOUR_RARITY_THRESHOLD
    )
    strong = bool(
        high
        and unusual_hour
        and not same_timestamp_ambiguous
    )

    return {
        "available": available,
        "score": (
            clip01_scalar(score)
            if math.isfinite(score)
            else math.nan
        ),
        "confidence": confidence,
        "high": high,
        "strong": strong,
        "unusual_hour": unusual_hour,
        "same_timestamp_ambiguous": bool(
            same_timestamp_ambiguous
        ),
        "hour_rarity": hour_rarity,
        "dow_rarity": dow_rarity,
        "rapid_gap": rapid_gap,
        "burst_score": burst,
        "hour_frequency": hour_frequency,
        "dow_frequency": dow_frequency,
        "hours_since_prior_user_tx": (
            gap_hours
        ),
        "prior_user_tx_count_45d": n_user,
        "prior_user_tx_count_15m": (
            prior_15m
        ),
        "prior_user_tx_count_1h": prior_1h,
        "prior_user_tx_count_6h": prior_6h,
    }


def real_batches_in_interval(
    history: UserHistory,
    start_ns: int,
    end_ns: int,
) -> list[tuple[int, str | None]]:
    left = int(
        np.searchsorted(
            history.batch_times_ns,
            start_ns,
            side="left",
        )
    )
    right = int(
        np.searchsorted(
            history.batch_times_ns,
            end_ns,
            side="left",
        )
    )
    return [
        (
            int(history.batch_times_ns[index]),
            history.batch_unique_types[index],
        )
        for index in range(left, right)
    ]


def last_batch_state_before(
    history: UserHistory,
    time_ns: int,
) -> str | None:
    index = int(
        np.searchsorted(
            history.batch_times_ns,
            time_ns,
            side="left",
        )
        - 1
    )
    if index < 0:
        return None
    return history.batch_unique_types[index]


def compute_type_state(
    history: UserHistory,
    target_time: pd.Timestamp,
    target_type: str,
    synthetic_before: Sequence[
        HypotheticalEvent
    ],
    same_timestamp_ambiguous: bool = False,
) -> dict[str, Any]:
    target_ns = int(target_time.value)
    window_start_ns = (
        target_ns - LOOKBACK_45D_NS
    )

    rows45 = combined_user_event_rows(
        history,
        target_time,
        synthetic_before,
        LOOKBACK_45D_NS,
    )
    type_counts: dict[str, int] = {}
    for row in rows45:
        label = str(row["type_label"])
        type_counts[label] = (
            type_counts.get(label, 0) + 1
        )

    n_user = len(rows45)
    distinct_count = len(type_counts)
    target_count = int(
        type_counts.get(
            target_type,
            0,
        )
    )
    type_probability = (
        target_count + 1.0
    ) / (
        n_user
        + max(distinct_count, 1)
    )
    type_rarity = surprise_scalar(
        type_probability
    )

    synthetic_batches: dict[
        int,
        list[str],
    ] = {}
    for event in synthetic_before:
        event_ns = int(
            event.event_time.value
        )
        if (
            window_start_ns
            <= event_ns
            < target_ns
        ):
            synthetic_batches.setdefault(
                event_ns,
                [],
            ).append(event.type_label)

    timeline: dict[
        int,
        str | None,
    ] = {
        time_ns: unique_type
        for time_ns, unique_type in (
            real_batches_in_interval(
                history,
                window_start_ns,
                target_ns,
            )
        )
    }
    for time_ns, labels in (
        synthetic_batches.items()
    ):
        existing = timeline.get(time_ns)
        combined_labels = list(labels)
        if existing is not None:
            combined_labels.append(existing)
        elif time_ns in timeline:
            combined_labels.extend(
                ["__ambiguous_real_batch__"]
            )
        unique = set(combined_labels)
        timeline[time_ns] = (
            next(iter(unique))
            if len(unique) == 1
            else None
        )

    last_type = last_batch_state_before(
        history,
        window_start_ns,
    )
    transition_counts: dict[
        tuple[str, str],
        int,
    ] = {}
    source_counts: dict[str, int] = {}

    for time_ns in sorted(timeline):
        current_type = timeline[time_ns]
        if current_type is None:
            last_type = None
            continue
        if last_type is not None:
            source_counts[last_type] = (
                source_counts.get(
                    last_type,
                    0,
                )
                + 1
            )
            key = (
                last_type,
                current_type,
            )
            transition_counts[key] = (
                transition_counts.get(
                    key,
                    0,
                )
                + 1
            )
        last_type = current_type

    transition_feature_available = bool(
        last_type is not None
        and not same_timestamp_ambiguous
    )

    if transition_feature_available:
        source_count = int(
            source_counts.get(
                last_type,
                0,
            )
        )
        pair_count = int(
            transition_counts.get(
                (
                    last_type,
                    target_type,
                ),
                0,
            )
        )
        transition_probability = (
            pair_count + 1.0
        ) / (
            source_count
            + max(distinct_count, 1)
        )
        transition_rarity = (
            surprise_scalar(
                transition_probability
            )
        )
        score = (
            0.45 * type_rarity
            + 0.55
            * transition_rarity
        )
    else:
        source_count = 0
        pair_count = 0
        transition_probability = math.nan
        transition_rarity = math.nan
        score = type_rarity

    base_confidence = history_confidence(
        n_user,
        100.0,
    )
    confidence_factor = (
        1.0
        if transition_feature_available
        else 0.85
    )
    confidence = (
        base_confidence
        * confidence_factor
    )
    available = math.isfinite(score)
    high = bool(
        available
        and score >= SCORE_THRESHOLD
        and confidence
        >= CONFIDENCE_THRESHOLD
    )

    return {
        "available": available,
        "score": (
            clip01_scalar(score)
            if math.isfinite(score)
            else math.nan
        ),
        "confidence": confidence,
        "base_confidence": (
            base_confidence
        ),
        "confidence_factor": (
            confidence_factor
        ),
        "high": high,
        "type_probability": (
            type_probability
        ),
        "transition_probability": (
            transition_probability
        ),
        "type_rarity": type_rarity,
        "transition_rarity": (
            transition_rarity
        ),
        "transition_feature_available": (
            transition_feature_available
        ),
        "same_timestamp_ambiguous": bool(
            same_timestamp_ambiguous
        ),
        "transition_source_type": last_type,
        "transition_source_count": (
            source_count
        ),
        "transition_pair_count": pair_count,
        "prior_type_count": target_count,
        "prior_distinct_type_count": (
            distinct_count
        ),
    }


def flow_score_from_ratio_age(
    ratio: float,
    age_hours: float,
) -> float:
    if (
        not math.isfinite(ratio)
        or ratio <= 0
        or not math.isfinite(age_hours)
    ):
        return math.nan
    ratio_score = clip01_scalar(
        math.log2(
            max(EPS, ratio) / 0.50
        )
        / 4.0
    )
    recency = clip01_scalar(
        math.exp(
            -max(0.0, age_hours)
            / 6.0
        )
    )
    return clip01_scalar(
        ratio_score
        * (
            0.60
            + 0.40 * recency
        )
    )


def compute_flow_state(
    history: UserHistory,
    target_time: pd.Timestamp,
    target_type: str,
    target_group: str,
    target_direction: str,
    target_amount_abs: float,
    synthetic_before: Sequence[
        HypotheticalEvent
    ],
) -> dict[str, Any]:
    target_ns = int(target_time.value)
    rows24 = combined_user_event_rows(
        history,
        target_time,
        synthetic_before,
        LOOKBACK_24H_NS,
    )
    inflows24 = [
        row
        for row in rows24
        if row["direction"] == "inflow"
    ]
    inflows1 = [
        row
        for row in inflows24
        if (
            target_ns
            - LOOKBACK_1H_NS
            <= row["time_ns"]
            < target_ns
        )
    ]
    inflow_amount_24h = float(
        sum(
            row["amount_abs"]
            for row in inflows24
        )
    )
    inflow_amount_1h = float(
        sum(
            row["amount_abs"]
            for row in inflows1
        )
    )

    is_outflow = (
        target_direction == "outflow"
    )
    flow_domain = bool(
        target_type in OUTGOING_TRANSFER_TYPES
        or target_group in OUTGOING_TRANSFER_GROUPS
    )
    if inflow_amount_1h > 0:
        ratio = (
            target_amount_abs
            / inflow_amount_1h
        )
        ratio_source = "1h"
    elif inflow_amount_24h > 0:
        ratio = (
            target_amount_abs
            / inflow_amount_24h
        )
        ratio_source = "24h"
    else:
        ratio = math.nan
        ratio_source = "unavailable"

    if inflows24:
        last_inflow_ns = max(
            row["time_ns"]
            for row in inflows24
        )
        age_hours = (
            target_ns - last_inflow_ns
        ) / float(LOOKBACK_1H_NS)
    else:
        age_hours = math.nan

    score = (
        flow_score_from_ratio_age(
            ratio,
            age_hours,
        )
        if is_outflow and flow_domain
        else math.nan
    )

    window45 = real_rows_before_target(
        history,
        target_ns,
        LOOKBACK_45D_NS,
    )
    prior_count_45d = int(
        window45.stop - window45.start
        + len(
            [
                event
                for event in synthetic_before
                if (
                    target_ns
                    - LOOKBACK_45D_NS
                    <= int(
                        event.event_time.value
                    )
                    < target_ns
                )
            ]
        )
    )
    confidence = history_confidence(
        prior_count_45d,
        100.0,
    )
    available = bool(
        is_outflow
        and flow_domain
        and inflow_amount_24h > 0
        and math.isfinite(score)
    )
    high = bool(
        available
        and score >= SCORE_THRESHOLD
        and confidence
        >= CONFIDENCE_THRESHOLD
    )

    rapid_domain = flow_domain
    rapid = bool(
        rapid_domain
        and inflow_amount_1h > 0
        and math.isfinite(ratio)
        and ratio >= 0.90
        and math.isfinite(age_hours)
        and age_hours <= 1.0
    )

    return {
        "available": available,
        "flow_domain": flow_domain,
        "score": score,
        "confidence": confidence,
        "high": high,
        "ratio": ratio,
        "ratio_source": ratio_source,
        "prior_inflow_amount_1h": (
            inflow_amount_1h
        ),
        "prior_inflow_amount_24h": (
            inflow_amount_24h
        ),
        "hours_since_prior_inflow": (
            age_hours
        ),
        "rapid_cashout": rapid,
    }


def target_timestamp_free(
    history: UserHistory,
    target_time: pd.Timestamp,
) -> bool:
    return (
        int(target_time.value)
        not in history.occupied_ns
    )


def precursor_timestamps_valid(
    history: UserHistory,
    target_time: pd.Timestamp,
    precursors: Sequence[
        HypotheticalEvent
    ],
) -> tuple[bool, str]:
    normalized = [
        event.normalized()
        for event in precursors
    ]
    times_ns = [
        int(event.event_time.value)
        for event in normalized
    ]
    if len(times_ns) != len(set(times_ns)):
        return False, "DUPLICATE_PRECURSOR_TIMESTAMP"
    if any(
        time_ns in history.occupied_ns
        for time_ns in times_ns
    ):
        return False, "PRECURSOR_TIMESTAMP_OCCUPIED"
    if any(
        event.event_time
        >= target_time
        for event in normalized
    ):
        return False, "PRECURSOR_NOT_STRICTLY_BEFORE_TARGET"
    return True, "PASS"


def evaluate_precursor_amount_normality(
    context: DevelopmentContext,
    history: UserHistory,
    precursors: Sequence[
        HypotheticalEvent
    ],
) -> dict[str, Any]:
    normalized = sorted(
        (
            event.normalized()
            for event in precursors
        ),
        key=lambda event: event.event_time,
    )
    prior_synthetic: list[
        HypotheticalEvent
    ] = []
    rows: list[dict[str, Any]] = []

    for index, event in enumerate(
        normalized,
        start=1,
    ):
        amount_state = compute_amount_state(
            context=context,
            history=history,
            target_time=event.event_time,
            target_type=event.type_label,
            target_group=(
                event.transaction_group
            ),
            target_amount_abs=(
                event.amount_abs
            ),
            synthetic_before=(
                prior_synthetic
            ),
        )
        rows.append(
            {
                "precursor_index": index,
                "event_time": (
                    event.event_time
                ),
                "amount_score": (
                    amount_state["score"]
                ),
                "amount_confidence": (
                    amount_state[
                        "confidence"
                    ]
                ),
                "amount_high": (
                    amount_state["high"]
                ),
                "reference_source": (
                    amount_state[
                        "reference_source"
                    ]
                ),
            }
        )
        prior_synthetic.append(event)

    pass_flag = all(
        not bool(row["amount_high"])
        for row in rows
    )
    return {
        "pass": pass_flag,
        "rows": rows,
        "maximum_amount_score": (
            max(
                (
                    float(row["amount_score"])
                    for row in rows
                    if math.isfinite(
                        float(
                            row["amount_score"]
                        )
                    )
                ),
                default=math.nan,
            )
        ),
        "minimum_amount_confidence": (
            min(
                (
                    float(
                        row[
                            "amount_confidence"
                        ]
                    )
                    for row in rows
                ),
                default=math.nan,
            )
        ),
    }


def view_gate_value(
    view: str,
    amount_state: dict[str, Any],
    temporal_state: dict[str, Any],
    type_state: dict[str, Any],
    flow_state: dict[str, Any],
) -> bool:
    if view == "amount":
        return bool(amount_state["high"])
    if view == "temporal":
        return bool(temporal_state["strong"])
    if view == "type":
        return bool(type_state["high"])
    if view == "flow":
        return bool(flow_state["high"])
    raise KeyError(
        f"Unsupported evidence view: {view}"
    )


def view_score_value(
    view: str,
    amount_state: dict[str, Any],
    temporal_state: dict[str, Any],
    type_state: dict[str, Any],
    flow_state: dict[str, Any],
) -> float:
    mapping = {
        "amount": amount_state["score"],
        "temporal": temporal_state["score"],
        "type": type_state["score"],
        "flow": flow_state["score"],
    }
    value = float(mapping[view])
    return value


def precursor_offset_signature(
    target_time: pd.Timestamp,
    precursors: Sequence[HypotheticalEvent],
) -> tuple[int, ...] | None:
    offsets: list[int] = []
    target_ns = int(pd.Timestamp(target_time).value)
    for event in precursors:
        delta_ns = target_ns - int(
            pd.Timestamp(event.event_time).value
        )
        if (
            delta_ns <= 0
            or delta_ns % MINUTE_NS != 0
        ):
            return None
        offsets.append(
            int(delta_ns // MINUTE_NS)
        )
    return tuple(sorted(offsets, reverse=True))


def registered_precursor_pattern_id(
    context: DevelopmentContext,
    target_time: pd.Timestamp,
    precursors: Sequence[HypotheticalEvent],
) -> str | None:
    signature = precursor_offset_signature(
        target_time,
        precursors,
    )
    if signature is None:
        return None
    for pattern_id, offsets in (
        context.registered_precursor_patterns.items()
    ):
        if signature == tuple(offsets):
            return pattern_id
    return None


def evaluate_structural_contract(
    context: DevelopmentContext,
    plan: PlanSpec,
    history: UserHistory,
    precursor_normality: dict[str, Any],
    flow_state: dict[str, Any],
) -> tuple[bool, list[str]]:
    scenario = context.scenario_contracts[
        plan.scenario_id
    ]
    search = context.search_registry[
        plan.scenario_id
    ]
    reasons: list[str] = []

    if plan.target_event_time.normalize() not in (
        context.eligible_dates
    ):
        reasons.append(
            "TARGET_DATE_NOT_REGISTERED"
        )
    if not target_timestamp_free(
        history,
        plan.target_event_time,
    ):
        reasons.append(
            "TARGET_TIMESTAMP_OCCUPIED"
        )

    precursor_valid, precursor_reason = (
        precursor_timestamps_valid(
            history,
            plan.target_event_time,
            plan.precursors,
        )
    )
    if not precursor_valid:
        reasons.append(precursor_reason)

    precursor_policy = str(
        search.get(
            "precursor_policy",
            "NONE",
        )
    )
    if precursor_policy.startswith(
        "EXACTLY_FIVE"
    ):
        if len(plan.precursors) != 5:
            reasons.append(
                "EXACTLY_FIVE_PRECURSORS_REQUIRED"
            )
        if not precursor_normality["pass"]:
            reasons.append(
                "PRECURSOR_AMOUNT_NORMALITY_FAILED"
            )
        if any(
            (
                plan.target_event_time
                - event.event_time
            )
            > pd.Timedelta(hours=1)
            for event in plan.precursors
        ):
            reasons.append(
                "PRECURSOR_OUTSIDE_PRIOR_HOUR"
            )
        if (
            len(plan.precursors) == 5
            and registered_precursor_pattern_id(
                context,
                plan.target_event_time,
                plan.precursors,
            )
            is None
        ):
            reasons.append(
                "PRECURSOR_PATTERN_NOT_REGISTERED"
            )
    elif len(plan.precursors) != 0:
        reasons.append(
            "INJECTED_PRECURSORS_FORBIDDEN"
        )

    target_domain = str(
        search.get(
            "target_domain",
            "",
        )
    )
    if target_domain.startswith(
        "OUTGOING_TRANSFER"
    ):
        if not (
            plan.target_direction == "outflow"
            and (
                plan.target_type_label
                in OUTGOING_TRANSFER_TYPES
                or plan.target_transaction_group
                in OUTGOING_TRANSFER_GROUPS
            )
        ):
            reasons.append(
                "OUTGOING_TRANSFER_TARGET_REQUIRED"
            )
    elif target_domain.startswith(
        "NON_FLOW"
    ):
        if (
            plan.target_type_label
            in OUTGOING_TRANSFER_TYPES
            or plan.target_transaction_group
            in OUTGOING_TRANSFER_GROUPS
        ):
            reasons.append(
                "NON_FLOW_TARGET_REQUIRED"
            )

    if bool(
        scenario.get(
            "rapid_cashout_required",
            False,
        )
    ) and not bool(
        flow_state["rapid_cashout"]
    ):
        reasons.append(
            "RAPID_CASHOUT_REQUIRED"
        )

    if bool(
        scenario.get(
            "rapid_cashout_forbidden",
            False,
        )
    ) and bool(
        flow_state["rapid_cashout"]
    ):
        reasons.append(
            "RAPID_CASHOUT_FORBIDDEN"
        )

    return not reasons, reasons


def evaluate_plan(
    context: DevelopmentContext,
    plan_spec: PlanSpec,
) -> dict[str, Any]:
    plan = plan_spec.normalized()

    if plan.user_token not in (
        context.development_users
    ):
        raise ValueError(
            "Plan user is not in the frozen "
            "development partition."
        )
    if plan.user_token in (
        context.confirmatory_users
    ):
        raise RuntimeError(
            "Confirmatory user access is forbidden."
        )
    if plan.scenario_id not in (
        context.scenario_contracts
    ):
        raise KeyError(
            f"Unknown scenario: {plan.scenario_id}"
        )
    if (
        not math.isfinite(
            plan.target_amount_abs
        )
        or plan.target_amount_abs <= 0
    ):
        raise ValueError(
            "Target amount must be finite and positive."
        )

    history = context.user_histories[
        plan.user_token
    ]
    synthetic_before = get_synthetic_before(
        plan.precursors,
        plan.target_event_time,
    )

    amount_state = compute_amount_state(
        context=context,
        history=history,
        target_time=plan.target_event_time,
        target_type=plan.target_type_label,
        target_group=(
            plan.target_transaction_group
        ),
        target_amount_abs=(
            plan.target_amount_abs
        ),
        synthetic_before=synthetic_before,
    )
    temporal_state = compute_temporal_state(
        history=history,
        target_time=plan.target_event_time,
        synthetic_before=synthetic_before,
        same_timestamp_ambiguous=False,
    )
    type_state = compute_type_state(
        history=history,
        target_time=plan.target_event_time,
        target_type=plan.target_type_label,
        synthetic_before=synthetic_before,
        same_timestamp_ambiguous=False,
    )
    flow_state = compute_flow_state(
        history=history,
        target_time=plan.target_event_time,
        target_type=plan.target_type_label,
        target_group=(
            plan.target_transaction_group
        ),
        target_direction=(
            plan.target_direction
        ),
        target_amount_abs=(
            plan.target_amount_abs
        ),
        synthetic_before=synthetic_before,
    )
    precursor_normality = (
        evaluate_precursor_amount_normality(
            context=context,
            history=history,
            precursors=plan.precursors,
        )
    )

    scenario = context.scenario_contracts[
        plan.scenario_id
    ]
    required_views = tuple(
        normalize_view(view)
        for view in scenario.get(
            "required_high_views",
            [],
        )
    )
    forbidden_views = tuple(
        normalize_view(view)
        for view in scenario.get(
            "forbidden_high_views",
            [],
        )
    )
    difficulty_basis = (
        context.explicit_difficulty_basis[
            plan.scenario_id
        ]
    )

    required_gate_results = {
        view: view_gate_value(
            view,
            amount_state,
            temporal_state,
            type_state,
            flow_state,
        )
        for view in required_views
    }
    forbidden_gate_results = {
        view: view_gate_value(
            view,
            amount_state,
            temporal_state,
            type_state,
            flow_state,
        )
        for view in forbidden_views
    }

    required_gate_pass = all(
        required_gate_results.values()
    )
    forbidden_gate_pass = not any(
        forbidden_gate_results.values()
    )

    structural_pass, structural_reasons = (
        evaluate_structural_contract(
            context=context,
            plan=plan,
            history=history,
            precursor_normality=(
                precursor_normality
            ),
            flow_state=flow_state,
        )
    )

    joint_values = [
        view_score_value(
            view,
            amount_state,
            temporal_state,
            type_state,
            flow_state,
        )
        for view in difficulty_basis
    ]
    joint_score = (
        min(joint_values)
        if (
            joint_values
            and all(
                math.isfinite(value)
                for value in joint_values
            )
        )
        else math.nan
    )

    primary_count = sum(
        [
            int(amount_state["high"]),
            int(flow_state["high"]),
            int(temporal_state["strong"]),
        ]
    )
    type_high = bool(
        type_state["high"]
    )
    rapid_cashout = bool(
        flow_state["rapid_cashout"]
    )
    candidate_rule = bool(
        primary_count >= 2
        or (
            primary_count >= 1
            and type_high
        )
        or (
            amount_state["high"]
            and rapid_cashout
        )
    )

    failure_reasons: list[str] = []
    failure_reasons.extend(
        structural_reasons
    )
    if not required_gate_pass:
        failure_reasons.append(
            "REQUIRED_GATE_FAILURE"
        )
    if not forbidden_gate_pass:
        failure_reasons.append(
            "FORBIDDEN_GATE_FAILURE"
        )
    if not math.isfinite(joint_score):
        failure_reasons.append(
            "JOINT_SCORE_UNAVAILABLE"
        )
    valid_state = bool(
        structural_pass
        and required_gate_pass
        and forbidden_gate_pass
        and math.isfinite(joint_score)
        and candidate_rule
    )
    if valid_state:
        failure_reason = "VALID"
    else:
        failure_reason = "|".join(
            sorted(set(failure_reasons))
        )

    result = {
        "scenario_id": plan.scenario_id,
        "user_token": plan.user_token,
        "event_day": (
            plan.target_event_time
            .normalize()
            .date()
            .isoformat()
        ),
        "target_event_time": (
            plan.target_event_time
            .isoformat()
        ),
        "target_type_label": (
            plan.target_type_label
        ),
        "target_transaction_group": (
            plan.target_transaction_group
        ),
        "target_direction": (
            plan.target_direction
        ),
        "target_amount_abs": (
            plan.target_amount_abs
        ),
        "precursor_count": len(
            plan.precursors
        ),
        "precursor_pattern_id": (
            registered_precursor_pattern_id(
                context,
                plan.target_event_time,
                plan.precursors,
            )
            if plan.precursors
            else None
        ),
        "precursor_event_times": [
            event.event_time.isoformat()
            for event in plan.precursors
        ],
        "amount_state": amount_state,
        "temporal_state": temporal_state,
        "type_state": type_state,
        "flow_state": flow_state,
        "precursor_normality": (
            precursor_normality
        ),
        "required_views": list(
            required_views
        ),
        "forbidden_views": list(
            forbidden_views
        ),
        "difficulty_basis": list(
            difficulty_basis
        ),
        "required_gate_results": (
            required_gate_results
        ),
        "forbidden_gate_results": (
            forbidden_gate_results
        ),
        "required_gate_pass": (
            required_gate_pass
        ),
        "forbidden_gate_pass": (
            forbidden_gate_pass
        ),
        "structural_contract_pass": (
            structural_pass
        ),
        "structural_failure_reasons": (
            structural_reasons
        ),
        "joint_score": joint_score,
        "primary_count": primary_count,
        "candidate_rule_pass": (
            candidate_rule
        ),
        "valid_uncensored_state": (
            valid_state
        ),
        "failure_reason": failure_reason,
        "planning_only": True,
        "synthetic_rows_materialized": False,
    }
    result["evaluation_sha256"] = (
        canonical_json_hash(result)
    )
    return result


def formula_parity(
    stage03: pd.DataFrame,
) -> pd.DataFrame:
    eligible = as_bool(
        stage03["model_eligible_flag"]
    )

    abs_z = numeric(
        stage03,
        "amount_abs_robust_z",
    )
    pct = numeric(
        stage03,
        "amount_prior_percentile",
    )
    tail = (
        2.0
        * (pct - 0.5).abs()
    ).clip(0.0, 1.0)
    z_component = (
        1.0
        - np.exp(
            -abs_z.clip(lower=0.0)
            / 3.0
        )
    ).clip(0.0, 1.0)
    amount_calc = (
        0.70 * z_component
        + 0.30 * tail
    ).where(
        z_component.notna(),
        tail,
    )

    hour_p = numeric(
        stage03,
        "hour_frequency_smoothed_45d",
    ).clip(EPS, 1.0)
    dow_p = numeric(
        stage03,
        "dow_frequency_smoothed_45d",
    ).clip(EPS, 1.0)
    hour_r = (
        1.0
        - np.exp(
            -(-np.log(hour_p))
            / 3.0
        )
    ).clip(0.0, 1.0)
    dow_r = (
        1.0
        - np.exp(
            -(-np.log(dow_p))
            / 3.0
        )
    ).clip(0.0, 1.0)
    gap = numeric(
        stage03,
        "hours_since_prior_user_tx",
    )
    rapid_gap = np.exp(
        -gap.clip(lower=0.0)
        / 0.50
    ).clip(0.0, 1.0)

    n_user = numeric(
        stage03,
        "prior_user_tx_count_45d",
    )
    horizon = 45.0 * 24.0
    exp15 = (
        n_user * 0.25 / horizon
    ).clip(lower=1.0)
    exp1 = (
        n_user * 1.0 / horizon
    ).clip(lower=1.0)
    exp6 = (
        n_user * 6.0 / horizon
    ).clip(lower=1.0)
    intensities = pd.concat(
        [
            (
                numeric(
                    stage03,
                    "prior_user_tx_count_15m",
                )
                + 1.0
            )
            / exp15,
            (
                numeric(
                    stage03,
                    "prior_user_tx_count_1h",
                )
                + 1.0
            )
            / exp1,
            (
                numeric(
                    stage03,
                    "prior_user_tx_count_6h",
                )
                + 1.0
            )
            / exp6,
        ],
        axis=1,
    )
    burst = (
        1.0
        - np.exp(
            -(
                intensities - 1.0
            ).clip(lower=0.0)
            / 3.0
        )
    ).clip(0.0, 1.0).max(axis=1)
    temporal_calc = (
        0.40
        * (
            0.70 * hour_r
            + 0.30 * dow_r
        )
        + 0.30 * rapid_gap
        + 0.30 * burst
    )

    type_p = numeric(
        stage03,
        "type_frequency_smoothed_45d",
    ).clip(EPS, 1.0)
    trans_p = numeric(
        stage03,
        "transition_probability_smoothed_45d",
    ).clip(EPS, 1.0)
    type_r = (
        1.0
        - np.exp(
            -(-np.log(type_p))
            / 3.0
        )
    ).clip(0.0, 1.0)
    trans_r = (
        1.0
        - np.exp(
            -(-np.log(trans_p))
            / 3.0
        )
    ).clip(0.0, 1.0)
    trans_available = (
        as_bool(
            stage03[
                "transition_feature_available"
            ]
        )
        & ~as_bool(
            stage03[
                "same_timestamp_user_ambiguous_flag"
            ]
        )
    )
    type_calc = (
        0.45 * type_r
        + 0.55 * trans_r
    ).where(
        trans_available,
        type_r,
    )

    ratio1 = numeric(
        stage03,
        "current_outflow_to_prior_inflow_ratio_1h",
    )
    ratio24 = numeric(
        stage03,
        "current_outflow_to_prior_inflow_ratio_24h",
    )
    best_ratio = ratio1.where(
        ratio1.notna(),
        ratio24,
    )
    ratio_score = (
        np.log2(
            best_ratio.clip(
                lower=EPS
            )
            / 0.50
        )
        / 4.0
    ).clip(0.0, 1.0)
    age = numeric(
        stage03,
        "hours_since_prior_inflow",
    )
    recency = np.exp(
        -age.clip(lower=0.0)
        / 6.0
    ).clip(0.0, 1.0)
    flow_calc = ratio_score * (
        0.60 + 0.40 * recency
    )

    rows = []
    for view, calculated in [
        ("amount", amount_calc),
        ("temporal", temporal_calc),
        ("type", type_calc),
        ("flow", flow_calc),
    ]:
        observed = numeric(
            stage03,
            f"{view}_view_score",
        )
        available = (
            as_bool(
                stage03[
                    f"{view}_view_available"
                ]
            )
            & eligible
        )
        diff = (
            calculated - observed
        ).abs().where(available)
        rows.append(
            {
                "view": view,
                "compared_rows": int(
                    diff.notna().sum()
                ),
                "maximum_absolute_difference": (
                    float(diff.max())
                    if diff.notna().any()
                    else math.nan
                ),
                "mean_absolute_difference": (
                    float(diff.mean())
                    if diff.notna().any()
                    else math.nan
                ),
                "parity_at_1e_12": bool(
                    not diff.notna().any()
                    or float(diff.max())
                    <= 1e-12
                ),
            }
        )
    return pd.DataFrame(rows)


def build_toy_history() -> UserHistory:
    frame = pd.DataFrame(
        [
            {
                "record_id": "r1",
                "source_row_id": "s1",
                "user_token": "toy",
                "event_time": pd.Timestamp(
                    "2026-06-01 10:00:00"
                ),
                "abs_amount": 10.0,
                "direction": "outflow",
                "type_label": "purchase",
                "transaction_group": "purchase",
            },
            {
                "record_id": "r2",
                "source_row_id": "s2",
                "user_token": "toy",
                "event_time": pd.Timestamp(
                    "2026-06-01 11:00:00"
                ),
                "abs_amount": 20.0,
                "direction": "inflow",
                "type_label": "deposit",
                "transaction_group": "deposit",
            },
            {
                "record_id": "r3",
                "source_row_id": "s3",
                "user_token": "toy",
                "event_time": pd.Timestamp(
                    "2026-06-01 11:00:00"
                ),
                "abs_amount": 5.0,
                "direction": "outflow",
                "type_label": "purchase",
                "transaction_group": "purchase",
            },
            {
                "record_id": "r4",
                "source_row_id": "s4",
                "user_token": "toy",
                "event_time": pd.Timestamp(
                    "2026-06-01 12:00:00"
                ),
                "abs_amount": 15.0,
                "direction": "outflow",
                "type_label": "bill_payment",
                "transaction_group": "bill_payment",
            },
        ]
    )
    return build_user_history(
        "toy",
        frame,
    )


def run_unit_tests(
    context: DevelopmentContext,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    toy = build_toy_history()
    target_ns = int(
        pd.Timestamp(
            "2026-06-01 11:00:00"
        ).value
    )
    left, right = strict_window_indices(
        toy.times_ns,
        target_ns,
        LOOKBACK_45D_NS,
    )
    rows.append(
        {
            "test_name": (
                "strict_history_excludes_target_timestamp"
            ),
            "passed": bool(
                right - left == 1
            ),
            "detail": (
                f"rows_before_11_00={right-left}"
            ),
        }
    )

    rows.append(
        {
            "test_name": (
                "occupied_target_timestamp_detected"
            ),
            "passed": bool(
                not target_timestamp_free(
                    toy,
                    pd.Timestamp(
                        "2026-06-01 11:00:00"
                    ),
                )
            ),
            "detail": (
                "11:00 contains a real user batch"
            ),
        }
    )

    rows.append(
        {
            "test_name": (
                "ambiguous_batch_clears_transition_state"
            ),
            "passed": bool(
                last_batch_state_before(
                    toy,
                    int(
                        pd.Timestamp(
                            "2026-06-01 11:30:00"
                        ).value
                    ),
                )
                is None
            ),
            "detail": (
                "11:00 batch has deposit and purchase"
            ),
        }
    )

    immutable_pass = True
    try:
        toy.times_ns[0] = toy.times_ns[0]
        immutable_pass = False
    except ValueError:
        immutable_pass = True
    rows.append(
        {
            "test_name": (
                "history_arrays_are_immutable"
            ),
            "passed": immutable_pass,
            "detail": (
                "NumPy write flag is disabled"
            ),
        }
    )

    rows.append(
        {
            "test_name": (
                "development_partition_loaded_first"
            ),
            "passed": bool(
                len(
                    context.development_users
                )
                == 100
                and len(
                    context.confirmatory_users
                )
                == 100
                and not bool(
                    context.development_users
                    & context.confirmatory_users
                )
            ),
            "detail": (
                "100 development / 100 confirmatory"
            ),
        }
    )

    rows.append(
        {
            "test_name": (
                "all_histories_are_development_only"
            ),
            "passed": bool(
                set(
                    context.user_histories
                )
                == set(
                    context.development_users
                )
                and not bool(
                    set(
                        context.user_histories
                    )
                    & set(
                        context.confirmatory_users
                    )
                )
            ),
            "detail": (
                f"history_count={len(context.user_histories)}"
            ),
        }
    )

    rows.append(
        {
            "test_name": (
                "explicit_basis_has_eight_scenarios"
            ),
            "passed": bool(
                set(
                    context.explicit_difficulty_basis
                )
                == {
                    f"S{number:02d}"
                    for number in range(
                        1,
                        9,
                    )
                }
            ),
            "detail": (
                "S01-S08 present"
            ),
        }
    )

    return pd.DataFrame(rows)


def find_representative_plan(
    context: DevelopmentContext,
) -> PlanSpec:
    for user_token in sorted(
        context.development_users
    ):
        history = context.user_histories[
            user_token
        ]
        if len(history.times_ns) < 35:
            continue

        for index in range(
            30,
            len(history.times_ns),
        ):
            base_time = pd.Timestamp(
                history.times_ns[index],
                unit="ns",
            )
            target_time = (
                base_time
                + pd.Timedelta(seconds=1)
            )
            if (
                target_time.normalize()
                not in context.eligible_dates
            ):
                continue
            if not target_timestamp_free(
                history,
                target_time,
            ):
                continue

            prior_slice = real_rows_before_target(
                history,
                int(target_time.value),
                LOOKBACK_45D_NS,
            )
            prior_amounts = (
                history.amounts[prior_slice]
            )
            if len(prior_amounts) < 30:
                continue

            purchase_amounts = (
                history.amounts[prior_slice][
                    history.types[prior_slice]
                    == "purchase"
                ]
            )
            if len(purchase_amounts) == 0:
                continue

            target_type = "purchase"
            target_group = "purchase"
            target_amount = max(
                float(
                    np.median(
                        purchase_amounts
                    )
                ),
                0.01,
            )
            candidate = PlanSpec(
                scenario_id="S01",
                user_token=user_token,
                target_event_time=target_time,
                target_type_label=target_type,
                target_transaction_group=(
                    target_group
                ),
                target_direction="outflow",
                target_amount_abs=target_amount,
                precursors=(),
            )

            amount_state = compute_amount_state(
                context=context,
                history=history,
                target_time=target_time,
                target_type=target_type,
                target_group=target_group,
                target_amount_abs=target_amount,
                synthetic_before=(),
            )
            type_state = compute_type_state(
                history=history,
                target_time=target_time,
                target_type=target_type,
                synthetic_before=(),
            )
            if (
                math.isfinite(
                    float(
                        amount_state["score"]
                    )
                )
                and math.isfinite(
                    float(
                        type_state["score"]
                    )
                )
            ):
                return candidate
    raise RuntimeError(
        "Could not find a representative "
        "development-only plan."
    )



def scalar_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    return str(value).strip().lower() in TRUE_VALUES


def observed_high_flag(
    row: pd.Series,
    view: str,
) -> bool:
    explicit = f"{view}_view_high_score_flag"
    if explicit in row.index:
        return scalar_bool(row[explicit])
    return bool(
        scalar_bool(row["model_eligible_flag"])
        and scalar_bool(
            row[f"{view}_view_available"]
        )
        and float(row[f"{view}_view_score"])
        >= SCORE_THRESHOLD
        and float(row[f"{view}_view_confidence"])
        >= CONFIDENCE_THRESHOLD
    )


def deterministic_replay_sample(
    stage03_dev: pd.DataFrame,
    context: DevelopmentContext,
    maximum_rows: int = 1200,
) -> pd.DataFrame:
    eligible = stage03_dev.loc[
        as_bool(stage03_dev["model_eligible_flag"])
    ].copy()
    eligible = eligible.sort_values(
        ["user_token", "event_time", "record_id"],
        kind="mergesort",
    )
    eligible = eligible.loc[
        eligible["record_id"].astype(str).isin(
            context.canonical_records
        )
    ].copy()

    record_ids = eligible["record_id"].astype(str)
    flow_available = as_bool(
        eligible["flow_view_available"]
    )
    ambiguous = as_bool(
        eligible["same_timestamp_user_ambiguous_flag"]
    )

    flow_domain = record_ids.map(
        lambda record_id: bool(
            context.canonical_records[record_id][
                "type_label"
            ]
            in OUTGOING_TRANSFER_TYPES
            or context.canonical_records[record_id][
                "transaction_group"
            ]
            in OUTGOING_TRANSFER_GROUPS
        )
    )
    nonflow_outflow = record_ids.map(
        lambda record_id: (
            context.canonical_records[record_id][
                "direction"
            ]
            == "outflow"
        )
    ) & ~flow_domain

    pieces: list[pd.DataFrame] = [
        eligible.groupby(
            "user_token",
            sort=True,
            group_keys=False,
        ).head(3),
        eligible.loc[flow_available].head(250),
        eligible.loc[ambiguous].head(150),
        eligible.loc[nonflow_outflow].head(250),
    ]
    if len(eligible) > 0:
        positions = np.linspace(
            0,
            len(eligible) - 1,
            min(350, len(eligible)),
            dtype=int,
        )
        pieces.append(eligible.iloc[positions])

    sample = pd.concat(
        pieces,
        ignore_index=False,
    )
    sample = sample.loc[
        ~sample["record_id"]
        .astype(str)
        .duplicated()
    ]
    sample = sample.sort_values(
        ["user_token", "event_time", "record_id"],
        kind="mergesort",
    )
    if len(sample) > maximum_rows:
        sample = sample.head(maximum_rows)
    return sample.reset_index(drop=True)


def replay_metric_row(
    record_id: str,
    user_token: str,
    view: str,
    metric: str,
    observed: Any,
    reconstructed: Any,
    comparable: bool,
    exclusion_reason: str,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    if not comparable:
        passed = True
        absolute_difference = math.nan
    elif isinstance(observed, (bool, np.bool_)) or isinstance(
        reconstructed,
        (bool, np.bool_),
    ):
        passed = bool(observed) == bool(reconstructed)
        absolute_difference = (
            0.0 if passed else 1.0
        )
    else:
        observed_value = float(observed)
        reconstructed_value = float(reconstructed)
        if (
            math.isnan(observed_value)
            and math.isnan(reconstructed_value)
        ):
            passed = True
            absolute_difference = 0.0
        elif (
            not math.isfinite(observed_value)
            or not math.isfinite(
                reconstructed_value
            )
        ):
            passed = False
            absolute_difference = math.inf
        else:
            absolute_difference = abs(
                observed_value
                - reconstructed_value
            )
            passed = (
                absolute_difference <= tolerance
            )

    return {
        "record_id": record_id,
        "user_token": user_token,
        "view": view,
        "metric": metric,
        "observed": observed,
        "reconstructed": reconstructed,
        "comparable": bool(comparable),
        "exclusion_reason": exclusion_reason,
        "absolute_difference": absolute_difference,
        "parity_pass": bool(passed),
    }


def run_real_row_replay_parity(
    context: DevelopmentContext,
    stage03_dev: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(
        stage03_dev,
        [
            "record_id",
            "event_time",
            "user_token",
            "model_eligible_flag",
            "same_timestamp_user_ambiguous_flag",
            "amount_view_available",
            "amount_view_score",
            "amount_view_confidence",
            "temporal_view_available",
            "temporal_view_score",
            "temporal_view_confidence",
            "type_view_available",
            "type_view_score",
            "type_view_confidence",
            "flow_view_available",
            "flow_view_score",
            "flow_view_confidence",
        ],
        "Stage-03 replay input",
    )

    sample = deterministic_replay_sample(
        stage03_dev,
        context,
    )
    replay_rows: list[dict[str, Any]] = []

    for row in sample.itertuples(index=False):
        row_series = pd.Series(
            row._asdict()
        )
        record_id = str(row_series["record_id"])
        canonical = context.canonical_records[
            record_id
        ]
        user_token = canonical["user_token"]
        history = context.user_histories[
            user_token
        ]
        target_time = pd.Timestamp(
            canonical["event_time"]
        )
        ambiguous = scalar_bool(
            row_series[
                "same_timestamp_user_ambiguous_flag"
            ]
        )

        amount = compute_amount_state(
            context=context,
            history=history,
            target_time=target_time,
            target_type=canonical["type_label"],
            target_group=canonical[
                "transaction_group"
            ],
            target_amount_abs=canonical[
                "abs_amount"
            ],
            synthetic_before=(),
        )
        temporal = compute_temporal_state(
            history=history,
            target_time=target_time,
            synthetic_before=(),
            same_timestamp_ambiguous=ambiguous,
        )
        type_state = compute_type_state(
            history=history,
            target_time=target_time,
            target_type=canonical["type_label"],
            synthetic_before=(),
            same_timestamp_ambiguous=ambiguous,
        )
        flow = compute_flow_state(
            history=history,
            target_time=target_time,
            target_type=canonical["type_label"],
            target_group=canonical[
                "transaction_group"
            ],
            target_direction=canonical[
                "direction"
            ],
            target_amount_abs=canonical[
                "abs_amount"
            ],
            synthetic_before=(),
        )

        states = {
            "amount": amount,
            "temporal": temporal,
            "type": type_state,
            "flow": flow,
        }
        for view, state in states.items():
            amount_comparable = (
                view != "amount"
                or state["reference_source"]
                == "user_type"
            )
            exclusion = (
                ""
                if amount_comparable
                else "DEVELOPMENT_ONLY_GLOBAL_FALLBACK_NOT_COMPARED"
            )

            observed_available = scalar_bool(
                row_series[
                    f"{view}_view_available"
                ]
            )
            replay_rows.append(
                replay_metric_row(
                    record_id,
                    user_token,
                    view,
                    "available",
                    observed_available,
                    state["available"],
                    amount_comparable,
                    exclusion,
                )
            )
            replay_rows.append(
                replay_metric_row(
                    record_id,
                    user_token,
                    view,
                    "score",
                    float(
                        row_series[
                            f"{view}_view_score"
                        ]
                    ),
                    state["score"],
                    amount_comparable
                    and observed_available
                    and state["available"],
                    (
                        exclusion
                        if not amount_comparable
                        else (
                            ""
                            if (
                                observed_available
                                and state["available"]
                            )
                            else "VIEW_UNAVAILABLE"
                        )
                    ),
                )
            )
            replay_rows.append(
                replay_metric_row(
                    record_id,
                    user_token,
                    view,
                    "confidence",
                    float(
                        row_series[
                            f"{view}_view_confidence"
                        ]
                    ),
                    state["confidence"],
                    amount_comparable
                    and observed_available
                    and state["available"],
                    (
                        exclusion
                        if not amount_comparable
                        else (
                            ""
                            if (
                                observed_available
                                and state["available"]
                            )
                            else "VIEW_UNAVAILABLE"
                        )
                    ),
                )
            )
            replay_rows.append(
                replay_metric_row(
                    record_id,
                    user_token,
                    view,
                    "high",
                    observed_high_flag(
                        row_series,
                        view,
                    ),
                    state["high"],
                    amount_comparable,
                    exclusion,
                )
            )

        hour_probability = float(
            row_series[
                "hour_frequency_smoothed_45d"
            ]
        )
        observed_hour_rarity = (
            surprise_scalar(
                hour_probability
            )
        )
        observed_temporal_strong = bool(
            observed_high_flag(
                row_series,
                "temporal",
            )
            and observed_hour_rarity
            >= UNUSUAL_HOUR_RARITY_THRESHOLD
            and not ambiguous
        )
        replay_rows.append(
            replay_metric_row(
                record_id,
                user_token,
                "temporal",
                "strong",
                observed_temporal_strong,
                temporal["strong"],
                True,
                "",
            )
        )

        flow_domain = bool(
            canonical["type_label"]
            in OUTGOING_TRANSFER_TYPES
            or canonical[
                "transaction_group"
            ]
            in OUTGOING_TRANSFER_GROUPS
        )
        replay_rows.append(
            replay_metric_row(
                record_id,
                user_token,
                "flow",
                "flow_domain",
                flow_domain,
                flow["flow_domain"],
                True,
                "",
            )
        )

    replay = pd.DataFrame(replay_rows)
    summary = (
        replay.groupby(
            ["view", "metric"],
            as_index=False,
            dropna=False,
        )
        .agg(
            total_rows=("record_id", "size"),
            comparable_rows=(
                "comparable",
                "sum",
            ),
            parity_failures=(
                "parity_pass",
                lambda values: int(
                    (~values.astype(bool)).sum()
                ),
            ),
            maximum_absolute_difference=(
                "absolute_difference",
                lambda values: (
                    float(
                        pd.to_numeric(
                            values,
                            errors="coerce",
                        ).replace(
                            [np.inf, -np.inf],
                            np.nan,
                        ).max()
                    )
                    if pd.to_numeric(
                        values,
                        errors="coerce",
                    ).replace(
                        [np.inf, -np.inf],
                        np.nan,
                    ).notna().any()
                    else math.nan
                ),
            ),
        )
        .sort_values(
            ["view", "metric"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    summary["parity_pass"] = (
        summary["parity_failures"] == 0
    )
    return replay, summary


def plan_from_payload(
    payload: dict[str, Any],
) -> PlanSpec:
    return PlanSpec(
        scenario_id=payload["scenario_id"],
        user_token=payload["user_token"],
        target_event_time=pd.Timestamp(
            payload["target_event_time"]
        ),
        target_type_label=payload[
            "target_type_label"
        ],
        target_transaction_group=payload[
            "target_transaction_group"
        ],
        target_direction=payload[
            "target_direction"
        ],
        target_amount_abs=float(
            payload["target_amount_abs"]
        ),
        precursors=tuple(
            HypotheticalEvent(
                event_time=pd.Timestamp(
                    event["event_time"]
                ),
                type_label=event["type_label"],
                transaction_group=event[
                    "transaction_group"
                ],
                direction=event["direction"],
                amount_abs=float(
                    event["amount_abs"]
                ),
                role=event.get(
                    "role",
                    "precursor",
                ),
            )
            for event in payload.get(
                "precursors",
                []
            )
        ),
    )


def s08_plan_from_row(
    row: pd.Series,
) -> PlanSpec:
    target_time = pd.Timestamp(
        row["target_event_time"]
    )
    offsets = tuple(
        int(value)
        for value in str(
            row["precursor_offsets_minutes"]
        ).split("|")
    )
    precursor_type = normalize_label(
        row["precursor_type_label"]
    )
    precursor_amount = float(
        row["precursor_amount_abs"]
    )
    precursors = tuple(
        HypotheticalEvent(
            event_time=(
                target_time
                - pd.Timedelta(
                    minutes=offset
                )
            ),
            type_label=precursor_type,
            transaction_group=precursor_type,
            direction="outflow",
            amount_abs=precursor_amount,
            role="precursor",
        )
        for offset in offsets
    )
    return PlanSpec(
        scenario_id="S08",
        user_token=str(
            row["user_token"]
        ),
        target_event_time=target_time,
        target_type_label=normalize_label(
            row["target_type_label"]
        ),
        target_transaction_group=normalize_label(
            row[
                "target_transaction_group"
            ]
        ),
        target_direction=normalize_label(
            row["target_direction"]
        ),
        target_amount_abs=float(
            row["target_amount_abs"]
        ),
        precursors=precursors,
    )


def find_valid_s08_fixture(
    context: DevelopmentContext,
) -> tuple[PlanSpec, dict[str, Any]]:
    usecols = [
        "user_token",
        "target_event_time",
        "target_type_label",
        "target_transaction_group",
        "target_direction",
        "target_amount_abs",
        "precursor_type_label",
        "precursor_amount_abs",
        "precursor_offsets_minutes",
    ]
    candidates = pd.read_csv(
        S08_ANALYTICAL_PLANS,
        compression="infer",
        low_memory=False,
        usecols=usecols,
        nrows=10000,
    )
    for _, row in candidates.iterrows():
        plan = s08_plan_from_row(row)
        evaluation = evaluate_plan(
            context,
            plan,
        )
        if evaluation[
            "valid_uncensored_state"
        ]:
            return plan, evaluation
    raise RuntimeError(
        "No valid S08 golden fixture was found "
        "within the deterministic analytical-plan prefix."
    )


def make_unregistered_pattern_plan(
    context: DevelopmentContext,
    valid_plan: PlanSpec,
) -> PlanSpec:
    signature = list(
        precursor_offset_signature(
            valid_plan.target_event_time,
            valid_plan.precursors,
        )
        or ()
    )
    if len(signature) != 5:
        raise RuntimeError(
            "Valid fixture lacks a five-offset signature."
        )

    registered = set(
        context.registered_precursor_patterns.values()
    )
    replacement: tuple[int, ...] | None = None
    for position in range(5):
        for delta in (-3, -2, -1, 1, 2, 3):
            candidate = list(signature)
            candidate[position] += delta
            candidate_tuple = tuple(
                sorted(candidate, reverse=True)
            )
            if (
                len(set(candidate_tuple)) == 5
                and all(
                    0 < value < 60
                    for value in candidate_tuple
                )
                and candidate_tuple
                not in registered
            ):
                replacement = candidate_tuple
                break
        if replacement is not None:
            break
    if replacement is None:
        raise RuntimeError(
            "Could not construct an unregistered pattern."
        )

    template = valid_plan.precursors[0]
    precursors = tuple(
        HypotheticalEvent(
            event_time=(
                valid_plan.target_event_time
                - pd.Timedelta(
                    minutes=offset
                )
            ),
            type_label=template.type_label,
            transaction_group=(
                template.transaction_group
            ),
            direction=template.direction,
            amount_abs=template.amount_abs,
            role=template.role,
        )
        for offset in replacement
    )
    return PlanSpec(
        scenario_id=valid_plan.scenario_id,
        user_token=valid_plan.user_token,
        target_event_time=(
            valid_plan.target_event_time
        ),
        target_type_label=(
            valid_plan.target_type_label
        ),
        target_transaction_group=(
            valid_plan.target_transaction_group
        ),
        target_direction=(
            valid_plan.target_direction
        ),
        target_amount_abs=(
            valid_plan.target_amount_abs
        ),
        precursors=precursors,
    )


def make_forbidden_amount_fixture(
    context: DevelopmentContext,
    valid_plan: PlanSpec,
) -> tuple[PlanSpec, dict[str, Any]]:
    for multiplier in (
        10.0,
        100.0,
        1000.0,
        10000.0,
        1000000.0,
    ):
        plan = PlanSpec(
            scenario_id=valid_plan.scenario_id,
            user_token=valid_plan.user_token,
            target_event_time=(
                valid_plan.target_event_time
            ),
            target_type_label=(
                valid_plan.target_type_label
            ),
            target_transaction_group=(
                valid_plan.target_transaction_group
            ),
            target_direction=(
                valid_plan.target_direction
            ),
            target_amount_abs=(
                valid_plan.target_amount_abs
                * multiplier
            ),
            precursors=valid_plan.precursors,
        )
        evaluation = evaluate_plan(
            context,
            plan,
        )
        if (
            evaluation[
                "forbidden_gate_results"
            ].get("amount", False)
            and not evaluation[
                "forbidden_gate_pass"
            ]
        ):
            return plan, evaluation
    raise RuntimeError(
        "Could not construct a forbidden-Amount golden fixture."
    )


def run_golden_fixtures(
    context: DevelopmentContext,
) -> tuple[dict[str, Any], pd.DataFrame]:
    representative = find_representative_plan(
        context
    )
    representative_eval = evaluate_plan(
        context,
        representative,
    )

    valid_plan, valid_eval = (
        find_valid_s08_fixture(
            context
        )
    )
    unregistered_plan = (
        make_unregistered_pattern_plan(
            context,
            valid_plan,
        )
    )
    unregistered_eval = evaluate_plan(
        context,
        unregistered_plan,
    )
    forbidden_plan, forbidden_eval = (
        make_forbidden_amount_fixture(
            context,
            valid_plan,
        )
    )

    fixtures = {
        "nonflow_flow_unavailable": {
            "plan": asdict(representative),
            "evaluation": representative_eval,
        },
        "valid_registered_s08": {
            "plan": asdict(valid_plan),
            "evaluation": valid_eval,
        },
        "unregistered_s08_pattern": {
            "plan": asdict(
                unregistered_plan
            ),
            "evaluation": unregistered_eval,
        },
        "forbidden_amount_s08": {
            "plan": asdict(forbidden_plan),
            "evaluation": forbidden_eval,
        },
    }

    tests = pd.DataFrame(
        [
            {
                "test_name": (
                    "nonflow_target_has_no_flow_view"
                ),
                "passed": bool(
                    not representative_eval[
                        "flow_state"
                    ][
                        "flow_domain"
                    ]
                    and not representative_eval[
                        "flow_state"
                    ][
                        "available"
                    ]
                    and not representative_eval[
                        "flow_state"
                    ][
                        "high"
                    ]
                ),
                "detail": (
                    representative_eval[
                        "evaluation_sha256"
                    ]
                ),
            },
            {
                "test_name": (
                    "registered_s08_fixture_is_valid"
                ),
                "passed": bool(
                    valid_eval[
                        "valid_uncensored_state"
                    ]
                    and valid_eval[
                        "precursor_pattern_id"
                    ]
                    is not None
                ),
                "detail": (
                    valid_eval[
                        "evaluation_sha256"
                    ]
                ),
            },
            {
                "test_name": (
                    "unregistered_pattern_is_rejected"
                ),
                "passed": bool(
                    not unregistered_eval[
                        "structural_contract_pass"
                    ]
                    and (
                        "PRECURSOR_PATTERN_NOT_REGISTERED"
                        in unregistered_eval[
                            "structural_failure_reasons"
                        ]
                    )
                ),
                "detail": (
                    unregistered_eval[
                        "evaluation_sha256"
                    ]
                ),
            },
            {
                "test_name": (
                    "forbidden_amount_gate_is_detected"
                ),
                "passed": bool(
                    not forbidden_eval[
                        "forbidden_gate_pass"
                    ]
                    and forbidden_eval[
                        "forbidden_gate_results"
                    ].get("amount", False)
                    and not forbidden_eval[
                        "valid_uncensored_state"
                    ]
                ),
                "detail": (
                    forbidden_eval[
                        "evaluation_sha256"
                    ]
                ),
            },
            {
                "test_name": (
                    "type_confidence_factor_matches_transition_availability"
                ),
                "passed": bool(
                    (
                        valid_eval[
                            "type_state"
                        ][
                            "confidence_factor"
                        ]
                        == (
                            1.0
                            if valid_eval[
                                "type_state"
                            ][
                                "transition_feature_available"
                            ]
                            else 0.85
                        )
                    )
                    and (
                        representative_eval[
                            "type_state"
                        ][
                            "confidence_factor"
                        ]
                        == (
                            1.0
                            if representative_eval[
                                "type_state"
                            ][
                                "transition_feature_available"
                            ]
                            else 0.85
                        )
                    )
                ),
                "detail": (
                    "frozen factor=1.0 with transition; 0.85 otherwise"
                ),
            },
        ]
    )
    return fixtures, tests


def run_self_audit() -> None:
    context = load_development_context()

    required_paths = [
        S08_ANALYTICAL_PLANS,
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required completeness-patch input is missing: {path}"
            )

    stage03 = pd.read_csv(
        STAGE03,
        compression="infer",
        low_memory=False,
        parse_dates=["event_time"],
    )
    require_columns(
        stage03,
        [
            "record_id",
            "event_time",
            "user_token",
            "model_eligible_flag",
            "transition_feature_available",
            "same_timestamp_user_ambiguous_flag",
            "hour_frequency_smoothed_45d",
            "amount_view_available",
            "amount_view_score",
            "amount_view_confidence",
            "temporal_view_available",
            "temporal_view_score",
            "temporal_view_confidence",
            "type_view_available",
            "type_view_score",
            "type_view_confidence",
            "flow_view_available",
            "flow_view_score",
            "flow_view_confidence",
        ],
        "Stage-03 input",
    )
    stage03_dev = stage03.loc[
        stage03["user_token"]
        .astype(str)
        .isin(
            context.development_users
        )
    ].copy()
    if stage03_dev["user_token"].astype(str).isin(
        context.confirmatory_users
    ).any():
        raise RuntimeError(
            "Confirmatory leakage in Stage-03 development subset."
        )

    formula = formula_parity(
        stage03_dev
    )
    FORMULA_PARITY_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    formula.to_csv(
        FORMULA_PARITY_CSV,
        index=False,
    )

    replay, replay_summary = (
        run_real_row_replay_parity(
            context,
            stage03_dev,
        )
    )
    REAL_ROW_REPLAY_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    replay.to_csv(
        REAL_ROW_REPLAY_CSV,
        index=False,
        compression="gzip",
    )
    REAL_ROW_REPLAY_SUMMARY_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    replay_summary.to_csv(
        REAL_ROW_REPLAY_SUMMARY_CSV,
        index=False,
    )

    base_tests = run_unit_tests(context)
    fixtures, fixture_tests = (
        run_golden_fixtures(
            context
        )
    )
    save_json(
        GOLDEN_FIXTURES_JSON,
        fixtures,
    )

    valid_fixture_plan = plan_from_payload(
        fixtures[
            "valid_registered_s08"
        ][
            "plan"
        ]
    )
    history = context.user_histories[
        valid_fixture_plan.user_token
    ]
    history_before = history_hash(
        history
    )
    evaluation_1 = evaluate_plan(
        context,
        valid_fixture_plan,
    )
    history_mid = history_hash(
        history
    )
    evaluation_2 = evaluate_plan(
        context,
        valid_fixture_plan,
    )
    history_after = history_hash(
        history
    )

    additional_tests = pd.DataFrame(
        [
            {
                "test_name": (
                    "no_cross_plan_state_mutation_v1_0_1"
                ),
                "passed": bool(
                    history_before
                    == history_mid
                    == history_after
                ),
                "detail": history_before,
            },
            {
                "test_name": (
                    "deterministic_valid_fixture_evaluation"
                ),
                "passed": bool(
                    evaluation_1[
                        "evaluation_sha256"
                    ]
                    == evaluation_2[
                        "evaluation_sha256"
                    ]
                ),
                "detail": (
                    evaluation_1[
                        "evaluation_sha256"
                    ]
                ),
            },
            {
                "test_name": (
                    "valid_fixture_joint_score_matches_basis"
                ),
                "passed": bool(
                    math.isclose(
                        float(
                            evaluation_1[
                                "joint_score"
                            ]
                        ),
                        min(
                            float(
                                evaluation_1[
                                    "flow_state"
                                ][
                                    "score"
                                ]
                            ),
                            float(
                                evaluation_1[
                                    "temporal_state"
                                ][
                                    "score"
                                ]
                            ),
                        ),
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                ),
                "detail": (
                    f"joint={evaluation_1['joint_score']}"
                ),
            },
        ]
    )

    tests = pd.concat(
        [
            base_tests,
            fixture_tests,
            additional_tests,
        ],
        ignore_index=True,
    )
    UNIT_TESTS_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    tests.to_csv(
        UNIT_TESTS_CSV,
        index=False,
    )

    save_json(
        REPRESENTATIVE_EVALUATION_JSON,
        {
            "plan": fixtures[
                "valid_registered_s08"
            ][
                "plan"
            ],
            "evaluation": evaluation_1,
            "history_sha256_before": (
                history_before
            ),
            "history_sha256_after": (
                history_after
            ),
        },
    )

    core_source = Path(__file__).resolve()
    source_text = core_source.read_text(
        encoding="utf-8",
    )
    prohibited_band_literals = [
        "0." + suffix
        for suffix in (
            "76",
            "80",
            "84",
            "89",
            "93",
            "98",
        )
    ]
    band_literal_hits = [
        token
        for token in prohibited_band_literals
        if token in source_text
    ]

    comparable_replay = replay.loc[
        replay["comparable"].astype(bool)
    ]
    nonflow_flow_rows = replay.loc[
        replay["view"].eq("flow")
        & replay["metric"].eq("flow_domain")
        & replay["comparable"].astype(bool)
    ]
    amount_user_type_rows = replay.loc[
        replay["view"].eq("amount")
        & replay["metric"].eq("score")
        & replay["comparable"].astype(bool)
    ]

    checks = {
        "route_contract_validated": True,
        "core_type_confidence_patch_version": True,
        "development_users_100": (
            len(context.development_users)
            == 100
        ),
        "confirmatory_users_100": (
            len(context.confirmatory_users)
            == 100
        ),
        "partitions_disjoint": not bool(
            context.development_users
            & context.confirmatory_users
        ),
        "eligible_dates_28": (
            len(context.eligible_dates)
            == 28
        ),
        "formula_parity_all_views": bool(
            formula[
                "parity_at_1e_12"
            ].astype(bool).all()
        ),
        "real_row_replay_has_coverage": (
            replay["record_id"].nunique()
            >= 300
            and replay["user_token"].nunique()
            == 100
        ),
        "real_row_replay_all_comparable_pass": bool(
            comparable_replay[
                "parity_pass"
            ].astype(bool).all()
        ),
        "amount_user_type_replay_coverage": (
            amount_user_type_rows[
                "record_id"
            ].nunique()
            >= 50
        ),
        "flow_domain_replay_coverage": (
            nonflow_flow_rows[
                "record_id"
            ].nunique()
            >= 100
        ),
        "unit_tests_all_pass": bool(
            tests["passed"].astype(bool).all()
        ),
        "valid_registered_s08_fixture": bool(
            evaluation_1[
                "valid_uncensored_state"
            ]
        ),
        "registered_pattern_identified": bool(
            evaluation_1[
                "precursor_pattern_id"
            ]
        ),
        "no_old_band_literals_in_core": (
            not band_literal_hits
        ),
        "history_immutable_across_evaluations": (
            history_before
            == history_mid
            == history_after
        ),
        "no_confirmatory_history_objects": (
            not bool(
                set(context.user_histories)
                & set(
                    context.confirmatory_users
                )
            )
        ),
        "no_materialized_transactions": True,
        "no_stage02_stage03_replay_execution": True,
        "no_models_executed": True,
    }
    checks = {
        name: bool(value)
        for name, value in checks.items()
    }
    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]
    execution_status = (
        "PASS"
        if not failures
        else "FAIL"
    )

    report = {
        "phase": (
            "Phase 1D-6E-R2 — Type-confidence parity correction"
        ),
        "core_version": "1.0.2",
        "execution_status": execution_status,
        "scientific_decision": (
            "SHARED_CORE_V1_0_2_READY_FOR_INDEPENDENT_VALIDATION"
            if execution_status == "PASS"
            else "SHARED_CORE_V1_0_2_CORRECTION_REQUIRED"
        ),
        "patch_scope": {
            "flow_domain_enforced": True,
            "registered_precursor_pattern_enforced": True,
            "same_timestamp_replay_handling_added": True,
            "real_row_replay_parity_added": True,
            "golden_contract_fixtures_added": True,
            "type_confidence_transition_factor_corrected": True,
            "type_confidence_factor_with_transition": 1.0,
            "type_confidence_factor_without_transition": 0.85,
        },
        "checks": checks,
        "critical_failures": failures,
        "formula_parity": formula.to_dict(
            "records"
        ),
        "real_row_replay_summary": (
            replay_summary.to_dict(
                "records"
            )
        ),
        "real_row_replay_record_count": int(
            replay["record_id"].nunique()
        ),
        "real_row_replay_user_count": int(
            replay["user_token"].nunique()
        ),
        "unit_tests": tests.to_dict(
            "records"
        ),
        "golden_fixture_hashes": {
            name: fixture["evaluation"][
                "evaluation_sha256"
            ]
            for name, fixture in fixtures.items()
        },
        "representative_evaluation_sha256": (
            evaluation_1[
                "evaluation_sha256"
            ]
        ),
        "representative_history_sha256": (
            history_before
        ),
        "prohibited_band_literal_hits": (
            band_literal_hits
        ),
        "source_hashes": {
            **context.source_hashes,
            "core_source_sha256": (
                sha256_file(core_source)
            ),
            "s08_analytical_plans_sha256": (
                sha256_file(
                    S08_ANALYTICAL_PLANS
                )
            ),
        },
        "outputs": {
            "formula_parity_csv": str(
                FORMULA_PARITY_CSV
            ),
            "formula_parity_csv_sha256": (
                sha256_file(
                    FORMULA_PARITY_CSV
                )
            ),
            "real_row_replay_csv": str(
                REAL_ROW_REPLAY_CSV
            ),
            "real_row_replay_csv_sha256": (
                sha256_file(
                    REAL_ROW_REPLAY_CSV
                )
            ),
            "real_row_replay_summary_csv": str(
                REAL_ROW_REPLAY_SUMMARY_CSV
            ),
            "real_row_replay_summary_csv_sha256": (
                sha256_file(
                    REAL_ROW_REPLAY_SUMMARY_CSV
                )
            ),
            "unit_tests_csv": str(
                UNIT_TESTS_CSV
            ),
            "unit_tests_csv_sha256": (
                sha256_file(
                    UNIT_TESTS_CSV
                )
            ),
            "golden_fixtures_json": str(
                GOLDEN_FIXTURES_JSON
            ),
            "golden_fixtures_json_sha256": (
                sha256_file(
                    GOLDEN_FIXTURES_JSON
                )
            ),
            "representative_evaluation_json": str(
                REPRESENTATIVE_EVALUATION_JSON
            ),
            "representative_evaluation_json_sha256": (
                sha256_file(
                    REPRESENTATIVE_EVALUATION_JSON
                )
            ),
        },
        "scientific_boundary": {
            "shared_core_patch_created": True,
            "route_solvers_executed": False,
            "attainable_envelopes_generated": False,
            "synthetic_rows_materialized": False,
            "benchmark_dataset_written": False,
            "frozen_stage02_stage03_executed": False,
            "models_executed": False,
            "protocol_v1_3_created": False,
            "new_difficulty_bands_frozen": False,
            "generator_authorized": False,
            "shadow_replay_authorized": False,
            "confirmatory_analyzed": False,
            "confirmatory_seed_41003_executed": False,
        },
        "next_phase": (
            "Independent validation of core v1.0.2, then Batch-1 "
            "uncensored analytical solvers for S01-S03."
        ),
    }
    save_json(
        REPORT_JSON,
        report,
    )

    lines = [
        "=" * 80,
        "P-MVARS PHASE 1D-6E-R2 — TYPE-CONFIDENCE PARITY CORRECTION",
        "=" * 80,
        f"Execution status: {execution_status}",
        (
            "Scientific decision: "
            f"{report['scientific_decision']}"
        ),
        "",
        "PATCH SCOPE",
        "-" * 80,
        "Flow domain restricted to outgoing transfer/card-to-card: YES",
        "Frozen precursor-pattern membership enforced: YES",
        "Real-row replay parity added: YES",
        "Golden valid/invalid fixtures added: YES",
        "Frozen Type confidence factor corrected: YES",
        "",
        "FROZEN FORMULA PARITY",
        "-" * 80,
    ]
    for row in formula.itertuples(
        index=False
    ):
        lines.append(
            f"{row.view}: rows={row.compared_rows} | "
            f"max_abs_diff="
            f"{row.maximum_absolute_difference:.3e} | "
            f"parity={row.parity_at_1e_12}"
        )

    lines.extend(
        [
            "",
            "REAL-ROW REPLAY PARITY",
            "-" * 80,
            (
                "Development records sampled: "
                f"{replay['record_id'].nunique()}"
            ),
            (
                "Development users covered: "
                f"{replay['user_token'].nunique()}"
            ),
        ]
    )
    for row in replay_summary.itertuples(
        index=False
    ):
        lines.append(
            f"{row.view}/{row.metric}: "
            f"comparable={row.comparable_rows} | "
            f"failures={row.parity_failures} | "
            f"max_abs_diff={row.maximum_absolute_difference} | "
            f"parity={row.parity_pass}"
        )

    lines.extend(
        [
            "",
            "GOLDEN CONTRACT FIXTURES",
            "-" * 80,
        ]
    )
    for row in fixture_tests.itertuples(
        index=False
    ):
        lines.append(
            f"{row.test_name}: "
            f"{'PASS' if row.passed else 'FAIL'} | "
            f"{row.detail}"
        )

    lines.extend(
        [
            "",
            "SCIENTIFIC BOUNDARY",
            "-" * 80,
            "Route solvers executed: NO",
            "Attainable envelopes generated: NO",
            "Synthetic rows materialized: NO",
            "Frozen Stage 02/03 executed: NO",
            "Models executed: NO",
            "Protocol v1.3 created: NO",
            "New bands frozen: NO",
            "Generator authorized: NO",
            "Shadow replay authorized: NO",
            "Confirmatory analyzed: NO",
            "",
            "OUTPUT FILES",
            "-" * 80,
            str(FORMULA_PARITY_CSV),
            str(REAL_ROW_REPLAY_CSV),
            str(REAL_ROW_REPLAY_SUMMARY_CSV),
            str(UNIT_TESTS_CSV),
            str(GOLDEN_FIXTURES_JSON),
            str(REPRESENTATIVE_EVALUATION_JSON),
            str(REPORT_JSON),
            str(REPORT_TXT),
        ]
    )
    REPORT_TXT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    REPORT_TXT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines))

    if execution_status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    run_self_audit()
