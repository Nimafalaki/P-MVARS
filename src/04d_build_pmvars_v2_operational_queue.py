#!/usr/bin/env python3
"""
Stage 04D — P-MVARS v2 official operational policy build.

P-MVARS v2:
Personalized Multi-View Anomaly Review Scoring, version 2.

This script turns the selected real-data policy into one auditable,
case-level, capacity-aware review queue.

Official policy
---------------
Primary evidence:
  - Amount High
  - Original Flow High
  - Temporal Strong = Temporal High + unusual hour + non-ambiguous timestamp
  - Rapid Cashout = outgoing transfer/card-to-card, recent inflow <= 1 hour,
    and outflow/recent-inflow >= 0.90

Supporting evidence:
  - Original Type High score
  - Counterparty context (ranking/reason only)
  - Rare type <= 1% with sufficient causal history (reason/context only)

Candidate rule:
  Existing Stage-04 rules
  OR (Amount High AND Rapid Cashout).

Critical guardrails:
  - Rapid Cashout alone never creates a candidate.
  - Rare type context alone never creates a candidate.
  - No fraud probability is produced.
  - No automatic blocking is performed.
  - No future transaction information is used for row-level scoring.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TRUE_VALUES = {"true", "1", "yes", "y", "t"}

CORE_TYPES_DEFAULT = {"transfer", "card_to_card", "purchase"}
MONITOR_TYPES_DEFAULT = {
    "deposit",
    "top_up",
    "installment",
    "internet_package",
    "bill_payment",
}
EXCLUDED_TYPES_DEFAULT = {"fee", "gift"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the official P-MVARS v2 operational review queue."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Real-data Stage-03 transactions_view_scores.csv.gz path.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/04d_pmvars_v2",
        help="Output directory.",
    )
    parser.add_argument(
        "--operational-daily-capacity",
        type=int,
        default=5,
        help="Daily Core-Review case capacity.",
    )
    parser.add_argument(
        "--capacity-grid",
        default="1,3,5,10,20",
        help="Comma-separated positive integer capacities.",
    )
    parser.add_argument(
        "--rapid-cashout-ratio",
        type=float,
        default=0.90,
        help="Required outflow/recent-inflow ratio for Rapid Cashout.",
    )
    parser.add_argument(
        "--rapid-cashout-window-hours",
        type=float,
        default=1.0,
        help="Maximum time since prior inflow for Rapid Cashout.",
    )
    parser.add_argument(
        "--rare-type-context-threshold",
        type=float,
        default=0.01,
        help="Rare-type threshold used only for contextual reason codes.",
    )
    parser.add_argument(
        "--min-user-history-for-rare-type",
        type=int,
        default=30,
        help="Minimum 45-day prior transaction history for rare-type context.",
    )
    parser.add_argument(
        "--case-window-seconds",
        type=float,
        default=60.0,
        help="Maximum time distance for near-duplicate alert consolidation.",
    )
    parser.add_argument(
        "--amount-relative-tolerance",
        type=float,
        default=0.001,
        help="Maximum relative amount difference for consolidation.",
    )
    return parser.parse_args()


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(TRUE_VALUES)
    )


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def parse_capacity_grid(raw: str, operational_capacity: int) -> list[int]:
    try:
        capacities = {
            int(token.strip())
            for token in str(raw).split(",")
            if token.strip()
        }
    except ValueError as exc:
        raise ValueError(
            "--capacity-grid must contain comma-separated integers."
        ) from exc
    capacities.add(int(operational_capacity))
    if not capacities or any(value <= 0 for value in capacities):
        raise ValueError("All capacities must be positive integers.")
    return sorted(capacities)


def contains_reason(series: pd.Series, phrase: str) -> pd.Series:
    return series.fillna("").astype(str).str.contains(phrase, regex=False)


def join_unique(values: Iterable[object]) -> str:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value is None or pd.isna(value):
            continue
        for token in str(value).split(";"):
            token = token.strip()
            if token and token not in seen:
                seen.add(token)
                output.append(token)
    return ";".join(output)


def safe_divide(numerator: int | float, denominator: int | float) -> float:
    return 0.0 if denominator == 0 else float(numerator) / float(denominator)


def relative_gap(first: float, second: float) -> float:
    return abs(first - second) / max(abs(first), abs(second), 1.0)


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            "Input does not appear to be a compatible Stage-03 view-score "
            "output. Missing columns:\n- " + "\n- ".join(missing)
        )


def assign_case_ids(
    candidates: pd.DataFrame,
    case_window_seconds: float,
    amount_relative_tolerance: float,
) -> pd.DataFrame:
    """
    Conservative alert-to-case consolidation:
      same user + same type + same direction + near-identical amount
      + timestamp span no greater than the configured window.

    Raw alerts are preserved; only their operator-review case IDs are shared.
    """
    if candidates.empty:
        output = candidates.copy()
        output["review_case_id"] = pd.Series(dtype="string")
        return output

    work = candidates.copy()
    work["_original_index"] = work.index
    work["record_id"] = work["record_id"].astype(str)
    work["_case_abs_amount"] = numeric(work["amount"]).abs()
    work = work.sort_values(
        ["user_token", "type_label", "direction", "event_time", "record_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    assigned: list[str] = [""] * len(work)
    case_counter = 0

    for _, row_indices in work.groupby(
        ["user_token", "type_label", "direction"],
        sort=False,
    ).groups.items():
        current_case_id: str | None = None
        current_case_start: pd.Timestamp | None = None
        current_case_amount: float | None = None

        for index in list(row_indices):
            current_time = pd.Timestamp(work.at[index, "event_time"])
            current_amount = float(work.at[index, "_case_abs_amount"])

            start_new_case = current_case_id is None
            if not start_new_case:
                seconds_since_start = (
                    current_time - current_case_start
                ).total_seconds()
                amount_difference = relative_gap(
                    current_amount,
                    float(current_case_amount),
                )
                start_new_case = (
                    seconds_since_start > case_window_seconds
                    or amount_difference > amount_relative_tolerance
                )

            if start_new_case:
                case_counter += 1
                current_case_id = f"PMVARS_V2_CASE_{case_counter:06d}"
                current_case_start = current_time
                current_case_amount = current_amount

            assigned[index] = current_case_id

    work["review_case_id"] = pd.Series(assigned, dtype="string")
    return work


def summarize_cases(candidate_rows: pd.DataFrame) -> pd.DataFrame:
    if candidate_rows.empty:
        return pd.DataFrame()

    records: list[dict[str, object]] = []
    for case_id, group in candidate_rows.groupby("review_case_id", sort=False):
        ordered = group.sort_values(
            [
                "review_priority_sort_key",
                "review_priority_score",
                "event_time",
                "record_id",
            ],
            ascending=[False, False, True, True],
            kind="mergesort",
        )
        representative = ordered.iloc[0]

        modalities = {
            "amount": bool(group["amount_primary_flag"].any()),
            "flow": bool(group["effective_flow_flag"].any()),
            "temporal": bool(group["temporal_strong_flag"].any()),
        }
        primary_modality_count = sum(modalities.values())
        type_support = bool(group["type_support_flag"].any())

        review_high = (
            (modalities["amount"] and modalities["flow"])
            or primary_modality_count >= 3
            or (
                primary_modality_count >= 2
                and type_support
            )
        )

        records.append(
            {
                "review_case_id": str(case_id),
                "case_event_time": group["event_time"].min(),
                "case_last_event_time": group["event_time"].max(),
                "case_event_day": str(group["event_day"].iloc[0]),
                "user_token": str(representative["user_token"]),
                "representative_record_id": str(
                    representative["record_id"]
                ),
                "representative_type_label": str(
                    representative["type_label"]
                ),
                "representative_transaction_group": str(
                    representative["transaction_group"]
                ),
                "representative_direction": str(
                    representative["direction"]
                ),
                "representative_amount": float(representative["amount"]),
                "case_member_alert_count": int(len(group)),
                "case_time_span_seconds": float(
                    (
                        group["event_time"].max()
                        - group["event_time"].min()
                    ).total_seconds()
                ),
                "case_type_labels": join_unique(group["type_label"]),
                "case_candidate_rules": join_unique(
                    group["review_candidate_rule"]
                ),
                "case_reason_codes": join_unique(
                    group["review_reason_codes"]
                ),
                "case_priority_score": float(
                    numeric(group["review_priority_score"]).max()
                ),
                "case_priority_sort_key": float(
                    numeric(group["review_priority_sort_key"]).max()
                ),
                "case_has_amount_primary": modalities["amount"],
                "case_has_flow_evidence": modalities["flow"],
                "case_has_rapid_cashout": bool(
                    group["rapid_cashout_support_flag"].any()
                ),
                "case_has_temporal_strong": modalities["temporal"],
                "case_has_type_support": type_support,
                "case_has_counterparty_context": bool(
                    group["counterparty_context_flag"].any()
                ),
                "case_primary_modality_count": int(primary_modality_count),
                "case_review_high_flag": bool(review_high),
            }
        )

    return pd.DataFrame(records).sort_values(
        ["case_event_time", "review_case_id"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_reason_codes(row: pd.Series) -> str:
    parts: list[object] = []

    if row["amount_primary_flag"]:
        parts.append(row["amount_view_reason_codes"])

    if row["flow_high_primary_flag"]:
        parts.append(row["flow_view_reason_codes"])

    if row["rapid_cashout_support_flag"]:
        parts.append("rapid_cashout_ratio_ge_090_within_1h")

    if row["temporal_strong_flag"]:
        parts.append(row["temporal_view_reason_codes"])
        parts.append("temporal_strong_non_ambiguous_timestamp")

    if row["type_support_flag"]:
        parts.append(row["type_view_reason_codes"])
    elif row["rare_type_context_flag"]:
        parts.append("rare_type_context_le_001")

    if row["counterparty_context_flag"]:
        parts.append("new_counterparty_context")

    return join_unique(parts)


def main() -> None:
    args = parse_args()

    if args.operational_daily_capacity <= 0:
        raise ValueError("--operational-daily-capacity must be positive.")
    if not 0 < args.rapid_cashout_ratio <= 1:
        raise ValueError("--rapid-cashout-ratio must be in (0, 1].")
    if args.rapid_cashout_window_hours <= 0:
        raise ValueError("--rapid-cashout-window-hours must be positive.")
    if not 0 < args.rare_type_context_threshold <= 1:
        raise ValueError(
            "--rare-type-context-threshold must be in (0, 1]."
        )
    if args.min_user_history_for_rare_type < 1:
        raise ValueError(
            "--min-user-history-for-rare-type must be at least 1."
        )
    if args.case_window_seconds < 0:
        raise ValueError("--case-window-seconds cannot be negative.")
    if not 0 <= args.amount_relative_tolerance <= 1:
        raise ValueError(
            "--amount-relative-tolerance must be between 0 and 1."
        )

    input_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    figures_dir = outdir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    capacity_grid = parse_capacity_grid(
        args.capacity_grid,
        args.operational_daily_capacity,
    )

    required = [
        "record_id",
        "event_time",
        "user_token",
        "type_label",
        "transaction_group",
        "direction",
        "amount",
        "model_eligible_flag",
        "same_timestamp_user_ambiguous_flag",
        "prior_user_tx_count_45d",
        "type_frequency_smoothed_45d",
        "is_new_counterparty_45d",
        "amount_view_score",
        "amount_view_high_score_flag",
        "amount_view_reason_codes",
        "temporal_view_score",
        "temporal_view_high_score_flag",
        "temporal_view_reason_codes",
        "type_view_score",
        "type_view_high_score_flag",
        "type_view_reason_codes",
        "counterparty_view_score",
        "counterparty_view_available",
        "counterparty_view_reason_codes",
        "flow_view_score",
        "flow_view_high_score_flag",
        "flow_view_reason_codes",
        "flow_recent_inflow_ratio",
        "hours_since_prior_inflow",
    ]

    df = pd.read_csv(
        input_path,
        compression="gzip",
        low_memory=False,
        parse_dates=["event_time"],
    )
    require_columns(df, required)

    if df["record_id"].astype(str).duplicated().any():
        duplicate_count = int(df["record_id"].astype(str).duplicated().sum())
        raise ValueError(
            f"record_id must be unique. Found {duplicate_count} duplicates."
        )

    # Normalize core columns.
    df["record_id"] = df["record_id"].astype(str)
    df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce")
    if df["event_time"].isna().any():
        raise ValueError("event_time contains invalid timestamps.")
    df["event_day"] = df["event_time"].dt.strftime("%Y-%m-%d")

    boolean_columns = [
        "model_eligible_flag",
        "same_timestamp_user_ambiguous_flag",
        "is_new_counterparty_45d",
        "amount_view_high_score_flag",
        "temporal_view_high_score_flag",
        "type_view_high_score_flag",
        "counterparty_view_available",
        "flow_view_high_score_flag",
    ]
    for column in boolean_columns:
        df[column] = as_bool(df[column])

    numeric_columns = [
        "amount",
        "prior_user_tx_count_45d",
        "type_frequency_smoothed_45d",
        "amount_view_score",
        "temporal_view_score",
        "type_view_score",
        "counterparty_view_score",
        "flow_view_score",
        "flow_recent_inflow_ratio",
        "hours_since_prior_inflow",
    ]
    for column in numeric_columns:
        df[column] = numeric(df[column])

    # Policy scopes.
    df["policy_scope"] = np.select(
        [
            df["type_label"].isin(CORE_TYPES_DEFAULT),
            df["type_label"].isin(MONITOR_TYPES_DEFAULT),
            df["type_label"].isin(EXCLUDED_TYPES_DEFAULT),
        ],
        [
            "Core-Review",
            "Monitor-Only",
            "Excluded-From-Review",
        ],
        default="Monitor-Only-Unmapped",
    )

    eligible = df["model_eligible_flag"]
    outgoing_money_move = (
        df["type_label"].isin({"transfer", "card_to_card"})
        & df["direction"].eq("outflow")
    )

    # Signals selected by Stage 04C.
    df["amount_primary_flag"] = (
        eligible & df["amount_view_high_score_flag"]
    )
    df["flow_high_primary_flag"] = (
        eligible & df["flow_view_high_score_flag"]
    )
    df["temporal_unusual_hour_flag"] = contains_reason(
        df["temporal_view_reason_codes"],
        "unusual_hour_of_day",
    )
    df["temporal_strong_flag"] = (
        eligible
        & df["temporal_view_high_score_flag"]
        & df["temporal_unusual_hour_flag"]
        & ~df["same_timestamp_user_ambiguous_flag"]
    )
    df["type_support_flag"] = (
        eligible & df["type_view_high_score_flag"]
    )
    df["rare_type_context_flag"] = (
        eligible
        & df["prior_user_tx_count_45d"].ge(
            args.min_user_history_for_rare_type
        )
        & df["type_frequency_smoothed_45d"].le(
            args.rare_type_context_threshold
        )
    )
    df["counterparty_context_flag"] = (
        eligible
        & df["counterparty_view_available"]
        & df["is_new_counterparty_45d"]
        & contains_reason(
            df["counterparty_view_reason_codes"],
            "user_usually_reuses_counterparties",
        )
    )
    df["rapid_cashout_support_flag"] = (
        eligible
        & outgoing_money_move
        & df["hours_since_prior_inflow"].le(
            args.rapid_cashout_window_hours
        )
        & df["flow_recent_inflow_ratio"].ge(
            args.rapid_cashout_ratio
        )
    )
    df["effective_flow_flag"] = (
        df["flow_high_primary_flag"]
        | df["rapid_cashout_support_flag"]
    )

    # Candidate rules: existing policy plus the validated rapid-cashout route.
    original_primary_count = (
        df["amount_primary_flag"].astype(int)
        + df["flow_high_primary_flag"].astype(int)
        + df["temporal_strong_flag"].astype(int)
    )
    existing_candidate = (
        (original_primary_count >= 2)
        | (
            (original_primary_count >= 1)
            & df["type_support_flag"]
        )
    )
    df["review_candidate_flag"] = (
        eligible
        & (
            existing_candidate
            | (
                df["amount_primary_flag"]
                & df["rapid_cashout_support_flag"]
            )
        )
    )

    rule_conditions = [
        df["amount_primary_flag"] & df["flow_high_primary_flag"],
        df["amount_primary_flag"] & df["rapid_cashout_support_flag"],
        df["amount_primary_flag"] & df["temporal_strong_flag"],
        df["flow_high_primary_flag"] & df["temporal_strong_flag"],
        df["amount_primary_flag"] & df["type_support_flag"],
        df["flow_high_primary_flag"] & df["type_support_flag"],
        df["temporal_strong_flag"] & df["type_support_flag"],
    ]
    rule_names = [
        "amount_plus_flow_high",
        "amount_plus_rapid_cashout",
        "amount_plus_temporal_strong",
        "flow_high_plus_temporal_strong",
        "amount_plus_type_high",
        "flow_high_plus_type_high",
        "temporal_strong_plus_type_high",
    ]
    df["review_candidate_rule"] = np.select(
        rule_conditions,
        rule_names,
        default="not_a_candidate",
    )

    # Transparent rank score.
    rapid_ratio_strength = (
        df["flow_recent_inflow_ratio"]
        .fillna(0.0)
        .div(args.rapid_cashout_ratio)
        .clip(lower=0.0, upper=1.0)
    )
    rapid_recency_strength = (
        1.0
        - df["hours_since_prior_inflow"]
        .fillna(args.rapid_cashout_window_hours)
        .div(args.rapid_cashout_window_hours)
    ).clip(lower=0.0, upper=1.0)
    df["rapid_cashout_strength"] = (
        0.60 * rapid_ratio_strength
        + 0.40 * rapid_recency_strength
    ).where(df["rapid_cashout_support_flag"], 0.0)

    df["amount_priority_component"] = np.where(
        df["amount_primary_flag"],
        0.40 * df["amount_view_score"].fillna(0.0),
        0.0,
    )
    df["flow_priority_component"] = np.where(
        df["effective_flow_flag"],
        0.30
        * np.maximum(
            df["flow_view_score"].fillna(0.0),
            df["rapid_cashout_strength"].fillna(0.0),
        ),
        0.0,
    )
    df["temporal_priority_component"] = np.where(
        df["temporal_strong_flag"],
        0.15 * df["temporal_view_score"].fillna(0.0),
        0.0,
    )
    df["type_priority_component"] = np.where(
        df["type_support_flag"],
        0.10 * df["type_view_score"].fillna(0.0),
        0.0,
    )
    df["counterparty_context_bonus_component"] = np.where(
        df["counterparty_context_flag"],
        0.05 * df["counterparty_view_score"].fillna(0.0),
        0.0,
    )

    df["review_priority_score"] = (
        df[
            [
                "amount_priority_component",
                "flow_priority_component",
                "temporal_priority_component",
                "type_priority_component",
                "counterparty_context_bonus_component",
            ]
        ]
        .sum(axis=1)
        .clip(lower=0.0, upper=1.0)
    )

    df["primary_modality_count"] = (
        df["amount_primary_flag"].astype(int)
        + df["effective_flow_flag"].astype(int)
        + df["temporal_strong_flag"].astype(int)
    )
    df["supporting_evidence_count"] = (
        df["type_support_flag"].astype(int)
        + df["counterparty_context_flag"].astype(int)
    )
    df["review_priority_sort_key"] = (
        10.0 * df["primary_modality_count"]
        + df["supporting_evidence_count"]
        + df["review_priority_score"]
    )
    df["review_reason_codes"] = df.apply(build_reason_codes, axis=1)

    # Candidate-level priority status. Official case-level status is assigned
    # after consolidation below.
    df["case_immediate_review_eligible"] = (
        df["review_candidate_flag"]
        & df["policy_scope"].eq("Core-Review")
    )
    df["review_case_id"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="string",
    )
    df["daily_case_rank"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="Int64",
    )
    df["operational_queue_flag"] = False

    core_alerts = df.loc[
        df["case_immediate_review_eligible"]
    ].copy()
    core_alerts_with_cases = assign_case_ids(
        core_alerts,
        case_window_seconds=args.case_window_seconds,
        amount_relative_tolerance=args.amount_relative_tolerance,
    )
    cases = summarize_cases(core_alerts_with_cases)

    if cases.empty:
        cases = pd.DataFrame(
            columns=[
                "review_case_id",
                "case_event_time",
                "case_last_event_time",
                "case_event_day",
                "user_token",
                "representative_record_id",
                "representative_type_label",
                "representative_transaction_group",
                "representative_direction",
                "representative_amount",
                "case_member_alert_count",
                "case_time_span_seconds",
                "case_type_labels",
                "case_candidate_rules",
                "case_reason_codes",
                "case_priority_score",
                "case_priority_sort_key",
                "case_has_amount_primary",
                "case_has_flow_evidence",
                "case_has_rapid_cashout",
                "case_has_temporal_strong",
                "case_has_type_support",
                "case_has_counterparty_context",
                "case_primary_modality_count",
                "case_review_high_flag",
            ]
        )
        cases["daily_case_rank"] = pd.Series(dtype="int64")
        cases["operational_queue_flag"] = pd.Series(dtype=bool)
        cases["operational_priority_tier"] = pd.Series(dtype="string")
    else:
        cases = cases.sort_values(
            [
                "case_event_day",
                "case_priority_sort_key",
                "case_priority_score",
                "case_event_time",
                "review_case_id",
            ],
            ascending=[True, False, False, True, True],
            kind="mergesort",
        ).copy()
        cases["daily_case_rank"] = (
            cases.groupby("case_event_day", sort=False).cumcount() + 1
        )
        cases["operational_queue_flag"] = (
            cases["daily_case_rank"]
            .le(args.operational_daily_capacity)
        )
        cases["operational_priority_tier"] = np.select(
            [
                cases["operational_queue_flag"]
                & cases["case_review_high_flag"],
                cases["operational_queue_flag"],
                cases["case_review_high_flag"],
            ],
            [
                "Review-High",
                "Review-Standard",
                "Review-High-Outside-Capacity",
            ],
            default="Review-Standard-Outside-Capacity",
        )
        cases = cases.sort_values(
            ["case_event_time", "review_case_id"],
            kind="mergesort",
        ).reset_index(drop=True)

    # Correct transaction-to-case mapping, preserving original row indices.
    if not core_alerts_with_cases.empty:
        case_assignment = core_alerts_with_cases[
            ["_original_index", "review_case_id"]
        ].copy().set_index("_original_index")
        df.loc[case_assignment.index, "review_case_id"] = (
            case_assignment["review_case_id"].astype("string")
        )

    if not cases.empty:
        case_map = cases.set_index("review_case_id")[
            [
                "daily_case_rank",
                "operational_queue_flag",
                "operational_priority_tier",
                "case_review_high_flag",
            ]
        ]
        ids = df["review_case_id"].astype("string")
        df["daily_case_rank"] = ids.map(
            case_map["daily_case_rank"]
        ).astype("Int64")
        df["operational_queue_flag"] = (
            ids.map(case_map["operational_queue_flag"])
            .fillna(False)
            .astype(bool)
        )
        df["operational_priority_tier"] = (
            ids.map(case_map["operational_priority_tier"])
            .fillna(pd.NA)
            .astype("string")
        )
    else:
        df["operational_priority_tier"] = pd.Series(
            pd.NA,
            index=df.index,
            dtype="string",
        )

    # Fill non-case operational statuses.
    df.loc[
        ~eligible,
        "operational_priority_tier",
    ] = "Not-Eligible"
    df.loc[
        eligible & ~df["review_candidate_flag"],
        "operational_priority_tier",
    ] = "No-Immediate-Review"
    df.loc[
        df["review_candidate_flag"]
        & ~df["case_immediate_review_eligible"],
        "operational_priority_tier",
    ] = "Monitor-Candidate"
    df.loc[
        df["case_immediate_review_eligible"]
        & ~df["operational_queue_flag"]
        & df["operational_priority_tier"].isna(),
        "operational_priority_tier",
    ] = "Outside-Operational-Capacity"

    # Capacity sensitivity at case level.
    capacity_rows: list[dict[str, object]] = []
    for capacity in capacity_grid:
        queued = cases.loc[
            cases["daily_case_rank"].le(capacity)
        ].copy()
        high_total = int(cases["case_review_high_flag"].sum())
        high_queued = int(queued["case_review_high_flag"].sum())
        daily_demand = (
            cases.groupby("case_event_day").size()
            if not cases.empty
            else pd.Series(dtype="int64")
        )

        capacity_rows.append(
            {
                "daily_capacity": int(capacity),
                "core_review_case_count": int(len(cases)),
                "queued_case_count": int(len(queued)),
                "queue_coverage_share": safe_divide(
                    len(queued), len(cases)
                ),
                "core_review_high_case_count": high_total,
                "queued_high_case_count": high_queued,
                "high_case_coverage_share": safe_divide(
                    high_queued, high_total
                ),
                "days_over_capacity": int(
                    daily_demand.gt(capacity).sum()
                ),
                "mean_daily_case_demand": float(
                    daily_demand.mean()
                ) if not daily_demand.empty else 0.0,
                "max_daily_case_demand": int(
                    daily_demand.max()
                ) if not daily_demand.empty else 0,
                "mean_capacity_utilization": float(
                    daily_demand.clip(upper=capacity)
                    .div(capacity)
                    .mean()
                ) if not daily_demand.empty else 0.0,
            }
        )

    capacity_summary = pd.DataFrame(capacity_rows)
    operational_capacity_row = capacity_summary.loc[
        capacity_summary["daily_capacity"].eq(
            args.operational_daily_capacity
        )
    ].iloc[0]

    # Reporting tables.
    rule_summary = (
        df.loc[df["review_candidate_flag"]]
        .groupby("review_candidate_rule", dropna=False)
        .agg(
            candidate_alert_count=("record_id", "size"),
            core_candidate_alert_count=(
                "case_immediate_review_eligible",
                "sum",
            ),
            queued_transaction_alert_count=(
                "operational_queue_flag",
                "sum",
            ),
            median_priority_score=("review_priority_score", "median"),
        )
        .reset_index()
        .sort_values(
            "candidate_alert_count",
            ascending=False,
            kind="mergesort",
        )
    )

    transaction_policy_summary = (
        df.loc[eligible]
        .groupby(["type_label", "transaction_group", "policy_scope"])
        .agg(
            eligible_transaction_count=("record_id", "size"),
            candidate_alert_count=("review_candidate_flag", "sum"),
            core_candidate_alert_count=(
                "case_immediate_review_eligible",
                "sum",
            ),
            queued_transaction_alert_count=(
                "operational_queue_flag",
                "sum",
            ),
            amount_primary_count=("amount_primary_flag", "sum"),
            flow_high_count=("flow_high_primary_flag", "sum"),
            rapid_cashout_support_count=(
                "rapid_cashout_support_flag",
                "sum",
            ),
            temporal_strong_count=("temporal_strong_flag", "sum"),
            type_support_count=("type_support_flag", "sum"),
            rare_type_context_count=("rare_type_context_flag", "sum"),
        )
        .reset_index()
    )
    transaction_policy_summary["candidate_rate"] = (
        transaction_policy_summary["candidate_alert_count"]
        / transaction_policy_summary["eligible_transaction_count"]
    )

    case_type_summary = (
        cases.groupby(
            [
                "representative_type_label",
                "representative_transaction_group",
                "representative_direction",
            ],
            dropna=False,
        )
        .agg(
            case_count=("review_case_id", "size"),
            case_member_alert_count=("case_member_alert_count", "sum"),
            multi_alert_case_count=(
                "case_member_alert_count",
                lambda series: int(series.gt(1).sum()),
            ),
            queued_case_count=("operational_queue_flag", "sum"),
            review_high_case_count=("case_review_high_flag", "sum"),
            queued_high_case_count=(
                "case_review_high_flag",
                lambda series: int(
                    (
                        series
                        & cases.loc[series.index, "operational_queue_flag"]
                    ).sum()
                ),
            ),
            median_case_priority_score=(
                "case_priority_score",
                "median",
            ),
            p95_case_priority_score=(
                "case_priority_score",
                lambda series: float(series.quantile(0.95)),
            ),
        )
        .reset_index()
        if not cases.empty
        else pd.DataFrame()
    )

    daily_case_summary = (
        cases.groupby("case_event_day")
        .agg(
            core_review_cases=("review_case_id", "size"),
            queued_cases=("operational_queue_flag", "sum"),
            review_high_cases=("case_review_high_flag", "sum"),
            queued_high_cases=(
                "case_review_high_flag",
                lambda series: int(
                    (
                        series
                        & cases.loc[series.index, "operational_queue_flag"]
                    ).sum()
                ),
            ),
        )
        .reset_index()
        if not cases.empty
        else pd.DataFrame(
            columns=[
                "case_event_day",
                "core_review_cases",
                "queued_cases",
                "review_high_cases",
                "queued_high_cases",
            ]
        )
    )
    daily_case_summary["operational_capacity"] = (
        args.operational_daily_capacity
    )
    daily_case_summary["over_capacity"] = (
        daily_case_summary["core_review_cases"]
        .gt(args.operational_daily_capacity)
    )

    queue_cases = cases.loc[
        cases["operational_queue_flag"]
    ].sort_values(
        ["case_event_day", "daily_case_rank", "case_event_time"],
        kind="mergesort",
    )

    top_case_examples = (
        queue_cases.sort_values(
            [
                "operational_priority_tier",
                "case_priority_sort_key",
                "case_priority_score",
                "case_event_time",
            ],
            ascending=[True, False, False, True],
            kind="mergesort",
        )
        .head(40)
        .reset_index(drop=True)
    )

    # Compact but complete transaction-level export.
    df.to_csv(
        outdir / "transactions_pmvars_v2.csv.gz",
        index=False,
        compression="gzip",
    )
    cases.to_csv(outdir / "all_review_cases.csv", index=False)
    queue_cases.to_csv(
        outdir / f"operator_case_queue_capacity_{args.operational_daily_capacity}.csv",
        index=False,
    )
    capacity_summary.to_csv(
        outdir / "case_capacity_sensitivity.csv",
        index=False,
    )
    rule_summary.to_csv(
        outdir / "candidate_rule_summary.csv",
        index=False,
    )
    transaction_policy_summary.to_csv(
        outdir / "transaction_policy_summary.csv",
        index=False,
    )
    case_type_summary.to_csv(
        outdir / "case_type_summary.csv",
        index=False,
    )
    daily_case_summary.to_csv(
        outdir / "daily_case_summary.csv",
        index=False,
    )
    top_case_examples.to_csv(
        outdir / "top_core_review_case_examples.csv",
        index=False,
    )

    # Figures suitable for later refinement in the article.
    if not daily_case_summary.empty:
        fig, ax = plt.subplots(figsize=(11, 5))
        days = pd.to_datetime(daily_case_summary["case_event_day"])
        ax.plot(days, daily_case_summary["core_review_cases"], marker="o")
        ax.plot(days, daily_case_summary["queued_cases"], marker="o")
        ax.axhline(
            args.operational_daily_capacity,
            linestyle="--",
            label="Daily capacity",
        )
        ax.set_title("Daily Core-Review Case Demand and Queue")
        ax.set_xlabel("Day")
        ax.set_ylabel("Cases")
        ax.legend(["Core cases", "Queued cases", "Daily capacity"])
        fig.autofmt_xdate()
        save_figure(fig, figures_dir / "01_daily_case_demand_and_queue.png")

    tier_counts = (
        cases["operational_priority_tier"]
        .value_counts()
        .rename_axis("tier")
        .reset_index(name="case_count")
    )
    if not tier_counts.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(tier_counts["tier"], tier_counts["case_count"])
        ax.set_title("Operational Priority Tiers at Case Level")
        ax.set_xlabel("Priority tier")
        ax.set_ylabel("Cases")
        ax.tick_params(axis="x", rotation=20)
        save_figure(
            fig,
            figures_dir / "02_case_priority_tier_distribution.png",
        )

    if not case_type_summary.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(
            case_type_summary["representative_type_label"],
            case_type_summary["case_count"],
        )
        ax.set_title("Core Review Case Distribution by Type")
        ax.set_xlabel("Representative transaction type")
        ax.set_ylabel("Cases")
        ax.tick_params(axis="x", rotation=25)
        save_figure(
            fig,
            figures_dir / "03_review_case_type_distribution.png",
        )

    consolidation = pd.DataFrame(
        {
            "stage04d_core_alerts": [int(len(core_alerts))],
            "core_cases_after_consolidation": [int(len(cases))],
            "queued_cases_at_capacity": [int(len(queue_cases))],
        }
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(consolidation.columns, consolidation.iloc[0].values)
    ax.set_title("Alert-to-Case Consolidation and Capacity Filtering")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=20)
    save_figure(
        fig,
        figures_dir / "04_alert_to_case_consolidation.png",
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        capacity_summary["daily_capacity"],
        capacity_summary["queued_case_count"],
        marker="o",
    )
    ax.plot(
        capacity_summary["daily_capacity"],
        capacity_summary["queued_high_case_count"],
        marker="o",
    )
    ax.set_title("Capacity Sensitivity of P-MVARS v2")
    ax.set_xlabel("Daily case capacity")
    ax.set_ylabel("Cases queued")
    ax.legend(["All queued cases", "Queued Review-High cases"])
    save_figure(fig, figures_dir / "05_capacity_sensitivity.png")

    candidate_alert_count = int(df["review_candidate_flag"].sum())
    core_alert_count = int(df["case_immediate_review_eligible"].sum())
    mapped_candidate_count = int(
        (
            df["review_candidate_flag"]
            & df["case_immediate_review_eligible"]
            & df["review_case_id"].notna()
        ).sum()
    )
    queued_alert_count = int(df["operational_queue_flag"].sum())

    summary = {
        "stage": "04d_pmvars_v2_official_operational_queue",
        "input_file": input_path.name,
        "input_rows": int(len(df)),
        "eligible_transaction_rows": int(eligible.sum()),
        "policy": {
            "method_name": (
                "P-MVARS v2 — Personalized Multi-View Anomaly "
                "Review Scoring"
            ),
            "primary_evidence": [
                "amount_high",
                "flow_high",
                "temporal_strong",
                "rapid_cashout_ratio_ge_0.90_within_1h",
            ],
            "supporting_evidence": [
                "original_type_high",
                "counterparty_context_for_ranking_and_explanation",
            ],
            "rare_type_policy": (
                "frequency <= 0.01 is retained as context/reason only; "
                "it cannot create a review candidate."
            ),
            "candidate_rule": (
                "Existing evidence policy OR "
                "(amount_high AND rapid_cashout)."
            ),
            "rapid_cashout_cannot_create_candidate_alone": True,
            "automatic_blocking": False,
            "fraud_probability_estimated": False,
        },
        "case_consolidation_policy": {
            "same_user": True,
            "same_type": True,
            "same_direction": True,
            "maximum_case_time_span_seconds": args.case_window_seconds,
            "amount_relative_tolerance": args.amount_relative_tolerance,
            "raw_alerts_preserved": True,
        },
        "transaction_type_policy": {
            "core_immediate_review_types": sorted(CORE_TYPES_DEFAULT),
            "monitor_only_types": sorted(MONITOR_TYPES_DEFAULT),
            "excluded_types": sorted(EXCLUDED_TYPES_DEFAULT),
        },
        "operational_capacity": {
            "daily_case_capacity": args.operational_daily_capacity,
            "capacity_grid": capacity_grid,
        },
        "results": {
            "candidate_alert_count": candidate_alert_count,
            "core_candidate_alert_count": core_alert_count,
            "core_review_case_count": int(len(cases)),
            "multi_alert_case_count": int(
                (cases["case_member_alert_count"].gt(1).sum())
            ) if not cases.empty else 0,
            "operational_queued_case_count": int(len(queue_cases)),
            "operational_queued_transaction_alert_count": queued_alert_count,
            "operational_review_high_case_count": int(
                cases["case_review_high_flag"].sum()
            ) if not cases.empty else 0,
            "operational_queued_high_case_count": int(
                (
                    queue_cases["case_review_high_flag"]
                ).sum()
            ) if not queue_cases.empty else 0,
            "operational_days_over_capacity": int(
                operational_capacity_row["days_over_capacity"]
            ),
            "transaction_to_case_mapping": {
                "core_candidate_alerts_with_case_id": mapped_candidate_count,
                "core_candidate_alerts_total": core_alert_count,
                "mapping_complete": mapped_candidate_count == core_alert_count,
            },
        },
        "scientific_status": {
            "future_data_used_for_row_level_scoring": False,
            "synthetic_labels_used": False,
            "human_review_cases_are_behavioral_priorities": True,
        },
        "gate_status": (
            "READY_FOR_STAGE_05A2 — construct contract-driven synthetic "
            "benchmark and use an independent test seed."
        ),
    }
    with open(
        outdir / "pmvars_v2_operational_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 88)
    print("STAGE 04D COMPLETED: P-MVARS v2 OFFICIAL OPERATIONAL QUEUE")
    print("=" * 88)
    print(f"Input rows: {len(df)}")
    print(f"Eligible transactions: {int(eligible.sum())}")
    print(f"Review candidate alerts: {candidate_alert_count}")
    print(f"Core candidate alerts: {core_alert_count}")
    print(f"Core review cases: {len(cases)}")
    print(
        "Queued cases at operational capacity "
        f"{args.operational_daily_capacity}: {len(queue_cases)}"
    )
    print(
        "Queued Review-High cases: "
        f"{int(queue_cases['case_review_high_flag'].sum()) if not queue_cases.empty else 0}"
    )
    print(
        "Transaction-to-case mapping complete: "
        f"{mapped_candidate_count == core_alert_count}"
    )
    print(f"Outputs written to: {outdir}")
    print(
        "Gate decision: STOP HERE and review official real-data policy "
        "outputs before Stage 05A2."
    )


if __name__ == "__main__":
    main()
