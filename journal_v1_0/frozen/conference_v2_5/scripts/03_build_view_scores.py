#!/usr/bin/env python3
"""
Stage 03 — Explainable Preliminary View Scoring
Project:
A Personalized Multi-View Anomaly Scoring Framework for Digital Financial Transactions

Purpose
-------
This stage converts the strictly causal behavioral features produced in Stage 02
into five separate, interpretable anomaly-evidence scores:

1) Amount      : Is the transaction amount atypical relative to the selected
                 causal amount reference?
2) Temporal    : Is the time-of-day / day-of-week / local activity intensity
                 atypical for the user?
3) Type        : Is the transaction type, or a preceding-type -> current-type
                 transition, rare for the user?
4) Counterparty: Is the counterparty new or weakly established relative to the
                 user's recent behavior?
5) Flow        : For outgoing transfers only, does the transaction rapidly move
                 a substantial fraction of recent incoming funds?

Important scientific boundaries
-------------------------------
- Scores are anomaly-evidence severities in [0, 1], NOT fraud probabilities.
- This stage does NOT train an ML anomaly detector.
- This stage does NOT fuse views into a final risk score.
- This stage does NOT label a transaction as fraud.
- All operational score inputs were built causally in Stage 02; this script
  does not use future transaction data for any row-level score.
- Missing counterparties are retained. The counterparty view is simply absent
  for such transactions; missingness is never converted into an anomaly by
  itself.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EPS = 1e-12
CORE_TYPES = ["deposit", "purchase", "transfer"]
EXCLUDED_TYPES = {"fee", "gift"}


# ---------------------------------------------------------------------
# Configuration and argument parsing
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Stage 02 causal features into separate explainable "
            "behavioral-view anomaly scores."
        )
    )
    parser.add_argument(
        "--input",
        default="outputs/02_causal_features/transactions_causal_features.csv.gz",
        help="Stage 02 feature CSV.GZ input.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/03_view_scores",
        help="Output directory. Default: outputs/03_view_scores",
    )
    parser.add_argument(
        "--high-score-threshold",
        type=float,
        default=0.75,
        help=(
            "Preliminary per-view severity threshold used only for diagnostics "
            "and alert examples; it is not a final decision threshold. "
            "Default: 0.75"
        ),
    )
    parser.add_argument(
        "--min-confidence-for-high-score",
        type=float,
        default=0.60,
        help=(
            "Minimum view confidence required to mark a high-score diagnostic "
            "flag. Default: 0.60"
        ),
    )
    parser.add_argument(
        "--top-n-per-view",
        type=int,
        default=50,
        help="Number of top scored examples exported for each view. Default: 50",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------
# Validation and low-level helpers
# ---------------------------------------------------------------------

def ensure_columns(df: pd.DataFrame) -> None:
    required = {
        "record_id",
        "user_token",
        "transaction_token",
        "event_time",
        "amount",
        "abs_amount",
        "direction",
        "type_label",
        "transaction_group",
        "counterparty_available",
        "counterparty_missing_unexpected_flag",
        "scoring_window_flag",
        "model_eligible_flag",
        "model_eligibility_reason",
        "amount_baseline_level",
        "amount_baseline_count",
        "amount_log_delta_to_median",
        "amount_abs_robust_z",
        "amount_prior_percentile",
        "prior_user_tx_count_45d",
        "hour_frequency_smoothed_45d",
        "dow_frequency_smoothed_45d",
        "hours_since_prior_user_tx",
        "prior_user_tx_count_15m",
        "prior_user_tx_count_1h",
        "prior_user_tx_count_6h",
        "type_frequency_smoothed_45d",
        "transition_feature_available",
        "transition_probability_smoothed_45d",
        "same_timestamp_user_ambiguous_flag",
        "prior_user_counterparty_count_45d",
        "is_new_counterparty_45d",
        "prior_user_distinct_counterparty_count_45d",
        "prior_inflow_amount_1h",
        "prior_inflow_amount_24h",
        "hours_since_prior_inflow",
        "current_outflow_to_prior_inflow_ratio_1h",
        "current_outflow_to_prior_inflow_ratio_24h",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "Input is not a compatible Stage 02 feature file. Missing columns: "
            f"{missing}"
        )


def coerce_bool(series: pd.Series) -> pd.Series:
    """Safely parse bool-like CSV values."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"true", "1", "yes", "y", "t"})


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def clip01(values: pd.Series | np.ndarray) -> pd.Series:
    return pd.Series(values).clip(lower=0.0, upper=1.0)


def finite_mask(series: pd.Series) -> pd.Series:
    values = numeric(series)
    return pd.Series(np.isfinite(values.to_numpy()), index=series.index)


def surprise_score_from_probability(probability: pd.Series) -> pd.Series:
    """
    Convert a smoothed causal frequency p into a monotonic surprise score.

    A rare event has low p and a score near 1. The normalization is fixed,
    transparent, and does not estimate a distribution from future data.
    """
    probability = numeric(probability)
    valid = probability.notna() & np.isfinite(probability) & (probability > 0)
    clipped = probability.clip(lower=EPS, upper=1.0)
    surprise = -np.log(clipped)
    score = 1.0 - np.exp(-surprise / 3.0)
    score = clip01(score)
    score.loc[~valid] = np.nan
    return score


def bounded_log_score(values: pd.Series, scale: float) -> pd.Series:
    """Monotonic, bounded score for a non-negative magnitude."""
    values = numeric(values)
    valid = values.notna() & np.isfinite(values) & (values >= 0)
    score = 1.0 - np.exp(-values.clip(lower=0.0) / scale)
    score = clip01(score)
    score.loc[~valid] = np.nan
    return score


def count_confidence(counts: pd.Series, target_count: float = 50.0) -> pd.Series:
    """
    Confidence grows with historical support but never uses a hard future-based
    calibration. At the Stage 02 minimum user-type support of 10 events this
    is already meaningful; around 50 observations it saturates.
    """
    counts = numeric(counts).clip(lower=0.0)
    conf = np.log1p(counts) / math.log1p(target_count)
    return clip01(conf)


def user_history_confidence(counts: pd.Series, target_count: float = 100.0) -> pd.Series:
    counts = numeric(counts).clip(lower=0.0)
    conf = np.log1p(counts) / math.log1p(target_count)
    return clip01(conf)


def make_reason_codes(parts: Iterable[str]) -> str:
    selected = [part for part in parts if part]
    return ";".join(selected)


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# Individual view scoring
# ---------------------------------------------------------------------

def build_amount_view(df: pd.DataFrame) -> None:
    """Build amount-deviation severity and confidence."""
    eligible = df["model_eligible_flag"]
    level = df["amount_baseline_level"].fillna("unavailable").astype(str)
    count = numeric(df["amount_baseline_count"])
    abs_z = numeric(df["amount_abs_robust_z"])
    tail_percentile = numeric(df["amount_prior_percentile"])

    tail_distance = 2.0 * (tail_percentile - 0.5).abs()
    tail_distance = clip01(tail_distance)
    z_component = bounded_log_score(abs_z, scale=3.0)

    raw_score = 0.70 * z_component + 0.30 * tail_distance
    raw_score = raw_score.where(z_component.notna(), tail_distance)

    level_factor = level.map(
        {
            "user_type": 1.00,
            "global_type": 0.72,
            "user_group": 0.60,
        }
    ).fillna(0.0)

    confidence = count_confidence(count, target_count=50.0) * level_factor
    available = eligible & level.ne("unavailable") & raw_score.notna()

    df["amount_view_available"] = available
    df["amount_view_score"] = raw_score.where(available)
    df["amount_view_confidence"] = confidence.where(available)
    df["amount_view_weighted_score"] = (
        df["amount_view_score"] * df["amount_view_confidence"]
    )

    delta = numeric(df["amount_log_delta_to_median"])
    reasons: list[str] = []
    for idx in df.index:
        if not bool(available.loc[idx]):
            reasons.append("")
            continue

        parts: list[str] = []
        if pd.notna(abs_z.loc[idx]) and abs_z.loc[idx] >= 3.5:
            if delta.loc[idx] >= 0:
                parts.append("amount_far_above_reference")
            else:
                parts.append("amount_far_below_reference")
        elif pd.notna(tail_distance.loc[idx]) and tail_distance.loc[idx] >= 0.90:
            parts.append("amount_in_extreme_historical_tail")

        parts.append(f"amount_reference_{level.loc[idx]}")
        reasons.append(make_reason_codes(parts))

    df["amount_view_reason_codes"] = reasons


def build_temporal_view(df: pd.DataFrame) -> None:
    """Build time rarity and personalized velocity evidence."""
    eligible = df["model_eligible_flag"]
    user_history = numeric(df["prior_user_tx_count_45d"])

    hour_rarity = surprise_score_from_probability(
        df["hour_frequency_smoothed_45d"]
    )
    dow_rarity = surprise_score_from_probability(
        df["dow_frequency_smoothed_45d"]
    )

    gap_hours = numeric(df["hours_since_prior_user_tx"])
    rapid_gap = np.exp(-gap_hours.clip(lower=0.0) / 0.50)
    rapid_gap = clip01(rapid_gap)
    rapid_gap.loc[gap_hours.isna()] = np.nan

    # Expected transaction counts derive only from the user's preceding 45-day
    # history. A floor of one avoids unstable inflation for very low-rate users.
    horizon_hours = 45.0 * 24.0
    expected_15m = (user_history * 0.25 / horizon_hours).clip(lower=1.0)
    expected_1h = (user_history * 1.0 / horizon_hours).clip(lower=1.0)
    expected_6h = (user_history * 6.0 / horizon_hours).clip(lower=1.0)

    observed_15m = numeric(df["prior_user_tx_count_15m"]) + 1.0
    observed_1h = numeric(df["prior_user_tx_count_1h"]) + 1.0
    observed_6h = numeric(df["prior_user_tx_count_6h"]) + 1.0

    intensity_15m = observed_15m / expected_15m
    intensity_1h = observed_1h / expected_1h
    intensity_6h = observed_6h / expected_6h

    def intensity_to_score(intensity: pd.Series) -> pd.Series:
        excess = (intensity - 1.0).clip(lower=0.0)
        return clip01(1.0 - np.exp(-excess / 3.0))

    burst_score = pd.concat(
        [
            intensity_to_score(intensity_15m),
            intensity_to_score(intensity_1h),
            intensity_to_score(intensity_6h),
        ],
        axis=1,
    ).max(axis=1)

    clock_rarity = 0.70 * hour_rarity + 0.30 * dow_rarity
    raw_score = (
        0.40 * clock_rarity
        + 0.30 * rapid_gap
        + 0.30 * burst_score
    )

    confidence = user_history_confidence(user_history, target_count=100.0)
    available = eligible & raw_score.notna() & (user_history > 0)

    df["temporal_view_available"] = available
    df["temporal_hour_rarity_score"] = hour_rarity.where(available)
    df["temporal_dow_rarity_score"] = dow_rarity.where(available)
    df["temporal_rapid_gap_score"] = rapid_gap.where(available)
    df["temporal_burst_score"] = burst_score.where(available)
    df["temporal_max_activity_intensity"] = pd.concat(
        [intensity_15m, intensity_1h, intensity_6h], axis=1
    ).max(axis=1).where(available)
    df["temporal_view_score"] = raw_score.where(available)
    df["temporal_view_confidence"] = confidence.where(available)
    df["temporal_view_weighted_score"] = (
        df["temporal_view_score"] * df["temporal_view_confidence"]
    )

    reasons: list[str] = []
    for idx in df.index:
        if not bool(available.loc[idx]):
            reasons.append("")
            continue

        parts: list[str] = []
        if pd.notna(hour_rarity.loc[idx]) and hour_rarity.loc[idx] >= 0.65:
            parts.append("unusual_hour_of_day")
        if pd.notna(dow_rarity.loc[idx]) and dow_rarity.loc[idx] >= 0.55:
            parts.append("unusual_day_of_week")
        if pd.notna(gap_hours.loc[idx]) and gap_hours.loc[idx] <= 0.25:
            parts.append("very_short_inter_transaction_gap")
        if pd.notna(burst_score.loc[idx]) and burst_score.loc[idx] >= 0.60:
            parts.append("elevated_personal_activity_burst")
        reasons.append(make_reason_codes(parts))

    df["temporal_view_reason_codes"] = reasons


def build_type_view(df: pd.DataFrame) -> None:
    """Build transaction-type rarity and transition surprise evidence."""
    eligible = df["model_eligible_flag"]
    user_history = numeric(df["prior_user_tx_count_45d"])

    type_rarity = surprise_score_from_probability(
        df["type_frequency_smoothed_45d"]
    )

    transition_available = (
        coerce_bool(df["transition_feature_available"])
        & ~coerce_bool(df["same_timestamp_user_ambiguous_flag"])
    )

    transition_rarity = surprise_score_from_probability(
        df["transition_probability_smoothed_45d"]
    )
    transition_rarity = transition_rarity.where(transition_available)

    raw_score = 0.45 * type_rarity + 0.55 * transition_rarity
    raw_score = raw_score.where(transition_rarity.notna(), type_rarity)

    # A valid transition adds a modest confidence benefit, but the type score
    # remains usable even when same-time records make sequencing ambiguous.
    base_conf = user_history_confidence(user_history, target_count=100.0)
    confidence = base_conf * np.where(transition_available, 1.0, 0.85)
    available = eligible & raw_score.notna() & (user_history > 0)

    df["type_view_available"] = available
    df["type_rarity_score"] = type_rarity.where(available)
    df["type_transition_rarity_score"] = transition_rarity.where(available)
    df["type_transition_used_flag"] = (
        transition_available & available
    )
    df["type_view_score"] = raw_score.where(available)
    df["type_view_confidence"] = pd.Series(confidence, index=df.index).where(available)
    df["type_view_weighted_score"] = (
        df["type_view_score"] * df["type_view_confidence"]
    )

    reasons: list[str] = []
    for idx in df.index:
        if not bool(available.loc[idx]):
            reasons.append("")
            continue

        parts: list[str] = []
        if pd.notna(type_rarity.loc[idx]) and type_rarity.loc[idx] >= 0.60:
            parts.append("rare_transaction_type_for_user")
        if (
            bool(transition_available.loc[idx])
            and pd.notna(transition_rarity.loc[idx])
            and transition_rarity.loc[idx] >= 0.60
        ):
            parts.append("rare_transaction_type_transition")
        if not bool(transition_available.loc[idx]):
            parts.append("transition_not_used_due_to_ambiguous_or_missing_sequence")
        reasons.append(make_reason_codes(parts))

    df["type_view_reason_codes"] = reasons


def build_counterparty_view(df: pd.DataFrame) -> None:
    """
    Build counterparty novelty evidence.

    Crucially, missing counterparty identifiers are NOT scored as anomalous.
    The view is marked unavailable for such rows.
    """
    eligible = df["model_eligible_flag"]
    counterparty_available = coerce_bool(df["counterparty_available"])
    user_history = numeric(df["prior_user_tx_count_45d"])
    prior_count = numeric(df["prior_user_counterparty_count_45d"])
    distinct_count = numeric(df["prior_user_distinct_counterparty_count_45d"])
    new_counterparty = coerce_bool(df["is_new_counterparty_45d"])

    novelty_propensity = distinct_count / user_history.clip(lower=1.0)
    novelty_propensity = clip01(novelty_propensity)

    # A new counterparty is stronger evidence for users who normally reuse a
    # compact set of counterparties. For users who frequently transact with new
    # counterparties, the same event is intentionally weaker evidence.
    new_score = 0.60 + 0.40 * (1.0 - novelty_propensity)
    repeat_score = 1.0 / (1.0 + prior_count.clip(lower=0.0))
    raw_score = pd.Series(
        np.where(new_counterparty, new_score, repeat_score),
        index=df.index,
        dtype=float,
    )

    confidence = user_history_confidence(user_history, target_count=100.0)
    available = (
        eligible
        & counterparty_available
        & prior_count.notna()
        & (user_history > 0)
    )

    df["counterparty_view_available"] = available
    df["counterparty_novelty_propensity_45d"] = novelty_propensity.where(available)
    df["counterparty_view_score"] = raw_score.where(available)
    df["counterparty_view_confidence"] = confidence.where(available)
    df["counterparty_view_weighted_score"] = (
        df["counterparty_view_score"] * df["counterparty_view_confidence"]
    )

    reasons: list[str] = []
    for idx in df.index:
        if not bool(available.loc[idx]):
            reasons.append("")
            continue

        parts: list[str] = []
        if bool(new_counterparty.loc[idx]):
            parts.append("new_counterparty_in_45d_history")
            if novelty_propensity.loc[idx] <= 0.30:
                parts.append("user_usually_reuses_counterparties")
        elif prior_count.loc[idx] <= 1:
            parts.append("weak_prior_counterparty_relationship")
        reasons.append(make_reason_codes(parts))

    df["counterparty_view_reason_codes"] = reasons


def build_flow_view(df: pd.DataFrame) -> None:
    """
    Build rapid-fund-movement evidence for outgoing transfers only.

    Purchases, fees, bills, and deposits are deliberately excluded here. The
    goal is to capture a potentially review-worthy pattern of substantial money
    movement shortly after incoming funds, not to claim that every purchase
    after a deposit is suspicious.
    """
    eligible = df["model_eligible_flag"]
    applicable = (
        eligible
        & df["direction"].astype(str).eq("outflow")
        & df["transaction_group"].astype(str).eq("outgoing_transfer")
    )

    ratio_1h = numeric(df["current_outflow_to_prior_inflow_ratio_1h"])
    ratio_24h = numeric(df["current_outflow_to_prior_inflow_ratio_24h"])

    best_ratio = ratio_1h.where(ratio_1h.notna(), ratio_24h)
    ratio_available = best_ratio.notna() & np.isfinite(best_ratio) & (best_ratio > 0)

    # Score begins increasing only after the outflow reaches at least half of
    # recent incoming funds. It is high when a transaction is many times larger.
    ratio_score = (
        np.log2(best_ratio.clip(lower=EPS) / 0.50) / 4.0
    )
    ratio_score = clip01(ratio_score)
    ratio_score.loc[~ratio_available] = np.nan

    inflow_age = numeric(df["hours_since_prior_inflow"])
    recency_score = np.exp(-inflow_age.clip(lower=0.0) / 6.0)
    recency_score = clip01(recency_score)
    recency_score.loc[inflow_age.isna()] = np.nan

    raw_score = ratio_score * (0.60 + 0.40 * recency_score)
    user_history = numeric(df["prior_user_tx_count_45d"])
    confidence = user_history_confidence(user_history, target_count=100.0)
    available = applicable & ratio_available & raw_score.notna()

    df["flow_view_applicable_flag"] = applicable
    df["flow_view_available"] = available
    df["flow_recent_inflow_ratio"] = best_ratio.where(available)
    df["flow_ratio_score"] = ratio_score.where(available)
    df["flow_inflow_recency_score"] = recency_score.where(available)
    df["flow_view_score"] = raw_score.where(available)
    df["flow_view_confidence"] = confidence.where(available)
    df["flow_view_weighted_score"] = (
        df["flow_view_score"] * df["flow_view_confidence"]
    )

    reasons: list[str] = []
    for idx in df.index:
        if not bool(available.loc[idx]):
            reasons.append("")
            continue

        parts: list[str] = []
        if pd.notna(ratio_1h.loc[idx]) and ratio_1h.loc[idx] >= 1.0:
            parts.append("outflow_matches_or_exceeds_prior_1h_inflow")
        elif pd.notna(ratio_24h.loc[idx]) and ratio_24h.loc[idx] >= 1.0:
            parts.append("outflow_matches_or_exceeds_prior_24h_inflow")
        elif best_ratio.loc[idx] >= 0.50:
            parts.append("substantial_outflow_relative_to_recent_inflow")
        if pd.notna(inflow_age.loc[idx]) and inflow_age.loc[idx] <= 1.0:
            parts.append("recent_inflow_within_one_hour")
        reasons.append(make_reason_codes(parts))

    df["flow_view_reason_codes"] = reasons


# ---------------------------------------------------------------------
# Diagnostics and reporting
# ---------------------------------------------------------------------

def make_summary_tables(
    df: pd.DataFrame,
    outdir: Path,
    high_score_threshold: float,
    min_confidence: float,
    top_n_per_view: int,
) -> dict:
    view_names = ["amount", "temporal", "type", "counterparty", "flow"]
    eligible = df["model_eligible_flag"]

    for view in view_names:
        score_col = f"{view}_view_score"
        confidence_col = f"{view}_view_confidence"
        available_col = f"{view}_view_available"
        alert_col = f"{view}_view_high_score_flag"

        available = coerce_bool(df[available_col])
        score = numeric(df[score_col])
        confidence = numeric(df[confidence_col])

        df[alert_col] = (
            eligible
            & available
            & score.ge(high_score_threshold)
            & confidence.ge(min_confidence)
        )

    high_flag_cols = [f"{view}_view_high_score_flag" for view in view_names]
    df["high_score_view_count"] = (
        df[high_flag_cols].astype(int).sum(axis=1)
    )
    df["any_high_score_view_flag"] = df["high_score_view_count"].gt(0)

    # Score distribution / coverage summary.
    rows = []
    for view in view_names:
        score = numeric(df.loc[eligible, f"{view}_view_score"])
        confidence = numeric(df.loc[eligible, f"{view}_view_confidence"])
        scored = score.dropna()
        alert_flag = df.loc[eligible, f"{view}_view_high_score_flag"]

        rows.append(
            {
                "view": view,
                "eligible_rows": int(eligible.sum()),
                "available_rows": int(scored.shape[0]),
                "availability_share_of_eligible": (
                    float(scored.shape[0] / max(int(eligible.sum()), 1))
                ),
                "score_p50": float(scored.quantile(0.50)) if not scored.empty else math.nan,
                "score_p90": float(scored.quantile(0.90)) if not scored.empty else math.nan,
                "score_p95": float(scored.quantile(0.95)) if not scored.empty else math.nan,
                "score_p99": float(scored.quantile(0.99)) if not scored.empty else math.nan,
                "score_max": float(scored.max()) if not scored.empty else math.nan,
                "confidence_p50": float(confidence.dropna().quantile(0.50)) if confidence.notna().any() else math.nan,
                "high_score_count": int(alert_flag.sum()),
                "high_score_rate_of_available": (
                    float(alert_flag.sum() / max(scored.shape[0], 1))
                ),
            }
        )

    view_summary = pd.DataFrame(rows)
    view_summary.to_csv(outdir / "view_score_summary.csv", index=False)

    # Reporting by transaction type.
    aggregation: dict[str, tuple[str, object]] = {
        "transaction_count": ("record_id", "size"),
        "eligible_count": ("model_eligible_flag", "sum"),
    }
    for view in view_names:
        aggregation[f"{view}_available_count"] = (
            f"{view}_view_available",
            "sum",
        )
        aggregation[f"{view}_high_score_count"] = (
            f"{view}_view_high_score_flag",
            "sum",
        )
        aggregation[f"{view}_score_median"] = (
            f"{view}_view_score",
            "median",
        )
        aggregation[f"{view}_score_p95"] = (
            f"{view}_view_score",
            lambda values: float(pd.to_numeric(values, errors="coerce").quantile(0.95)),
        )

    by_type = (
        df.loc[eligible]
        .groupby(["type_label", "transaction_group"], observed=True)
        .agg(**aggregation)
        .reset_index()
        .sort_values("eligible_count", ascending=False)
    )

    for view in view_names:
        available_col = f"{view}_available_count"
        high_col = f"{view}_high_score_count"
        by_type[f"{view}_availability_share"] = (
            by_type[available_col] / by_type["eligible_count"].clip(lower=1)
        )
        by_type[f"{view}_high_score_rate"] = (
            by_type[high_col] / by_type[available_col].clip(lower=1)
        )

    by_type.to_csv(outdir / "view_score_coverage_by_type.csv", index=False)

    # Pairwise alert overlap: Jaccard among high-score diagnostic sets.
    overlap = pd.DataFrame(index=view_names, columns=view_names, dtype=float)
    for left in view_names:
        left_set = set(df.index[df[f"{left}_view_high_score_flag"]])
        for right in view_names:
            right_set = set(df.index[df[f"{right}_view_high_score_flag"]])
            union = left_set | right_set
            overlap.loc[left, right] = (
                len(left_set & right_set) / len(union) if union else 0.0
            )
    overlap.to_csv(outdir / "view_high_score_jaccard_overlap.csv")

    # Reason-code prevalence among eligible rows.
    reason_rows = []
    for view in view_names:
        reason_col = f"{view}_view_reason_codes"
        alert_col = f"{view}_view_high_score_flag"
        values = df.loc[df[alert_col], reason_col].fillna("").astype(str)
        counter: dict[str, int] = {}
        for item in values:
            for code in [piece for piece in item.split(";") if piece]:
                counter[code] = counter.get(code, 0) + 1
        for code, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
            reason_rows.append(
                {
                    "view": view,
                    "reason_code": code,
                    "high_score_transaction_count": count,
                }
            )
    pd.DataFrame(reason_rows).to_csv(
        outdir / "high_score_reason_code_summary.csv",
        index=False,
    )

    # Pseudonymized top examples for manual, qualitative review.
    top_rows = []
    keep_cols = [
        "record_id",
        "user_token",
        "transaction_token",
        "event_time",
        "type_label",
        "transaction_group",
        "direction",
        "amount",
        "counterparty_available",
        "counterparty_missing_unexpected_flag",
        "same_timestamp_user_ambiguous_flag",
        "high_score_view_count",
    ]
    for view in view_names:
        score_col = f"{view}_view_score"
        conf_col = f"{view}_view_confidence"
        weighted_col = f"{view}_view_weighted_score"
        reason_col = f"{view}_view_reason_codes"
        subset = df.loc[
            eligible & df[score_col].notna(),
            keep_cols + [score_col, conf_col, weighted_col, reason_col],
        ].copy()
        subset = subset.nlargest(top_n_per_view, score_col)
        subset.insert(0, "view", view)
        subset = subset.rename(
            columns={
                score_col: "view_score",
                conf_col: "view_confidence",
                weighted_col: "view_weighted_score",
                reason_col: "reason_codes",
            }
        )
        top_rows.append(subset)

    top_alerts = pd.concat(top_rows, ignore_index=True)
    top_alerts.to_csv(outdir / "top_scored_examples_by_view.csv", index=False)

    # Compact combined table for high-score diagnostics only.
    view_score_cols = [f"{view}_view_score" for view in view_names]
    view_conf_cols = [f"{view}_view_confidence" for view in view_names]
    view_reason_cols = [f"{view}_view_reason_codes" for view in view_names]
    high_alerts = df.loc[
        eligible & df["any_high_score_view_flag"],
        keep_cols + view_score_cols + view_conf_cols + view_reason_cols,
    ].copy()
    high_alerts.to_csv(outdir / "high_score_diagnostic_candidates.csv", index=False)

    return {
        "view_names": view_names,
        "eligible": eligible,
        "view_summary": view_summary,
        "by_type": by_type,
        "overlap": overlap,
        "top_alerts": top_alerts,
        "high_alerts": high_alerts,
    }


def make_figures(
    results: dict,
    outdir: Path,
) -> None:
    figures_dir = outdir / "figures"
    figures_dir.mkdir(exist_ok=True)

    view_summary = results["view_summary"].copy()
    by_type = results["by_type"].copy()
    overlap = results["overlap"].copy()

    # Figure 1 — p95 severity by view.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(view_summary["view"], view_summary["score_p95"])
    ax.set_title("95th-Percentile Preliminary Severity by Behavioral View")
    ax.set_xlabel("Behavioral View")
    ax.set_ylabel("Score at 95th Percentile")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, figures_dir / "01_view_score_p95.png")

    # Figure 2 — high-score diagnostic rate by view.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(view_summary["view"], view_summary["high_score_rate_of_available"])
    ax.set_title("Preliminary High-Score Rate by Behavioral View")
    ax.set_xlabel("Behavioral View")
    ax.set_ylabel("High-Score Rate Among Available Rows")
    ax.set_ylim(bottom=0.0)
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, figures_dir / "02_high_score_rate_by_view.png")

    # Figure 3 — high-score rate by core transaction type and view.
    core = by_type.loc[by_type["type_label"].isin(CORE_TYPES)].copy()
    if not core.empty:
        views = ["amount", "temporal", "type", "counterparty", "flow"]
        x = np.arange(len(core))
        width = 0.15
        fig, ax = plt.subplots(figsize=(12, 5))
        for index, view in enumerate(views):
            ax.bar(
                x + (index - 2) * width,
                core[f"{view}_high_score_rate"],
                width=width,
                label=view,
            )
        ax.set_title("Preliminary High-Score Rate in Core Transaction Types")
        ax.set_xlabel("Transaction Type")
        ax.set_ylabel("High-Score Rate Among Available Rows")
        ax.set_xticks(x)
        ax.set_xticklabels(core["type_label"])
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        save_figure(fig, figures_dir / "03_high_score_rate_core_types.png")

    # Figure 4 — Jaccard overlap of high-score view sets.
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(overlap.to_numpy(dtype=float), vmin=0.0, vmax=1.0)
    ax.set_title("Jaccard Overlap of Preliminary High-Score View Sets")
    ax.set_xticks(np.arange(len(overlap.columns)))
    ax.set_yticks(np.arange(len(overlap.index)))
    ax.set_xticklabels(overlap.columns, rotation=35, ha="right")
    ax.set_yticklabels(overlap.index)
    for row in range(overlap.shape[0]):
        for col in range(overlap.shape[1]):
            ax.text(
                col,
                row,
                f"{overlap.iloc[row, col]:.2f}",
                ha="center",
                va="center",
            )
    fig.colorbar(image, ax=ax, label="Jaccard Similarity")
    save_figure(fig, figures_dir / "04_high_score_view_overlap.png")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    if not 0.0 < args.high_score_threshold < 1.0:
        raise ValueError("--high-score-threshold must be between 0 and 1.")
    if not 0.0 <= args.min_confidence_for_high_score <= 1.0:
        raise ValueError(
            "--min-confidence-for-high-score must be between 0 and 1."
        )
    if args.top_n_per_view <= 0:
        raise ValueError("--top-n-per-view must be positive.")

    input_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    df = pd.read_csv(input_path, compression="infer", low_memory=False)
    ensure_columns(df)

    # Canonical types for computation.
    df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce")
    df["model_eligible_flag"] = coerce_bool(df["model_eligible_flag"])
    df["scoring_window_flag"] = coerce_bool(df["scoring_window_flag"])
    df["counterparty_available"] = coerce_bool(df["counterparty_available"])
    df["counterparty_missing_unexpected_flag"] = coerce_bool(
        df["counterparty_missing_unexpected_flag"]
    )
    df["same_timestamp_user_ambiguous_flag"] = coerce_bool(
        df["same_timestamp_user_ambiguous_flag"]
    )

    # Strict row-level scoring: every feature used below comes from Stage 02 and
    # was computed using only strictly earlier timestamps.
    build_amount_view(df)
    build_temporal_view(df)
    build_type_view(df)
    build_counterparty_view(df)
    build_flow_view(df)

    results = make_summary_tables(
        df=df,
        outdir=outdir,
        high_score_threshold=args.high_score_threshold,
        min_confidence=args.min_confidence_for_high_score,
        top_n_per_view=args.top_n_per_view,
    )
    make_figures(results, outdir)

    output_path = outdir / "transactions_view_scores.csv.gz"
    df.to_csv(
        output_path,
        index=False,
        compression="gzip",
        date_format="%Y-%m-%d %H:%M:%S",
    )

    eligible = df["model_eligible_flag"]
    high_candidate_count = int(
        (eligible & df["any_high_score_view_flag"]).sum()
    )

    summary = {
        "stage": "03_explainable_preliminary_view_scoring",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": input_path.name,
        "input_rows": int(len(df)),
        "eligible_rows": int(eligible.sum()),
        "high_score_threshold": float(args.high_score_threshold),
        "min_confidence_for_high_score": float(
            args.min_confidence_for_high_score
        ),
        "high_score_diagnostic_candidate_rows": high_candidate_count,
        "high_score_diagnostic_candidate_share_of_eligible": (
            float(high_candidate_count / max(int(eligible.sum()), 1))
        ),
        "scientific_status": {
            "scores_are_fraud_probabilities": False,
            "scores_are_final_decisions": False,
            "views_are_fused": False,
            "future_data_used_for_row_level_scoring": False,
            "missing_counterparty_treated_as_anomaly": False,
        },
        "gate_status": (
            "READY_FOR_REVIEW — inspect individual view distributions, "
            "high-score rates, top examples, and overlap before any fusion."
        ),
    }

    with open(outdir / "view_scoring_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    with open(outdir / "NEXT_STEP_GATE.txt", "w", encoding="utf-8") as file:
        file.write(
            "Stage 03 completed.\n\n"
            "Mandatory review before Stage 04 fusion:\n"
            "1) view_scoring_summary.json\n"
            "2) view_score_summary.csv\n"
            "3) view_score_coverage_by_type.csv\n"
            "4) high_score_reason_code_summary.csv\n"
            "5) top_scored_examples_by_view.csv\n"
            "6) figures/01_view_score_p95.png\n"
            "7) figures/02_high_score_rate_by_view.png\n"
            "8) figures/03_high_score_rate_core_types.png\n"
            "9) figures/04_high_score_view_overlap.png\n\n"
            "Do NOT treat high_score_diagnostic_candidates as fraud alerts.\n"
            "Do NOT build a final fused risk score before qualitative review.\n"
        )

    print("\n" + "=" * 80)
    print("STAGE 03 COMPLETED: EXPLAINABLE PRELIMINARY VIEW SCORING")
    print("=" * 80)
    print(f"Input rows: {len(df)}")
    print(f"Model-eligible rows: {int(eligible.sum())}")
    print(
        "High-score diagnostic candidates: "
        f"{high_candidate_count} "
        f"({high_candidate_count / max(int(eligible.sum()), 1):.4%} of eligible)"
    )
    print(f"Outputs written to: {outdir}")
    print("Gate decision: STOP HERE and review view-level evidence before Stage 04.")


if __name__ == "__main__":
    main()
