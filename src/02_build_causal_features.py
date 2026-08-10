#!/usr/bin/env python3
"""
Stage 02 — Strictly Causal Behavioral Feature Construction
Project:
A Personalized Multi-View Anomaly Scoring Framework for Digital Financial Transactions

This stage:
- builds causal features using only observations that occurred strictly earlier
  than each transaction timestamp;
- treats all transactions with identical timestamps as a simultaneous batch,
  preventing arbitrary within-timestamp leakage;
- preserves transactions with missing counterparties;
- does NOT train an anomaly detector and does NOT assign fraud labels.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CORE_TYPES = {"deposit", "purchase", "transfer"}
SECONDARY_TYPES = {"card_to_card"}
EXCLUDED_FROM_REVIEW_TYPES = {"fee", "gift"}
COUNTERPARTY_EXPECTED_TYPES = {
    "deposit",
    "purchase",
    "transfer",
    "installment",
    "bill_payment",
}

EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build strictly causal, personalized behavioral features."
    )
    parser.add_argument(
        "--input",
        default="outputs/01_data_audit/transactions_canonical.csv.gz",
        help="Canonical CSV.GZ produced by Stage 01.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/02_causal_features",
        help="Output directory for causal features and diagnostics.",
    )
    parser.add_argument(
        "--scoring-start",
        default="2026-05-01",
        help=(
            "First timestamp eligible for later anomaly scoring. Earlier rows are "
            "still processed as causal history. Default: 2026-05-01"
        ),
    )
    parser.add_argument(
        "--history-lookback-days",
        type=int,
        default=45,
        help="Rolling behavioral reference window in days. Default: 45",
    )
    parser.add_argument(
        "--user-warmup-transactions",
        type=int,
        default=30,
        help="Minimum prior transactions in the rolling history for model eligibility.",
    )
    parser.add_argument(
        "--min-user-type-history",
        type=int,
        default=10,
        help="Minimum prior user+type observations for a type-specific amount reference.",
    )
    parser.add_argument(
        "--min-user-group-history",
        type=int,
        default=15,
        help=(
            "Minimum prior user+transaction-group observations for a "
            "group-level amount reference. Default: 15"
        ),
    )
    parser.add_argument(
        "--min-global-type-history",
        type=int,
        default=50,
        help="Minimum prior global type observations for a cohort amount reference.",
    )
    return parser.parse_args()


def ensure_columns(df: pd.DataFrame) -> None:
    required = {
        "record_id",
        "source_row_id",
        "user_token",
        "transaction_token",
        "event_time",
        "amount",
        "abs_amount",
        "direction",
        "type_code",
        "type_label",
        "transaction_group",
        "counterparty_token",
        "counterparty_available",
        "transaction_id_available",
        "duplicate_transaction_id_flag",
        "user_sequence_index",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "Input is not a Stage 01 canonical file. Missing columns: "
            f"{missing}"
        )


def quantile_sorted(values: List[float], q: float) -> float:
    """Linear-interpolated quantile on an already sorted list."""
    if not values:
        return math.nan
    if len(values) == 1:
        return float(values[0])

    position = (len(values) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(values[lower])

    weight = position - lower
    return float(values[lower] * (1.0 - weight) + values[upper] * weight)


@dataclass
class RollingNumericHistory:
    """Rolling, timestamp-aware sorted numeric history."""

    events: Deque[Tuple[pd.Timestamp, float]] = field(
        default_factory=deque
    )
    sorted_values: List[float] = field(default_factory=list)

    def purge(self, cutoff: pd.Timestamp) -> None:
        while self.events and self.events[0][0] < cutoff:
            _, old_value = self.events.popleft()
            idx = bisect.bisect_left(self.sorted_values, old_value)
            if idx >= len(self.sorted_values):
                raise RuntimeError(
                    "Rolling numeric state corruption: value not found."
                )
            self.sorted_values.pop(idx)

    def add(self, timestamp: pd.Timestamp, value: float) -> None:
        self.events.append((timestamp, float(value)))
        bisect.insort(self.sorted_values, float(value))

    @property
    def count(self) -> int:
        return len(self.sorted_values)


@dataclass
class UserState:
    """All mutable state is updated only AFTER each timestamp batch."""

    total_prior_count: int = 0

    # Rolling 45-day behavioral state
    behavioral_events: Deque[
        Tuple[pd.Timestamp, str, int, int, Optional[str]]
    ] = field(default_factory=deque)
    type_counts: Counter = field(default_factory=Counter)
    hour_counts: Counter = field(default_factory=Counter)
    dow_counts: Counter = field(default_factory=Counter)
    counterparty_counts: Counter = field(default_factory=Counter)

    user_type_amount_history: Dict[str, RollingNumericHistory] = field(
        default_factory=lambda: defaultdict(RollingNumericHistory)
    )
    user_group_amount_history: Dict[str, RollingNumericHistory] = field(
        default_factory=lambda: defaultdict(RollingNumericHistory)
    )

    # 24-hour velocity / flow state
    velocity_events: Deque[
        Tuple[pd.Timestamp, str, float]
    ] = field(default_factory=deque)

    # Causal event references
    last_event_time: Optional[pd.Timestamp] = None
    last_type_time: Dict[str, pd.Timestamp] = field(default_factory=dict)
    last_counterparty_time: Dict[str, pd.Timestamp] = field(
        default_factory=dict
    )
    last_inflow_time: Optional[pd.Timestamp] = None

    # Type-transition state. It is deliberately disabled after ambiguous
    # multiple-type simultaneous batches.
    last_unambiguous_type: Optional[str] = None
    transition_events: Deque[
        Tuple[pd.Timestamp, str, str]
    ] = field(default_factory=deque)
    transition_counts: Counter = field(default_factory=Counter)
    transition_out_counts: Counter = field(default_factory=Counter)

    def purge(
        self,
        current_time: pd.Timestamp,
        behavioral_cutoff: pd.Timestamp,
        velocity_cutoff: pd.Timestamp,
    ) -> None:
        """Remove only information older than the configured windows."""
        while (
            self.behavioral_events
            and self.behavioral_events[0][0] < behavioral_cutoff
        ):
            _, type_label, hour, dow, counterparty = (
                self.behavioral_events.popleft()
            )

            self.type_counts[type_label] -= 1
            if self.type_counts[type_label] <= 0:
                del self.type_counts[type_label]

            self.hour_counts[hour] -= 1
            if self.hour_counts[hour] <= 0:
                del self.hour_counts[hour]

            self.dow_counts[dow] -= 1
            if self.dow_counts[dow] <= 0:
                del self.dow_counts[dow]

            if counterparty is not None:
                self.counterparty_counts[counterparty] -= 1
                if self.counterparty_counts[counterparty] <= 0:
                    del self.counterparty_counts[counterparty]

        for history in self.user_type_amount_history.values():
            history.purge(behavioral_cutoff)
        for history in self.user_group_amount_history.values():
            history.purge(behavioral_cutoff)

        while (
            self.velocity_events
            and self.velocity_events[0][0] < velocity_cutoff
        ):
            self.velocity_events.popleft()

        while (
            self.transition_events
            and self.transition_events[0][0] < behavioral_cutoff
        ):
            _, previous_type, current_type = self.transition_events.popleft()
            key = (previous_type, current_type)

            self.transition_counts[key] -= 1
            if self.transition_counts[key] <= 0:
                del self.transition_counts[key]

            self.transition_out_counts[previous_type] -= 1
            if self.transition_out_counts[previous_type] <= 0:
                del self.transition_out_counts[previous_type]

    def add_event(
        self,
        timestamp: pd.Timestamp,
        type_label: str,
        transaction_group: str,
        hour: int,
        dow: int,
        counterparty: Optional[str],
        direction: str,
        abs_amount: float,
        log_abs_amount: float,
    ) -> None:
        """Update non-transition state after all same-timestamp features exist."""
        self.total_prior_count += 1

        self.behavioral_events.append(
            (timestamp, type_label, hour, dow, counterparty)
        )
        self.type_counts[type_label] += 1
        self.hour_counts[hour] += 1
        self.dow_counts[dow] += 1

        if counterparty is not None:
            self.counterparty_counts[counterparty] += 1
            self.last_counterparty_time[counterparty] = timestamp

        self.user_type_amount_history[type_label].add(
            timestamp,
            log_abs_amount,
        )
        self.user_group_amount_history[transaction_group].add(
            timestamp,
            log_abs_amount,
        )

        self.velocity_events.append((timestamp, direction, abs_amount))

        self.last_event_time = timestamp
        self.last_type_time[type_label] = timestamp

        if direction == "inflow":
            self.last_inflow_time = timestamp

    def update_transition_after_batch(
        self,
        timestamp: pd.Timestamp,
        unique_types_in_batch: List[str],
    ) -> None:
        """
        Update transition history only when the transaction type at this timestamp
        is unambiguous for this user. This prevents fabricated ordering among
        simultaneous event types.
        """
        if len(unique_types_in_batch) != 1:
            self.last_unambiguous_type = None
            return

        current_type = unique_types_in_batch[0]
        previous_type = self.last_unambiguous_type

        if previous_type is not None:
            self.transition_events.append(
                (timestamp, previous_type, current_type)
            )
            self.transition_counts[(previous_type, current_type)] += 1
            self.transition_out_counts[previous_type] += 1

        self.last_unambiguous_type = current_type


def amount_reference(
    current_log_amount: float,
    user_type_history: RollingNumericHistory,
    user_group_history: RollingNumericHistory,
    global_type_history: RollingNumericHistory,
    min_user_type_history: int,
    min_user_group_history: int,
    min_global_type_history: int,
) -> Dict[str, object]:
    """
    Select a causal and type-aware amount reference hierarchy:
    user+type -> global type -> user+transaction-group -> unavailable.

    We intentionally do not normalize a purchase using a user's deposits or
    other unrelated transaction types.
    """
    candidates = [
        (
            "user_type",
            user_type_history.sorted_values,
            min_user_type_history,
        ),
        (
            "global_type",
            global_type_history.sorted_values,
            min_global_type_history,
        ),
        (
            "user_group",
            user_group_history.sorted_values,
            min_user_group_history,
        ),
    ]

    selected_level = "unavailable"
    selected_values: List[float] = []

    for level, values, minimum_count in candidates:
        if len(values) >= minimum_count:
            selected_level = level
            selected_values = values
            break

    result: Dict[str, object] = {
        "amount_baseline_level": selected_level,
        "amount_baseline_count": len(selected_values),
        "amount_baseline_q1_log": math.nan,
        "amount_baseline_median_log": math.nan,
        "amount_baseline_q3_log": math.nan,
        "amount_baseline_iqr_log": math.nan,
        "amount_log_delta_to_median": math.nan,
        "amount_robust_z": math.nan,
        "amount_abs_robust_z": math.nan,
        "amount_prior_percentile": math.nan,
    }

    if not selected_values:
        return result

    q1 = quantile_sorted(selected_values, 0.25)
    median = quantile_sorted(selected_values, 0.50)
    q3 = quantile_sorted(selected_values, 0.75)
    iqr = q3 - q1

    rank_right = bisect.bisect_right(selected_values, current_log_amount)
    percentile = (rank_right - 0.5) / len(selected_values)
    percentile = float(min(1.0, max(0.0, percentile)))

    result.update(
        {
            "amount_baseline_q1_log": q1,
            "amount_baseline_median_log": median,
            "amount_baseline_q3_log": q3,
            "amount_baseline_iqr_log": iqr,
            "amount_log_delta_to_median": current_log_amount - median,
            "amount_prior_percentile": percentile,
        }
    )

    # IQR / 1.349 approximates standard deviation under a Gaussian reference,
    # while being much more resistant to heavy-tailed transaction amounts.
    robust_scale = iqr / 1.349
    if robust_scale > EPS:
        robust_z = (current_log_amount - median) / robust_scale
        result["amount_robust_z"] = float(robust_z)
        result["amount_abs_robust_z"] = float(abs(robust_z))

    return result


def velocity_and_flow_features(
    events: Deque[Tuple[pd.Timestamp, str, float]],
    current_time: pd.Timestamp,
) -> Dict[str, object]:
    """
    Compute 15m / 1h / 6h / 24h statistics from strictly prior events.
    The caller must already have removed events older than 24h.
    """
    windows = {
        "15m": timedelta(minutes=15),
        "1h": timedelta(hours=1),
        "6h": timedelta(hours=6),
        "24h": timedelta(hours=24),
    }

    stats = {
        window: {
            "tx_count": 0,
            "inflow_count": 0,
            "outflow_count": 0,
            "inflow_amount": 0.0,
            "outflow_amount_abs": 0.0,
        }
        for window in windows
    }

    # Events are chronologically ordered. Reverse iteration allows early stop
    # once an event is older than the largest active window.
    for timestamp, direction, abs_amount in reversed(events):
        age = current_time - timestamp
        if age > windows["24h"]:
            break

        for window_name, duration in windows.items():
            if age <= duration:
                stats[window_name]["tx_count"] += 1
                if direction == "inflow":
                    stats[window_name]["inflow_count"] += 1
                    stats[window_name]["inflow_amount"] += abs_amount
                elif direction == "outflow":
                    stats[window_name]["outflow_count"] += 1
                    stats[window_name]["outflow_amount_abs"] += abs_amount

    out: Dict[str, object] = {}
    for window_name, values in stats.items():
        out[f"prior_user_tx_count_{window_name}"] = (
            values["tx_count"]
        )
        out[f"prior_inflow_count_{window_name}"] = (
            values["inflow_count"]
        )
        out[f"prior_outflow_count_{window_name}"] = (
            values["outflow_count"]
        )
        out[f"prior_inflow_amount_{window_name}"] = (
            values["inflow_amount"]
        )
        out[f"prior_outflow_amount_{window_name}"] = (
            values["outflow_amount_abs"]
        )

    out["prior_net_flow_24h"] = (
        stats["24h"]["inflow_amount"]
        - stats["24h"]["outflow_amount_abs"]
    )

    return out


def hours_between(
    current_time: pd.Timestamp,
    previous_time: Optional[pd.Timestamp],
) -> float:
    if previous_time is None:
        return math.nan

    return float(
        (current_time - previous_time).total_seconds() / 3600.0
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()

    input_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    figures_dir = outdir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")

    if args.history_lookback_days < 1:
        raise ValueError("--history-lookback-days must be >= 1")

    if args.user_warmup_transactions < 1:
        raise ValueError("--user-warmup-transactions must be >= 1")

    scoring_start = pd.Timestamp(args.scoring_start)
    behavioral_window = timedelta(days=args.history_lookback_days)
    velocity_window = timedelta(hours=24)

    df = pd.read_csv(
        input_path,
        compression="infer",
        parse_dates=["event_time"],
        low_memory=False,
    )

    ensure_columns(df)

    if df["event_time"].isna().any():
        raise ValueError("Canonical input contains invalid event_time values.")

    # Global chronological ordering is essential because global type fallback
    # references must not use future transactions from other users.
    df = (
        df.sort_values(
            ["event_time", "source_row_id", "record_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
        .copy()
    )

    df["log_abs_amount"] = np.log1p(
        pd.to_numeric(df["abs_amount"], errors="raise").astype(float)
    )

    df["counterparty_token"] = df["counterparty_token"].where(
        df["counterparty_available"].astype(bool),
        pd.NA,
    )

    # Features tied directly to current transaction values.
    df["scoring_window_flag"] = df["event_time"] >= scoring_start
    df["core_transaction_flag"] = df["type_label"].isin(CORE_TYPES)
    df["secondary_transaction_flag"] = df["type_label"].isin(
        SECONDARY_TYPES
    )
    df["review_excluded_type_flag"] = df["type_label"].isin(
        EXCLUDED_FROM_REVIEW_TYPES
    )
    df["counterparty_missing_unexpected_flag"] = (
        (~df["counterparty_available"].astype(bool))
        & df["type_label"].isin(COUNTERPARTY_EXPECTED_TYPES)
    )

    n_rows = len(df)
    feature_records: List[Dict[str, object]] = [
        {} for _ in range(n_rows)
    ]

    user_states: Dict[str, UserState] = defaultdict(UserState)
    global_type_amount_history: Dict[str, RollingNumericHistory] = (
        defaultdict(RollingNumericHistory)
    )

    timestamps = df["event_time"].to_numpy(dtype="datetime64[ns]")
    if n_rows == 0:
        raise RuntimeError("Input dataset has no rows.")

    batch_end_indices = np.r_[
        np.flatnonzero(timestamps[1:] != timestamps[:-1]) + 1,
        n_rows,
    ]

    batch_start = 0
    same_timestamp_batches = 0
    rows_in_same_timestamp_batches = 0
    same_timestamp_user_rows = 0

    for batch_end in batch_end_indices:
        batch = df.iloc[batch_start:batch_end]
        current_time = pd.Timestamp(batch["event_time"].iloc[0])

        if len(batch) > 1:
            same_timestamp_batches += 1
            rows_in_same_timestamp_batches += len(batch)

        behavioral_cutoff = current_time - behavioral_window
        velocity_cutoff = current_time - velocity_window

        # Purge all states that occur in this timestamp batch before deriving
        # features. Every row in the batch will see exactly the same strict
        # history cutoff for its user.
        users_in_batch = batch["user_token"].unique().tolist()
        for user_token in users_in_batch:
            user_states[user_token].purge(
                current_time,
                behavioral_cutoff,
                velocity_cutoff,
            )

        for type_label in batch["type_label"].unique().tolist():
            global_type_amount_history[type_label].purge(
                behavioral_cutoff
            )

        # Size of same-time transaction group per user. It is a data-quality
        # / ordering diagnostic; same-time records do not influence each other.
        user_batch_sizes = batch["user_token"].value_counts()

        # -------- Feature extraction: no current batch state is updated yet.
        for row in batch.itertuples(index=True):
            index = row.Index
            user_token = row.user_token
            type_label = row.type_label
            counterparty = (
                None
                if pd.isna(row.counterparty_token)
                else str(row.counterparty_token)
            )
            state = user_states[user_token]

            prior_user_count_45d = len(state.behavioral_events)
            prior_type_count_45d = int(state.type_counts.get(type_label, 0))
            prior_distinct_types_45d = len(state.type_counts)

            prior_counterparty_count_45d = (
                int(state.counterparty_counts.get(counterparty, 0))
                if counterparty is not None
                else math.nan
            )

            current_hour = int(current_time.hour)
            current_dow = int(current_time.dayofweek)

            prior_hour_count_45d = int(
                state.hour_counts.get(current_hour, 0)
            )
            prior_dow_count_45d = int(
                state.dow_counts.get(current_dow, 0)
            )

            if prior_user_count_45d > 0:
                hour_frequency_smoothed = (
                    prior_hour_count_45d + 1.0
                ) / (prior_user_count_45d + 24.0)
                dow_frequency_smoothed = (
                    prior_dow_count_45d + 1.0
                ) / (prior_user_count_45d + 7.0)
            else:
                hour_frequency_smoothed = math.nan
                dow_frequency_smoothed = math.nan

            amount_features = amount_reference(
                current_log_amount=float(row.log_abs_amount),
                user_type_history=state.user_type_amount_history[
                    type_label
                ],
                user_group_history=state.user_group_amount_history[
                    row.transaction_group
                ],
                global_type_history=global_type_amount_history[
                    type_label
                ],
                min_user_type_history=args.min_user_type_history,
                min_user_group_history=args.min_user_group_history,
                min_global_type_history=args.min_global_type_history,
            )

            velocity_features = velocity_and_flow_features(
                state.velocity_events,
                current_time,
            )

            prior_last_type = state.last_unambiguous_type
            if prior_last_type is None:
                prior_transition_count_45d = math.nan
                prior_transition_source_count_45d = math.nan
                transition_probability_smoothed = math.nan
                transition_feature_available = False
            else:
                transition_feature_available = True
                transition_key = (prior_last_type, type_label)
                prior_transition_count_45d = int(
                    state.transition_counts.get(transition_key, 0)
                )
                prior_transition_source_count_45d = int(
                    state.transition_out_counts.get(prior_last_type, 0)
                )
                transition_probability_smoothed = (
                    prior_transition_count_45d + 1.0
                ) / (
                    prior_transition_source_count_45d
                    + max(prior_distinct_types_45d, 1)
                )

            if prior_user_count_45d > 0:
                type_frequency_smoothed = (
                    prior_type_count_45d + 1.0
                ) / (
                    prior_user_count_45d
                    + max(prior_distinct_types_45d, 1)
                )
            else:
                type_frequency_smoothed = math.nan

            current_is_outflow = row.direction == "outflow"
            prior_inflow_1h = velocity_features["prior_inflow_amount_1h"]
            prior_inflow_24h = velocity_features[
                "prior_inflow_amount_24h"
            ]

            if current_is_outflow and prior_inflow_1h > 0:
                outflow_to_prior_inflow_ratio_1h = (
                    float(row.abs_amount) / prior_inflow_1h
                )
            else:
                outflow_to_prior_inflow_ratio_1h = math.nan

            if current_is_outflow and prior_inflow_24h > 0:
                outflow_to_prior_inflow_ratio_24h = (
                    float(row.abs_amount) / prior_inflow_24h
                )
            else:
                outflow_to_prior_inflow_ratio_24h = math.nan

            same_timestamp_user_batch_size = int(
                user_batch_sizes.loc[user_token]
            )
            same_timestamp_user_ambiguous = (
                same_timestamp_user_batch_size > 1
            )
            if same_timestamp_user_ambiguous:
                same_timestamp_user_rows += 1

            model_eligible = (
                bool(row.scoring_window_flag)
                and not bool(row.review_excluded_type_flag)
                and prior_user_count_45d
                >= args.user_warmup_transactions
            )

            if not bool(row.scoring_window_flag):
                eligibility_reason = "before_scoring_window"
            elif bool(row.review_excluded_type_flag):
                eligibility_reason = "excluded_transaction_type"
            elif (
                prior_user_count_45d
                < args.user_warmup_transactions
            ):
                eligibility_reason = "insufficient_recent_user_history"
            else:
                eligibility_reason = "eligible"

            feature_records[index] = {
                # ----- Readiness and causal-history coverage
                "prior_user_tx_count_all": state.total_prior_count,
                "prior_user_tx_count_45d": prior_user_count_45d,
                "prior_user_type_tx_count_45d": prior_type_count_45d,
                "prior_user_distinct_type_count_45d": (
                    prior_distinct_types_45d
                ),
                "user_warmup_ready_45d": (
                    prior_user_count_45d
                    >= args.user_warmup_transactions
                ),
                "model_eligible_flag": model_eligible,
                "model_eligibility_reason": eligibility_reason,
                # ----- Amount view
                **amount_features,
                # ----- Time / velocity view
                "hours_since_prior_user_tx": hours_between(
                    current_time,
                    state.last_event_time,
                ),
                "hours_since_prior_same_type_tx": hours_between(
                    current_time,
                    state.last_type_time.get(type_label),
                ),
                "prior_same_hour_count_45d": prior_hour_count_45d,
                "prior_same_dow_count_45d": prior_dow_count_45d,
                "hour_frequency_smoothed_45d": (
                    hour_frequency_smoothed
                ),
                "dow_frequency_smoothed_45d": (
                    dow_frequency_smoothed
                ),
                **velocity_features,
                # ----- Type view
                "type_frequency_smoothed_45d": (
                    type_frequency_smoothed
                ),
                "prior_last_unambiguous_type": prior_last_type,
                "transition_feature_available": (
                    transition_feature_available
                ),
                "prior_transition_count_45d": (
                    prior_transition_count_45d
                ),
                "prior_transition_source_count_45d": (
                    prior_transition_source_count_45d
                ),
                "transition_probability_smoothed_45d": (
                    transition_probability_smoothed
                ),
                # ----- Counterparty view: intentionally NaN when unavailable
                "prior_user_counterparty_count_45d": (
                    prior_counterparty_count_45d
                ),
                "is_new_counterparty_45d": (
                    (
                        prior_counterparty_count_45d == 0
                        if counterparty is not None
                        else math.nan
                    )
                ),
                "prior_user_distinct_counterparty_count_45d": (
                    len(state.counterparty_counts)
                ),
                "hours_since_prior_same_counterparty": (
                    hours_between(
                        current_time,
                        state.last_counterparty_time.get(counterparty),
                    )
                    if counterparty is not None
                    else math.nan
                ),
                # ----- Flow view
                "hours_since_prior_inflow": hours_between(
                    current_time,
                    state.last_inflow_time,
                ),
                "current_outflow_after_prior_inflow_1h_flag": (
                    bool(current_is_outflow and prior_inflow_1h > 0)
                ),
                "current_outflow_after_prior_inflow_24h_flag": (
                    bool(current_is_outflow and prior_inflow_24h > 0)
                ),
                "current_outflow_to_prior_inflow_ratio_1h": (
                    outflow_to_prior_inflow_ratio_1h
                ),
                "current_outflow_to_prior_inflow_ratio_24h": (
                    outflow_to_prior_inflow_ratio_24h
                ),
                # ----- Same-timestamp integrity diagnostics
                "same_timestamp_batch_size_global": int(len(batch)),
                "same_timestamp_batch_size_user": (
                    same_timestamp_user_batch_size
                ),
                "same_timestamp_user_ambiguous_flag": (
                    same_timestamp_user_ambiguous
                ),
            }

        # -------- State update: all rows in current timestamp become history.
        # Group by user only for strict type-transition handling.
        for user_token, user_batch in batch.groupby(
            "user_token",
            sort=False,
        ):
            state = user_states[user_token]

            # Update non-transition state for every transaction in batch.
            for row in user_batch.itertuples(index=False):
                counterparty = (
                    None
                    if pd.isna(row.counterparty_token)
                    else str(row.counterparty_token)
                )

                state.add_event(
                    timestamp=current_time,
                    type_label=row.type_label,
                    transaction_group=row.transaction_group,
                    hour=int(current_time.hour),
                    dow=int(current_time.dayofweek),
                    counterparty=counterparty,
                    direction=row.direction,
                    abs_amount=float(row.abs_amount),
                    log_abs_amount=float(row.log_abs_amount),
                )

                global_type_amount_history[row.type_label].add(
                    current_time,
                    float(row.log_abs_amount),
                )

            # Strict transition handling: only one type at same timestamp allows
            # a valid previous->current transition observation.
            unique_types = sorted(
                user_batch["type_label"].astype(str).unique().tolist()
            )
            state.update_transition_after_batch(
                current_time,
                unique_types,
            )

        batch_start = int(batch_end)

    features = pd.DataFrame(feature_records)

    if len(features) != len(df):
        raise RuntimeError(
            "Feature construction failed: feature row count mismatch."
        )

    output = pd.concat([df, features], axis=1)

    # Final audit assertions: feature rows cannot have negative causal counts.
    count_columns = [
        column
        for column in output.columns
        if column.startswith("prior_") and column.endswith("_count_45d")
    ]
    for column in count_columns:
        numeric = pd.to_numeric(output[column], errors="coerce")
        if (numeric.dropna() < 0).any():
            raise RuntimeError(
                f"Negative causal count detected in column: {column}"
            )

    # -----------------------------------------------------------------
    # Save feature dataset
    # -----------------------------------------------------------------

    output_path = outdir / "transactions_causal_features.csv.gz"
    output.to_csv(
        output_path,
        index=False,
        compression="gzip",
        date_format="%Y-%m-%d %H:%M:%S",
    )

    # -----------------------------------------------------------------
    # Diagnostics and reports
    # -----------------------------------------------------------------

    view_availability = pd.DataFrame(
        {
            "view": [
                "amount_reference_available",
                "temporal_reference_available",
                "type_reference_available",
                "counterparty_reference_available",
                "flow_reference_available",
            ],
            "available_rows": [
                int(
                    output["amount_baseline_level"]
                    .ne("unavailable")
                    .sum()
                ),
                int(output["prior_user_tx_count_45d"].gt(0).sum()),
                int(
                    output["prior_user_type_tx_count_45d"].gt(0).sum()
                ),
                int(
                    output["counterparty_available"].astype(bool).sum()
                ),
                int(
                    output["prior_user_tx_count_24h"].gt(0).sum()
                ),
            ],
            "total_rows": len(output),
        }
    )
    view_availability["availability_share"] = (
        view_availability["available_rows"]
        / view_availability["total_rows"]
    )
    view_availability.to_csv(
        outdir / "view_availability_summary.csv",
        index=False,
    )

    coverage_by_type = (
        output.groupby(
            ["type_label", "transaction_group"],
            observed=True,
        )
        .agg(
            transaction_count=("record_id", "size"),
            scoring_window_count=("scoring_window_flag", "sum"),
            eligible_count=("model_eligible_flag", "sum"),
            warmup_ready_count=("user_warmup_ready_45d", "sum"),
            counterparty_available_count=(
                "counterparty_available",
                "sum",
            ),
            counterparty_unexpected_missing_count=(
                "counterparty_missing_unexpected_flag",
                "sum",
            ),
            amount_reference_available_count=(
                "amount_baseline_level",
                lambda values: int(
                    pd.Series(values).ne("unavailable").sum()
                ),
            ),
            median_prior_user_history_45d=(
                "prior_user_tx_count_45d",
                "median",
            ),
            median_prior_type_history_45d=(
                "prior_user_type_tx_count_45d",
                "median",
            ),
            median_abs_amount=("abs_amount", "median"),
        )
        .reset_index()
        .sort_values("transaction_count", ascending=False)
    )
    coverage_by_type["eligible_share"] = (
        coverage_by_type["eligible_count"]
        / coverage_by_type["transaction_count"]
    )
    coverage_by_type["counterparty_available_share"] = (
        coverage_by_type["counterparty_available_count"]
        / coverage_by_type["transaction_count"]
    )
    coverage_by_type["amount_reference_available_share"] = (
        coverage_by_type["amount_reference_available_count"]
        / coverage_by_type["transaction_count"]
    )
    coverage_by_type.to_csv(
        outdir / "feature_coverage_by_type.csv",
        index=False,
    )

    baseline_summary = (
        output.groupby(
            "amount_baseline_level",
            observed=True,
        )
        .agg(
            row_count=("record_id", "size"),
            scoring_window_count=("scoring_window_flag", "sum"),
            eligible_count=("model_eligible_flag", "sum"),
            median_baseline_count=("amount_baseline_count", "median"),
            median_abs_robust_z=(
                "amount_abs_robust_z",
                "median",
            ),
        )
        .reset_index()
        .sort_values("row_count", ascending=False)
    )
    baseline_summary["share_of_rows"] = (
        baseline_summary["row_count"] / len(output)
    )
    baseline_summary.to_csv(
        outdir / "amount_baseline_summary.csv",
        index=False,
    )

    warmup_summary = (
        output.groupby(
            ["scoring_window_flag", "model_eligibility_reason"],
            observed=True,
        )
        .size()
        .reset_index(name="row_count")
        .sort_values(
            ["scoring_window_flag", "row_count"],
            ascending=[False, False],
        )
    )
    warmup_summary["share_of_all_rows"] = (
        warmup_summary["row_count"] / len(output)
    )
    warmup_summary.to_csv(
        outdir / "warmup_and_eligibility_summary.csv",
        index=False,
    )

    # Feature dictionary — designed to be reusable in the Methodology section.
    feature_dictionary = pd.DataFrame(
        [
            [
                "prior_user_tx_count_45d",
                "Readiness",
                "Number of strictly prior transactions by the same user in the 45-day reference window.",
            ],
            [
                "amount_baseline_level",
                "Amount",
                "Causal hierarchy selected for the amount reference: user_type, global_type, user_group, or unavailable.",
            ],
            [
                "amount_abs_robust_z",
                "Amount",
                "Absolute robust deviation of log amount from its selected causal reference, scaled by IQR/1.349.",
            ],
            [
                "amount_prior_percentile",
                "Amount",
                "Empirical percentile of current log amount within its selected causal reference distribution.",
            ],
            [
                "hours_since_prior_user_tx",
                "Temporal",
                "Elapsed hours since the same user's latest strictly earlier transaction.",
            ],
            [
                "prior_user_tx_count_15m",
                "Temporal",
                "Number of same-user transactions in the preceding 15 minutes.",
            ],
            [
                "prior_user_tx_count_1h",
                "Temporal",
                "Number of same-user transactions in the preceding hour.",
            ],
            [
                "prior_user_tx_count_24h",
                "Temporal",
                "Number of same-user transactions in the preceding 24 hours.",
            ],
            [
                "type_frequency_smoothed_45d",
                "Type",
                "Smoothed historical frequency of the current transaction type for this user within 45 days.",
            ],
            [
                "transition_probability_smoothed_45d",
                "Type",
                "Smoothed probability of current type after the user's latest unambiguous prior type; unavailable if same-time ordering is ambiguous.",
            ],
            [
                "is_new_counterparty_45d",
                "Counterparty",
                "Whether the available counterparty has not appeared for the same user in the preceding 45 days.",
            ],
            [
                "prior_user_counterparty_count_45d",
                "Counterparty",
                "Number of prior interactions between the same user and available counterparty in 45 days.",
            ],
            [
                "current_outflow_to_prior_inflow_ratio_1h",
                "Flow",
                "For outgoing transactions, ratio of current amount to strictly prior inflow in the preceding hour.",
            ],
            [
                "current_outflow_to_prior_inflow_ratio_24h",
                "Flow",
                "For outgoing transactions, ratio of current amount to strictly prior inflow in the preceding 24 hours.",
            ],
            [
                "same_timestamp_user_ambiguous_flag",
                "Integrity",
                "True if the user has multiple transactions at the same timestamp; these rows do not influence one another's features.",
            ],
        ],
        columns=["feature", "view", "description"],
    )
    feature_dictionary.to_csv(
        outdir / "feature_dictionary.csv",
        index=False,
    )

    # Small diagnostic sample, deliberately limited to anonymized tokens.
    diagnostic_columns = [
        "record_id",
        "user_token",
        "event_time",
        "type_label",
        "direction",
        "amount",
        "counterparty_available",
        "scoring_window_flag",
        "model_eligible_flag",
        "model_eligibility_reason",
        "prior_user_tx_count_45d",
        "prior_user_type_tx_count_45d",
        "amount_baseline_level",
        "amount_abs_robust_z",
        "amount_prior_percentile",
        "hours_since_prior_user_tx",
        "prior_user_tx_count_1h",
        "prior_user_tx_count_24h",
        "is_new_counterparty_45d",
        "current_outflow_to_prior_inflow_ratio_1h",
        "current_outflow_to_prior_inflow_ratio_24h",
    ]
    diagnostic_sample = output.loc[
        output["model_eligible_flag"],
        diagnostic_columns,
    ].head(50)
    diagnostic_sample.to_csv(
        outdir / "eligible_feature_sample.csv",
        index=False,
        date_format="%Y-%m-%d %H:%M:%S",
    )

    # -----------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_baseline = baseline_summary.sort_values(
        "row_count",
        ascending=False,
    )
    ax.bar(
        plot_baseline["amount_baseline_level"],
        plot_baseline["row_count"],
    )
    ax.set_title("Causal Amount Reference Coverage")
    ax.set_xlabel("Reference Level")
    ax.set_ylabel("Transaction Count")
    ax.grid(axis="y", alpha=0.3)
    save_figure(
        fig,
        figures_dir / "01_amount_reference_coverage.png",
    )

    fig, ax = plt.subplots(figsize=(10, 4.8))
    plot_coverage = coverage_by_type.sort_values(
        "transaction_count",
        ascending=False,
    )
    ax.bar(
        plot_coverage["type_label"],
        plot_coverage["eligible_share"],
    )
    ax.set_title("Model Eligibility Share by Transaction Type")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Eligible Share")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.3)
    save_figure(
        fig,
        figures_dir / "02_model_eligibility_by_type.png",
    )

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(
        view_availability["view"],
        view_availability["availability_share"],
    )
    ax.set_title("Feature-View Availability")
    ax.set_xlabel("Behavioral View")
    ax.set_ylabel("Availability Share")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)
    save_figure(
        fig,
        figures_dir / "03_view_availability.png",
    )

    # -----------------------------------------------------------------
    # Strict causal build summary
    # -----------------------------------------------------------------

    summary = {
        "stage": "02_strictly_causal_feature_construction",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": input_path.name,
        "input_rows": int(len(df)),
        "feature_rows": int(len(output)),
        "scoring_start": str(scoring_start),
        "history_lookback_days": int(args.history_lookback_days),
        "user_warmup_transactions": int(
            args.user_warmup_transactions
        ),
        "amount_reference_thresholds": {
            "user_type": int(args.min_user_type_history),
            "global_type": int(args.min_global_type_history),
            "user_group": int(args.min_user_group_history),
        },
        "same_timestamp_batches": int(same_timestamp_batches),
        "rows_in_same_timestamp_batches": int(
            rows_in_same_timestamp_batches
        ),
        "rows_with_same_timestamp_same_user": int(
            same_timestamp_user_rows
        ),
        "scoring_window_rows": int(
            output["scoring_window_flag"].sum()
        ),
        "eligible_rows": int(output["model_eligible_flag"].sum()),
        "eligible_share_of_scoring_window": (
            float(
                output.loc[
                    output["scoring_window_flag"],
                    "model_eligible_flag",
                ].mean()
            )
            if output["scoring_window_flag"].any()
            else 0.0
        ),
        "counterparty_available_share": float(
            output["counterparty_available"].astype(bool).mean()
        ),
        "amount_reference_available_share": float(
            output["amount_baseline_level"]
            .ne("unavailable")
            .mean()
        ),
        "strict_causality_policy": {
            "same_timestamp_policy": (
                "No row at a timestamp uses any other row with the same "
                "timestamp as history."
            ),
            "user_history_policy": (
                "All user-specific features use only preceding events and "
                "a rolling behavioral reference window."
            ),
            "global_fallback_policy": (
                "Global type amount references use only transactions from "
                "strictly earlier timestamps."
            ),
            "future_data_used": False,
        },
        "gate_status": (
            "READY_FOR_REVIEW — inspect coverage and eligibility before "
            "constructing anomaly scores or fitting baseline detectors."
        ),
    }

    with open(
        outdir / "feature_build_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    with open(
        outdir / "NEXT_STEP_GATE.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            "Stage 02 completed: strictly causal behavioral features created.\n\n"
            "Mandatory review before Stage 03:\n"
            "1) feature_build_summary.json\n"
            "2) feature_coverage_by_type.csv\n"
            "3) amount_baseline_summary.csv\n"
            "4) warmup_and_eligibility_summary.csv\n"
            "5) figures/01_amount_reference_coverage.png\n"
            "6) figures/02_model_eligibility_by_type.png\n"
            "7) figures/03_view_availability.png\n\n"
            "Do NOT train Isolation Forest, LOF, ECOD/COPOD, or build a final "
            "anomaly score until the causal feature coverage is reviewed.\n"
        )

    print("\n" + "=" * 80)
    print("STAGE 02 COMPLETED: STRICTLY CAUSAL FEATURE CONSTRUCTION")
    print("=" * 80)
    print(f"Input rows: {len(df)}")
    print(f"Scoring-window rows: {int(output['scoring_window_flag'].sum())}")
    print(f"Model-eligible rows: {int(output['model_eligible_flag'].sum())}")
    print(
        "Eligible share of scoring window: "
        f"{summary['eligible_share_of_scoring_window']:.4f}"
    )
    print(
        "Amount-reference availability: "
        f"{summary['amount_reference_available_share']:.4f}"
    )
    print(
        "Counterparty availability: "
        f"{summary['counterparty_available_share']:.4f}"
    )
    print(f"Outputs written to: {outdir}")
    print("Gate decision: STOP HERE and review outputs before Stage 03.")


if __name__ == "__main__":
    main()
