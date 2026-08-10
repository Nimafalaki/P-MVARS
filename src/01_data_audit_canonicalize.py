#!/usr/bin/env python3
"""
Stage 01 — Data Audit and Canonicalization
Project:
A Personalized Multi-View Anomaly Scoring Framework for Digital Financial Transactions

This script intentionally does NOT train an anomaly detector.

Its purpose:
1. Audit data quality.
2. Remove only exact duplicate records.
3. Preserve repeated transaction IDs as flagged records, not automatically deleted rows.
4. Pseudonymize user, counterparty, and transaction identifiers.
5. Sort each user's transaction history chronologically.
6. Produce the evidence required before behavioral feature engineering.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Required for headless Linux servers.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1) Configuration
# ---------------------------------------------------------------------

REQUIRED_COLUMNS = [
    "user_id",
    "date time",
    "amount",
    "dest uk",
    "type",
    "trx uk",
]

NULL_LIKE = {
    "",
    "nan",
    "none",
    "null",
    "[null]",
    "nat",
    "<na>",
}

# Transaction-type dictionary based on the supplied reference table.
# Unknown codes are preserved rather than removed.
TYPE_META = {
    "1": ("transfer", "outgoing_transfer"),
    "2": ("top_up", "routine_service"),
    "3": ("bill_payment", "routine_service"),
    "4": ("charity", "other"),
    "5": ("installment", "routine_service"),
    "6": ("purchase", "merchant_payment"),
    "7": ("internet_package", "routine_service"),
    "8": ("service_type_8", "routine_service"),
    "9": ("card_to_card", "outgoing_transfer"),
    "10": ("deposit", "incoming_funds"),
    "11": ("identified_transfer", "outgoing_transfer"),
    "12": ("payboom", "routine_service"),
    "13": ("fee", "fee"),
    "14": ("atm_withdrawal", "cash_withdrawal"),
    "15": ("gift", "other"),
    "17": ("gold", "other"),
}


# ---------------------------------------------------------------------
# 2) Utility functions
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit and canonicalize a digital financial transaction XLSX dataset."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input Excel file.",
    )

    parser.add_argument(
        "--outdir",
        default="outputs/01_data_audit",
        help="Directory for outputs. Default: outputs/01_data_audit",
    )

    parser.add_argument(
        "--sheet",
        default=0,
        help="Excel sheet name or zero-based sheet index. Default: 0",
    )

    parser.add_argument(
        "--salt",
        default=None,
        help=(
            "Optional HMAC salt. Prefer TX_ANOMALY_SALT environment variable "
            "instead of placing secrets directly in the command history."
        ),
    )

    return parser.parse_args()


def clean_text(value: object) -> object:
    """
    Normalize strings while avoiding accidental values such as 'nan' or '[NULL]'.
    """
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()

    if text.lower() in NULL_LIKE:
        return pd.NA

    return text


def normalize_type_code(value: object) -> object:
    """
    Normalize Excel values such as 6.0 into type code '6'.
    """
    value = clean_text(value)

    if pd.isna(value):
        return pd.NA

    if re.fullmatch(r"[-+]?\d+(?:\.0+)?", value):
        return str(int(float(value)))

    return value


def make_token(value: object, salt: str, prefix: str) -> object:
    """
    Produce deterministic HMAC tokens.

    Equal raw identifiers get equal tokens across reruns, provided that the same
    private salt is used. Raw IDs are never written to output files.
    """
    if pd.isna(value):
        return pd.NA

    message = str(value).encode("utf-8")

    digest = hmac.new(
        salt.encode("utf-8"),
        message,
        hashlib.sha256,
    ).hexdigest()[:24]

    return f"{prefix}_{digest}"


def safe_iso(value: object) -> str | None:
    if pd.isna(value):
        return None

    return pd.Timestamp(value).isoformat()


def percentage(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0

    return float(numerator) / float(denominator)


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# 3) Main pipeline
# ---------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    input_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    salt = args.salt or os.getenv("TX_ANOMALY_SALT")

    if not salt:
        raise SystemExit(
            "ERROR: No privacy salt found.\n"
            "Set TX_ANOMALY_SALT or pass --salt.\n"
            "Do not include the salt in the paper, repository, or shared outputs."
        )

    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    try:
        sheet_arg: object = int(args.sheet)
    except ValueError:
        sheet_arg = args.sheet

    # -----------------------------------------------------------------
    # Step A — Read source file
    # -----------------------------------------------------------------

    try:
        raw = pd.read_excel(
            input_path,
            sheet_name=sheet_arg,
            dtype=object,
            engine="openpyxl",
        )
    except ImportError as exc:
        raise SystemExit(
            "ERROR: openpyxl is required for reading XLSX files.\n"
            "Install dependencies using:\n"
            "python -m pip install pandas numpy matplotlib openpyxl"
        ) from exc

    raw.columns = [str(column).strip() for column in raw.columns]

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in raw.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}\n"
            f"Columns found in file: {list(raw.columns)}"
        )

    # Keep only documented variables.
    # Extra source columns should not enter the model until their semantic and
    # privacy status are reviewed.
    df = raw[REQUIRED_COLUMNS].copy()

    # Excel row number for traceability.
    df.insert(
        0,
        "source_row_id",
        np.arange(2, len(df) + 2, dtype=np.int64),
    )

    df = df.rename(
        columns={
            "user_id": "user_id_raw",
            "date time": "event_time_raw",
            "amount": "amount_raw",
            "dest uk": "counterparty_raw",
            "type": "type_raw",
            "trx uk": "transaction_id_raw",
        }
    )

    # -----------------------------------------------------------------
    # Step B — Normalize fields
    # -----------------------------------------------------------------

    for column in [
        "user_id_raw",
        "event_time_raw",
        "counterparty_raw",
        "type_raw",
        "transaction_id_raw",
    ]:
        df[column] = df[column].map(clean_text)

    df["event_time"] = pd.to_datetime(
        df["event_time_raw"],
        errors="coerce",
    )

    df["amount"] = pd.to_numeric(
        df["amount_raw"],
        errors="coerce",
    )

    df["type_code"] = df["type_raw"].map(normalize_type_code)

    # -----------------------------------------------------------------
    # Step C — Core quality checks
    # -----------------------------------------------------------------

    df["invalid_user_id"] = df["user_id_raw"].isna()
    df["invalid_event_time"] = df["event_time"].isna()
    df["invalid_amount"] = df["amount"].isna()
    df["invalid_type"] = df["type_code"].isna()

    df["invalid_core_record"] = (
        df[
            [
                "invalid_user_id",
                "invalid_event_time",
                "invalid_amount",
                "invalid_type",
            ]
        ].any(axis=1)
    )

    valid = df.loc[
        ~df["invalid_core_record"]
    ].copy()

    if valid.empty:
        raise RuntimeError(
            "No valid transactions remain after core-field validation."
        )

    # -----------------------------------------------------------------
    # Step D — Audit chronological disorder in source order
    # -----------------------------------------------------------------

    valid["source_order_time_reversal"] = (
        valid["event_time"]
        < valid.groupby(
            "user_id_raw",
            sort=False,
        )["event_time"].shift(1)
    ).fillna(False)

    # -----------------------------------------------------------------
    # Step E — Exact duplicate policy
    # -----------------------------------------------------------------
    #
    # Important:
    # - Exact duplicate records are removed.
    # - Repeated transaction IDs are NOT automatically removed.
    #   They are only flagged and investigated later.
    # -----------------------------------------------------------------

    dedup_columns = [
        "user_id_raw",
        "event_time_raw",
        "amount_raw",
        "counterparty_raw",
        "type_code",
        "transaction_id_raw",
    ]

    valid["exact_duplicate_group_flag"] = valid.duplicated(
        subset=dedup_columns,
        keep=False,
    )

    valid["exact_duplicate_removed_flag"] = valid.duplicated(
        subset=dedup_columns,
        keep="first",
    )

    canonical = valid.loc[
        ~valid["exact_duplicate_removed_flag"]
    ].copy()

    # -----------------------------------------------------------------
    # Step F — Privacy-preserving tokens
    # -----------------------------------------------------------------

    canonical["user_token"] = canonical["user_id_raw"].map(
        lambda x: make_token(x, salt, "usr")
    )

    canonical["counterparty_token"] = canonical["counterparty_raw"].map(
        lambda x: make_token(x, salt, "cp")
    )

    canonical["transaction_token"] = canonical["transaction_id_raw"].map(
        lambda x: make_token(x, salt, "trx")
    )

    canonical["counterparty_available"] = (
        canonical["counterparty_token"].notna()
    )

    canonical["transaction_id_available"] = (
        canonical["transaction_token"].notna()
    )

    canonical["duplicate_transaction_id_flag"] = (
        canonical["transaction_token"].notna()
        & canonical["transaction_token"].duplicated(keep=False)
    )

    # -----------------------------------------------------------------
    # Step G — Core canonical fields
    # -----------------------------------------------------------------

    canonical["type_label"] = canonical["type_code"].map(
        lambda x: TYPE_META.get(
            x,
            (f"unknown_type_{x}", "other"),
        )[0]
    )

    canonical["transaction_group"] = canonical["type_code"].map(
        lambda x: TYPE_META.get(
            x,
            (f"unknown_type_{x}", "other"),
        )[1]
    )

    canonical["direction"] = np.select(
        [
            canonical["amount"] > 0,
            canonical["amount"] < 0,
        ],
        [
            "inflow",
            "outflow",
        ],
        default="zero",
    )

    canonical["abs_amount"] = canonical["amount"].abs()

    canonical["inflow_amount"] = canonical["amount"].clip(
        lower=0,
    )

    canonical["outflow_amount_abs"] = (
        -canonical["amount"].clip(upper=0)
    )

    canonical["event_day"] = (
        canonical["event_time"]
        .dt.date
        .astype(str)
    )

    canonical["event_month"] = canonical["event_time"].dt.strftime(
        "%Y-%m"
    )

    canonical["event_hour"] = canonical["event_time"].dt.hour.astype(
        int
    )

    canonical["event_day_of_week"] = (
        canonical["event_time"]
        .dt.dayofweek
        .astype(int)
    )

    # Mandatory causal ordering for every later behavioral feature.
    canonical = canonical.sort_values(
        [
            "user_token",
            "event_time",
            "source_row_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    canonical.insert(
        0,
        "record_id",
        np.arange(
            1,
            len(canonical) + 1,
            dtype=np.int64,
        ),
    )

    canonical["user_sequence_index"] = (
        canonical.groupby(
            "user_token",
            sort=False,
        ).cumcount()
        + 1
    )

    # -----------------------------------------------------------------
    # Step H — Audit outputs
    # -----------------------------------------------------------------

    invalid_summary = pd.DataFrame(
        {
            "quality_flag": [
                "invalid_user_id",
                "invalid_event_time",
                "invalid_amount",
                "invalid_type",
                "invalid_core_record",
            ],
            "count": [
                int(df["invalid_user_id"].sum()),
                int(df["invalid_event_time"].sum()),
                int(df["invalid_amount"].sum()),
                int(df["invalid_type"].sum()),
                int(df["invalid_core_record"].sum()),
            ],
        }
    )

    invalid_summary["share_of_raw_rows"] = (
        invalid_summary["count"] / len(df)
    )

    type_summary = (
        canonical.groupby(
            [
                "type_code",
                "type_label",
                "transaction_group",
            ],
            dropna=False,
            observed=True,
        )
        .agg(
            transaction_count=("record_id", "size"),
            unique_users=("user_token", "nunique"),
            counterparty_missing_count=(
                "counterparty_available",
                lambda values: int((~values).sum()),
            ),
            transaction_id_missing_count=(
                "transaction_id_available",
                lambda values: int((~values).sum()),
            ),
            inflow_count=(
                "direction",
                lambda values: int((values == "inflow").sum()),
            ),
            outflow_count=(
                "direction",
                lambda values: int((values == "outflow").sum()),
            ),
            zero_amount_count=(
                "direction",
                lambda values: int((values == "zero").sum()),
            ),
            median_abs_amount=("abs_amount", "median"),
            mean_abs_amount=("abs_amount", "mean"),
            p95_abs_amount=(
                "abs_amount",
                lambda values: float(values.quantile(0.95)),
            ),
            max_abs_amount=("abs_amount", "max"),
        )
        .reset_index()
        .sort_values(
            "transaction_count",
            ascending=False,
        )
    )

    type_summary["share_of_canonical_rows"] = (
        type_summary["transaction_count"] / len(canonical)
    )

    type_summary["counterparty_missing_share"] = (
        type_summary["counterparty_missing_count"]
        / type_summary["transaction_count"]
    )

    user_activity = (
        canonical.groupby(
            "user_token",
            observed=True,
        )
        .agg(
            transaction_count=("record_id", "size"),
            active_days=("event_day", "nunique"),
            first_transaction_time=("event_time", "min"),
            last_transaction_time=("event_time", "max"),
            unique_counterparties=(
                "counterparty_token",
                "nunique",
            ),
            transfer_count=(
                "transaction_group",
                lambda values: int(
                    (values == "outgoing_transfer").sum()
                ),
            ),
            purchase_count=(
                "transaction_group",
                lambda values: int(
                    (values == "merchant_payment").sum()
                ),
            ),
            deposit_count=(
                "transaction_group",
                lambda values: int(
                    (values == "incoming_funds").sum()
                ),
            ),
        )
        .reset_index()
    )

    user_activity["span_days"] = (
        (
            user_activity["last_transaction_time"]
            - user_activity["first_transaction_time"]
        )
        .dt.total_seconds()
        .div(86400)
    )

    for warmup in [20, 30, 50]:
        user_activity[
            f"eligible_for_{warmup}_transaction_warmup"
        ] = user_activity["transaction_count"] > warmup

    daily_volume = (
        canonical.groupby(
            "event_day",
            observed=True,
        )
        .agg(
            transaction_count=("record_id", "size"),
            unique_users=("user_token", "nunique"),
            inflow_amount=("inflow_amount", "sum"),
            outflow_amount_abs=("outflow_amount_abs", "sum"),
            total_abs_amount=("abs_amount", "sum"),
        )
        .reset_index()
    )

    monthly_volume = (
        canonical.groupby(
            "event_month",
            observed=True,
        )
        .agg(
            transaction_count=("record_id", "size"),
            unique_users=("user_token", "nunique"),
            total_abs_amount=("abs_amount", "sum"),
        )
        .reset_index()
        .sort_values("event_month")
    )

    type_direction_crosstab = pd.crosstab(
        canonical["type_label"],
        canonical["direction"],
        margins=True,
    ).reset_index()

    duplicate_transaction_id_summary = (
        canonical.loc[
            canonical["duplicate_transaction_id_flag"]
        ]
        .groupby(
            "transaction_token",
            observed=True,
        )
        .agg(
            repeated_row_count=("record_id", "size"),
            unique_users=("user_token", "nunique"),
            first_time=("event_time", "min"),
            last_time=("event_time", "max"),
            unique_amounts=("amount", "nunique"),
            unique_type_codes=("type_code", "nunique"),
        )
        .reset_index()
        .sort_values(
            [
                "repeated_row_count",
                "first_time",
            ],
            ascending=[
                False,
                True,
            ],
        )
    )

    # -----------------------------------------------------------------
    # Step I — Save privacy-preserving canonical dataset
    # -----------------------------------------------------------------

    canonical_columns = [
        "record_id",
        "source_row_id",
        "user_token",
        "transaction_token",
        "event_time",
        "event_day",
        "event_month",
        "event_hour",
        "event_day_of_week",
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
        "source_order_time_reversal",
        "user_sequence_index",
    ]

    canonical[canonical_columns].to_csv(
        outdir / "transactions_canonical.csv.gz",
        index=False,
        compression="gzip",
        date_format="%Y-%m-%d %H:%M:%S",
    )

    invalid_summary.to_csv(
        outdir / "invalid_core_records_summary.csv",
        index=False,
    )

    type_summary.to_csv(
        outdir / "type_summary.csv",
        index=False,
    )

    user_activity.to_csv(
        outdir / "user_activity_summary.csv",
        index=False,
        date_format="%Y-%m-%d %H:%M:%S",
    )

    daily_volume.to_csv(
        outdir / "daily_volume.csv",
        index=False,
    )

    monthly_volume.to_csv(
        outdir / "monthly_volume.csv",
        index=False,
    )

    type_direction_crosstab.to_csv(
        outdir / "type_direction_crosstab.csv",
        index=False,
    )

    duplicate_transaction_id_summary.to_csv(
        outdir / "duplicate_transaction_id_summary.csv",
        index=False,
        date_format="%Y-%m-%d %H:%M:%S",
    )

    # -----------------------------------------------------------------
    # Step J — Generate audit figures
    # -----------------------------------------------------------------

    figures_dir = outdir / "figures"
    figures_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 4.5))

    ax.plot(
        pd.to_datetime(daily_volume["event_day"]),
        daily_volume["transaction_count"],
    )

    ax.set_title("Daily Transaction Volume")
    ax.set_xlabel("Date")
    ax.set_ylabel("Transaction Count")
    ax.grid(True, alpha=0.3)

    save_figure(
        fig,
        figures_dir / "01_daily_transaction_volume.png",
    )

    plot_types = type_summary.sort_values(
        "transaction_count",
        ascending=False,
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        plot_types["type_label"],
        plot_types["transaction_count"],
    )

    ax.set_title("Transaction Count by Type")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Transaction Count")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig,
        figures_dir / "02_transaction_type_distribution.png",
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.hist(
        user_activity["transaction_count"],
        bins=25,
    )

    ax.set_title("Transactions per User")
    ax.set_xlabel("Transaction Count")
    ax.set_ylabel("Number of Users")
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig,
        figures_dir / "03_transactions_per_user_histogram.png",
    )

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.bar(
        monthly_volume["event_month"],
        monthly_volume["transaction_count"],
    )

    ax.set_title("Monthly Transaction Concentration")
    ax.set_xlabel("Month")
    ax.set_ylabel("Transaction Count")
    ax.tick_params(axis="x", rotation=40)
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig,
        figures_dir / "04_monthly_transaction_concentration.png",
    )

    # -----------------------------------------------------------------
    # Step K — Write executive audit summary
    # -----------------------------------------------------------------

    monthly_counts = canonical["event_month"].value_counts()

    summary = {
        "stage": "01_data_audit_and_canonicalization",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": input_path.name,
        "sheet": str(args.sheet),
        "raw_rows": int(len(df)),
        "valid_core_rows": int(len(valid)),
        "invalid_core_rows_excluded": int(
            df["invalid_core_record"].sum()
        ),
        "canonical_rows_after_exact_deduplication": int(
            len(canonical)
        ),
        "exact_duplicate_rows_removed": int(
            valid["exact_duplicate_removed_flag"].sum()
        ),
        "rows_in_exact_duplicate_groups": int(
            valid["exact_duplicate_group_flag"].sum()
        ),
        "users": int(canonical["user_token"].nunique()),
        "unique_counterparties_available": int(
            canonical["counterparty_token"].nunique()
        ),
        "counterparty_missing_rows": int(
            (~canonical["counterparty_available"]).sum()
        ),
        "transaction_id_missing_rows": int(
            (~canonical["transaction_id_available"]).sum()
        ),
        "rows_with_repeated_transaction_id": int(
            canonical["duplicate_transaction_id_flag"].sum()
        ),
        "source_order_time_reversals": int(
            canonical["source_order_time_reversal"].sum()
        ),
        "first_event_time": safe_iso(
            canonical["event_time"].min()
        ),
        "last_event_time": safe_iso(
            canonical["event_time"].max()
        ),
        "top_two_month_transaction_share": percentage(
            int(monthly_counts.head(2).sum()),
            len(canonical),
        ),
        "users_with_more_than_20_transactions": int(
            (user_activity["transaction_count"] > 20).sum()
        ),
        "users_with_more_than_30_transactions": int(
            (user_activity["transaction_count"] > 30).sum()
        ),
        "users_with_more_than_50_transactions": int(
            (user_activity["transaction_count"] > 50).sum()
        ),
        "gate_status": (
            "READY_FOR_REVIEW_ONLY — "
            "do not start feature engineering before audit review."
        ),
    }

    with open(
        outdir / "audit_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    with open(
        outdir / "NEXT_STEP_GATE.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            "Stage 01 completed.\n\n"
            "Mandatory review before Stage 02:\n"
            "1) audit_summary.json\n"
            "2) type_summary.csv\n"
            "3) user_activity_summary.csv\n"
            "4) duplicate_transaction_id_summary.csv\n"
            "5) figures/04_monthly_transaction_concentration.png\n\n"
            "Do NOT train Isolation Forest, LOF, ECOD, or any anomaly detector yet.\n"
            "The next gate determines:\n"
            "- warm-up threshold,\n"
            "- inclusion/exclusion policy for transaction groups,\n"
            "- handling of sparse historical dates,\n"
            "- temporal evaluation design.\n"
        )

    # -----------------------------------------------------------------
    # Step L — Console summary
    # -----------------------------------------------------------------

    print("\n" + "=" * 78)
    print("STAGE 01 COMPLETED: DATA AUDIT AND CANONICALIZATION")
    print("=" * 78)

    for key, value in summary.items():
        if key not in {
            "stage",
            "generated_at_utc",
            "input_file",
            "sheet",
            "gate_status",
        }:
            print(f"{key}: {value}")

    print(f"\nOutputs written to: {outdir}")
    print("Gate decision: STOP HERE and review outputs before Stage 02.")


if __name__ == "__main__":
    main()
