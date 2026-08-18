from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C
from . import util as U


def build_month_grid(owner: pd.DataFrame, tx: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    U.verify(
        logger,
        "격자는 개설월~마지막 거래월만 만든다",
        "개설 전을 0으로 채우면 없는 역사를 만든 것이고, 마지막 거래 이후는 해지 정보가 없다.",
    )
    last = tx.groupby("entity_id")["month_num"].max().rename("last_month_num")
    first_tx = tx.groupby("entity_id")["transaction_date"].min().rename("first_tx_date")
    meta = owner.merge(last, left_on="entity_id", right_index=True, how="left")
    meta = meta.merge(first_tx, left_on="entity_id", right_index=True, how="left")
    if meta["last_month_num"].isna().any():
        raise RuntimeError("account without transactions")
    first_tx_month_num = pd.to_datetime(meta["first_tx_date"]).map(lambda d: d.year * 12 + d.month)
    if not (first_tx_month_num.values == meta["open_month_num"].values).all():
        # spec: first tx date == open date for all 4500; month equality is implied
        n_bad = int((pd.to_datetime(meta["first_tx_date"]).dt.date.values != pd.to_datetime(meta["open_date"]).dt.date.values).sum())
        if n_bad:
            raise RuntimeError(f"first transaction date != open date for {n_bad} accounts")

    rows = []
    for rec in meta.itertuples(index=False):
        for n in range(int(rec.open_month_num), int(rec.last_month_num) + 1):
            rows.append((rec.entity_id, n))
    grid = pd.DataFrame(rows, columns=["entity_id", "month_num"])
    grid["month"] = grid["month_num"].map(U.month_num_to_date)
    grid["time_idx"] = grid["month_num"] - (1993 * 12 + 1)
    if len(grid) != C.FIXTURES["panel"]:
        raise RuntimeError(f"panel rows {len(grid)} != {C.FIXTURES['panel']}")
    return grid, meta


def monthly_aggregates(tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.copy()
    tx["is_in"] = (tx["direction"] == "INFLOW").astype("int16")
    tx["is_out"] = (tx["direction"] == "OUTFLOW").astype("int16")
    tx["is_neg_bal"] = (tx["balance_after_minor"] < 0).astype("int16")
    inf = (
        tx.loc[tx["direction"] == "INFLOW"]
        .groupby(["entity_id", "month_num"])["amount_minor"]
        .sum()
        .rename("gross_inflow_minor")
    )
    out = (
        tx.loc[tx["direction"] == "OUTFLOW"]
        .groupby(["entity_id", "month_num"])["amount_minor"]
        .sum()
        .rename("gross_outflow_minor")
    )
    net = tx.groupby(["entity_id", "month_num"])["signed_amount_minor"].sum().rename("net_cashflow_minor")
    counts = tx.groupby(["entity_id", "month_num"]).agg(
        tx_count=("transaction_id", "size"),
        inflow_tx_count=("is_in", "sum"),
        outflow_tx_count=("is_out", "sum"),
        active_day_count=("day_of_month", "nunique"),
        zero_amount_tx_count=("is_zero_amount", "sum"),
        tx_post_balance_min_minor=("balance_after_minor", "min"),
        tx_post_balance_max_minor=("balance_after_minor", "max"),
        tx_post_balance_mean_minor=("balance_after_minor", "mean"),
        negative_balance_tx_count=("is_neg_bal", "sum"),
        last_tx_day=("day_of_month", "max"),
    )
    max_in = (
        tx.loc[tx["direction"] == "INFLOW"]
        .groupby(["entity_id", "month_num"])["amount_minor"]
        .max()
        .rename("max_inflow_minor")
    )
    max_out = (
        tx.loc[tx["direction"] == "OUTFLOW"]
        .groupby(["entity_id", "month_num"])["amount_minor"]
        .max()
        .rename("max_outflow_minor")
    )
    uniq_in = (
        tx.loc[(tx["direction"] == "INFLOW") & tx["counterparty_fingerprint"].notna()]
        .groupby(["entity_id", "month_num"])["counterparty_fingerprint"]
        .nunique()
        .rename("unique_in_counterparties")
    )
    uniq_out = (
        tx.loc[(tx["direction"] == "OUTFLOW") & tx["counterparty_fingerprint"].notna()]
        .groupby(["entity_id", "month_num"])["counterparty_fingerprint"]
        .nunique()
        .rename("unique_out_counterparties")
    )
    monthly = (
        counts.join(inf, how="left")
        .join(out, how="left")
        .join(net, how="left")
        .join(max_in, how="left")
        .join(max_out, how="left")
        .join(uniq_in, how="left")
        .join(uniq_out, how="left")
        .reset_index()
    )
    monthly["gross_inflow_minor"] = monthly["gross_inflow_minor"].fillna(0).astype("int64")
    monthly["gross_outflow_minor"] = monthly["gross_outflow_minor"].fillna(0).astype("int64")
    monthly["net_cashflow_minor"] = monthly["net_cashflow_minor"].astype("int64")
    if not (
        monthly["net_cashflow_minor"]
        == monthly["gross_inflow_minor"] - monthly["gross_outflow_minor"]
    ).all():
        raise RuntimeError("monthly net identity broken")

    cat_amt = (
        tx.groupby(["entity_id", "month_num", "financial_category"])["amount_minor"]
        .sum()
        .unstack(fill_value=0)
    )
    cat_cnt = (
        tx.groupby(["entity_id", "month_num", "financial_category"])["transaction_id"]
        .size()
        .unstack(fill_value=0)
    )
    for c in C.CATEGORIES:
        if c not in cat_amt.columns:
            cat_amt[c] = 0
        if c not in cat_cnt.columns:
            cat_cnt[c] = 0
    cat_amt = cat_amt[C.CATEGORIES].rename(columns=lambda c: f"cat_{c.lower()}_amount_minor")
    cat_cnt = cat_cnt[C.CATEGORIES].rename(columns=lambda c: f"cat_{c.lower()}_count")
    cat_amt = cat_amt.reset_index()
    cat_cnt = cat_cnt.reset_index()
    monthly = monthly.merge(cat_amt, on=["entity_id", "month_num"], how="left")
    monthly = monthly.merge(cat_cnt, on=["entity_id", "month_num"], how="left")
    return monthly


def attach_asof_events(panel: pd.DataFrame, loan: pd.DataFrame, card: pd.DataFrame) -> pd.DataFrame:
    """Event tables aggregated as-of month; does not assume 1:1 forever."""
    out = panel.copy()
    out["loan_known"] = 0
    out["loan_original_amount_minor"] = 0
    out["loan_contract_duration_months"] = 0
    out["loan_contract_payment_minor"] = 0
    out["loan_age_months"] = 0
    out["loan_remaining_months_proxy"] = 0
    out["loan_not_yet_observed"] = 1
    if len(loan):
        L = loan.copy()
        # if multiple loans, take the latest grant that is already known at month m via merge conditions
        L = L.sort_values(["entity_id", "grant_month_num", "loan_id"])
        # explode as-of: for each loan, it is known from grant_month_num onward
        known = out[["entity_id", "month_num"]].merge(
            L[
                [
                    "entity_id",
                    "grant_month_num",
                    "amount_minor",
                    "duration",
                    "payment_minor",
                ]
            ],
            on="entity_id",
            how="left",
        )
        known = known[known["grant_month_num"].notna() & (known["month_num"] >= known["grant_month_num"])]
        if len(known):
            # if several known loans, keep the one with max grant_month_num then last row
            known = known.sort_values(["entity_id", "month_num", "grant_month_num"])
            known = known.groupby(["entity_id", "month_num"], as_index=False).tail(1)
            known["loan_age_months"] = (known["month_num"] - known["grant_month_num"]).astype("int64")
            known["loan_remaining_months_proxy"] = np.maximum(
                known["duration"] - known["loan_age_months"], 0
            ).astype("int64")
            asof = known.rename(
                columns={
                    "amount_minor": "_loan_amt",
                    "duration": "_loan_dur",
                    "payment_minor": "_loan_pay",
                    "loan_age_months": "_loan_age",
                    "loan_remaining_months_proxy": "_loan_rem",
                }
            )[["entity_id", "month_num", "_loan_amt", "_loan_dur", "_loan_pay", "_loan_age", "_loan_rem"]]
            out = out.merge(asof, on=["entity_id", "month_num"], how="left")
            mask = out["_loan_amt"].notna()
            out.loc[mask, "loan_known"] = 1
            out.loc[mask, "loan_original_amount_minor"] = out.loc[mask, "_loan_amt"]
            out.loc[mask, "loan_contract_duration_months"] = out.loc[mask, "_loan_dur"]
            out.loc[mask, "loan_contract_payment_minor"] = out.loc[mask, "_loan_pay"]
            out.loc[mask, "loan_age_months"] = out.loc[mask, "_loan_age"]
            out.loc[mask, "loan_remaining_months_proxy"] = out.loc[mask, "_loan_rem"]
            out.loc[mask, "loan_not_yet_observed"] = 0
            out = out.drop(columns=["_loan_amt", "_loan_dur", "_loan_pay", "_loan_age", "_loan_rem"])

    out["card_active"] = 0
    out["card_type"] = "NONE"
    out["card_age_months"] = 0
    out["card_not_yet_issued"] = 1
    if len(card):
        known_c = out[["entity_id", "month_num"]].merge(
            card[["entity_id", "issued_month_num", "card_type"]],
            on="entity_id",
            how="left",
        )
        known_c = known_c[known_c["issued_month_num"].notna() & (known_c["month_num"] >= known_c["issued_month_num"])]
        if len(known_c):
            known_c = known_c.sort_values(["entity_id", "month_num", "issued_month_num"])
            known_c = known_c.groupby(["entity_id", "month_num"], as_index=False).tail(1)
            known_c["card_age_months"] = (known_c["month_num"] - known_c["issued_month_num"]).astype("int64")
            out = out.merge(
                known_c[["entity_id", "month_num", "card_type", "card_age_months"]].rename(
                    columns={"card_type": "card_type_asof", "card_age_months": "card_age_months_asof"}
                ),
                on=["entity_id", "month_num"],
                how="left",
            )
            mask = out["card_type_asof"].notna()
            out.loc[mask, "card_active"] = 1
            out.loc[mask, "card_type"] = out.loc[mask, "card_type_asof"]
            out.loc[mask, "card_age_months"] = out.loc[mask, "card_age_months_asof"]
            out.loc[mask, "card_not_yet_issued"] = 0
            out = out.drop(columns=["card_type_asof", "card_age_months_asof"])
    return out


def add_calendar_demo(panel: pd.DataFrame, owner: pd.DataFrame) -> pd.DataFrame:
    out = panel.merge(
        owner[
            [
                "entity_id",
                "open_date",
                "open_month_num",
                "owner_birth_date",
                "owner_gender",
                "statement_frequency",
                "owner_region",
                "account_region",
                "same_district",
                "has_disponent_snapshot",
            ]
        ],
        on="entity_id",
        how="left",
    )
    out["month_of_year"] = out["month"].map(lambda d: d.month if not hasattr(d, "month") else pd.Timestamp(d).month)
    # month is date
    out["month_of_year"] = pd.to_datetime(out["month"]).dt.month
    out["year"] = pd.to_datetime(out["month"]).dt.year
    out["month_sin"] = np.sin(2 * np.pi * (out["month_of_year"] - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (out["month_of_year"] - 1) / 12)
    out["account_age_months"] = (out["month_num"] - out["open_month_num"]).astype("int64")
    out["is_opening_month"] = (out["account_age_months"] == 0).astype("int8")
    days_in_month = [
        U.month_end(pd.Timestamp(m).date()).day for m in out["month"]
    ]
    out["days_in_month"] = days_in_month
    open_day = pd.to_datetime(out["open_date"]).dt.day
    out["exposure_days"] = np.where(
        out["is_opening_month"] == 1,
        out["days_in_month"] - open_day + 1,
        out["days_in_month"],
    )
    out["exposure_fraction"] = out["exposure_days"] / out["days_in_month"]
    month_ends = [U.month_end(pd.Timestamp(m).date()) for m in out["month"]]
    births = pd.to_datetime(out["owner_birth_date"]).dt.date.tolist()
    out["owner_age_years"] = [U.completed_age(b, e) for b, e in zip(births, month_ends)]
    out["age_28_39"] = ((out["owner_age_years"] >= 28) & (out["owner_age_years"] < 40)).astype("int8")
    out["source_dataset"] = "BERKA"
    return out


def add_ledger_and_fill(panel: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    U.verify(
        logger,
        "월말 잔액은 파일 마지막 행이 아니라 원장 누적이다",
        "같은 날 거래 순서가 없어 파일 순서 잔액 연쇄가 약 34% 실패한다. 월 합계는 순서와 무관하므로 개설=0 누적이 canonical이다.",
    )
    out = panel.sort_values(["entity_id", "month_num"]).copy()
    out["has_transaction"] = (out["tx_count"].fillna(0) > 0).astype("int8")
    for col in [
        "gross_inflow_minor",
        "gross_outflow_minor",
        "net_cashflow_minor",
        "tx_count",
        "inflow_tx_count",
        "outflow_tx_count",
        "active_day_count",
        "zero_amount_tx_count",
        "unique_in_counterparties",
        "unique_out_counterparties",
        "negative_balance_tx_count",
    ]:
        if col not in out.columns:
            out[col] = 0
        out[col] = out[col].fillna(0)
    for c in C.CATEGORIES:
        a = f"cat_{c.lower()}_amount_minor"
        n = f"cat_{c.lower()}_count"
        if a not in out.columns:
            out[a] = 0
        if n not in out.columns:
            out[n] = 0
        out[a] = out[a].fillna(0).astype("int64")
        out[n] = out[n].fillna(0).astype("int64")

    credit_cols = [f"cat_{c.lower()}_amount_minor" for c in C.INFLOW_CATEGORIES]
    debit_cols = [f"cat_{c.lower()}_amount_minor" for c in C.OUTFLOW_CATEGORIES]
    if not (out[credit_cols].sum(axis=1).astype("int64") == out["gross_inflow_minor"].astype("int64")).all():
        raise RuntimeError("credit category sum != gross_inflow")
    if not (out[debit_cols].sum(axis=1).astype("int64") == out["gross_outflow_minor"].astype("int64")).all():
        raise RuntimeError("debit category sum != gross_outflow")

    out["ledger_end_balance_minor"] = out.groupby("entity_id")["net_cashflow_minor"].cumsum()
    out["ever_negative_in_month"] = (out["negative_balance_tx_count"] > 0).astype("int8")
    out["balance_stat_missing"] = (out["has_transaction"] == 0).astype("int8")
    # staleness: if has tx, days_in_month - last_tx_day; else previous staleness + days_in_month
    out["last_tx_day"] = out["last_tx_day"].fillna(np.nan)
    staleness = np.zeros(len(out), dtype="int64")
    prev_entity = None
    prev_stale = 0
    last_days = out["last_tx_day"].to_numpy()
    has = out["has_transaction"].to_numpy()
    dim = out["days_in_month"].to_numpy()
    ents = out["entity_id"].to_numpy()
    for i in range(len(out)):
        if ents[i] != prev_entity:
            prev_entity = ents[i]
            prev_stale = 0
        if has[i] == 1 and not np.isnan(last_days[i]):
            prev_stale = int(dim[i] - last_days[i])
        else:
            prev_stale = int(prev_stale + dim[i])
        staleness[i] = prev_stale
    out["balance_staleness_days"] = staleness
    out["max_inflow_share"] = np.where(
        out["gross_inflow_minor"] > 0, out["max_inflow_minor"] / out["gross_inflow_minor"], np.nan
    )
    out["max_outflow_share"] = np.where(
        out["gross_outflow_minor"] > 0, out["max_outflow_minor"] / out["gross_outflow_minor"], np.nan
    )
    out["explicit_contractual_outflow_minor"] = out[
        [f"cat_{c.lower()}_amount_minor" for c in C.CONTRACTUAL_CATS]
    ].sum(axis=1).astype("int64")
    n_gap = int((out["has_transaction"] == 0).sum())
    n_obs = int((out["has_transaction"] == 1).sum())
    if n_gap != C.FIXTURES["gap_months"] or n_obs != C.FIXTURES["observed_months"]:
        raise RuntimeError(f"gap/obs months {n_gap}/{n_obs} != fixture")
    logger.info("GOLD grid observed=%s gap=%s", n_obs, n_gap)
    return out
