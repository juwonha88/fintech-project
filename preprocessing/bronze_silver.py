from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd

from . import config as C
from . import util as U


def build_bronze(logger: logging.Logger) -> dict[str, pd.DataFrame]:
    U.verify(
        logger,
        "Bronze는 의미 부여 없이 형만 고정한다",
        "카테고리/월합계/split을 여기서 만들면 원문 추적이 불가능해진다.",
    )
    tables = {}

    account = U.read_berka_csv(C.RAW / "account.csv")
    account["account_id"] = account["account_id"].astype("int64")
    account["district_id"] = account["district_id"].astype("int64")
    account["frequency_raw"] = account["frequency"]
    account["statement_frequency"] = account["frequency"].map(C.FREQ_MAP)
    if account["statement_frequency"].isna().any():
        raise RuntimeError("unknown account.frequency")
    account["open_date"] = account["date"].map(U.parse_event_yymmdd)
    account["open_month"] = account["open_date"].map(U.month_start)
    account["open_month_num"] = account["open_date"].map(U.month_num)
    tables["account"] = account

    client = U.read_berka_csv(C.RAW / "client.csv")
    client["client_id"] = client["client_id"].astype("int64")
    client["district_id"] = client["district_id"].astype("int64")
    parsed = client["birth_number"].map(U.parse_birth_number)
    client["birth_date"] = parsed.map(lambda x: x[0])
    client["gender"] = parsed.map(lambda x: x[1])
    tables["client"] = client

    disp = U.read_berka_csv(C.RAW / "disp.csv")
    for col in ["disp_id", "client_id", "account_id"]:
        disp[col] = disp[col].astype("int64")
    tables["disp"] = disp

    trans = U.read_berka_csv(C.RAW / "trans.csv")
    trans["trans_id"] = trans["trans_id"].astype("int64")
    trans["account_id"] = trans["account_id"].astype("int64")
    trans["transaction_date"] = trans["date"].map(U.parse_event_yymmdd)
    trans["amount_minor"] = U.money_minor(trans["amount"])
    trans["balance_after_minor"] = U.money_minor(trans["balance"])
    trans["raw_type"] = trans["type"]
    trans["raw_operation"] = trans["operation"]
    trans["raw_k_symbol"] = trans["k_symbol"]
    trans["operation"] = trans["operation"].str.strip().replace({"": None})
    trans["k_symbol"] = trans["k_symbol"].str.strip().replace({"": None})
    trans["bank"] = trans["bank"].str.strip().replace({"": None})
    trans["partner_account"] = trans["account"].str.strip().replace({"": None})
    tables["trans"] = trans

    loan = U.read_berka_csv(C.RAW / "loan.csv")
    loan["loan_id"] = loan["loan_id"].astype("int64")
    loan["account_id"] = loan["account_id"].astype("int64")
    loan["loan_date"] = loan["date"].map(U.parse_event_yymmdd)
    loan["amount_minor"] = U.money_minor(loan["amount"])
    loan["payment_minor"] = U.money_minor(loan["payments"])
    loan["duration"] = loan["duration"].astype("int64")
    loan["status_raw"] = loan["status"]  # audit only
    tables["loan"] = loan

    card = U.read_berka_csv(C.RAW / "card.csv")
    card["card_id"] = card["card_id"].astype("int64")
    card["disp_id"] = card["disp_id"].astype("int64")
    card["issued_date"] = card["issued"].map(U.parse_card_issued)
    card["card_type"] = card["type"].str.lower()
    tables["card"] = card

    order = U.read_berka_csv(C.RAW / "order.csv")
    for col in ["order_id", "account_id"]:
        order[col] = order[col].astype("int64")
    order["amount_minor"] = U.money_minor(order["amount"])
    tables["order"] = order

    district = U.read_berka_csv(C.RAW / "district.csv")
    district = district.rename(columns={district.columns[0]: "district_id"})
    district["district_id"] = district["district_id"].astype("int64")
    tables["district"] = district

    _bronze_hard_fail(logger, tables)
    for name, df in tables.items():
        # parquet-friendly copies: dates as datetime64
        out = df.copy()
        for col in out.columns:
            if out[col].dtype == object:
                sample = out[col].dropna()
                if len(sample) and hasattr(sample.iloc[0], "year"):
                    out[col] = pd.to_datetime(out[col])
        U.write_parquet(out, C.BRONZE / f"{name}.parquet")
        logger.info("BRONZE wrote %s rows=%s cols=%s", name, len(out), len(out.columns))
    return tables


def _bronze_hard_fail(logger: logging.Logger, tables: dict[str, pd.DataFrame]) -> None:
    acc, client, disp, trans = tables["account"], tables["client"], tables["disp"], tables["trans"]
    loan, card, order = tables["loan"], tables["card"], tables["order"]

    for name, df, pk in [
        ("account", acc, "account_id"),
        ("client", client, "client_id"),
        ("disp", disp, "disp_id"),
        ("trans", trans, "trans_id"),
        ("loan", loan, "loan_id"),
        ("card", card, "card_id"),
        ("order", order, "order_id"),
    ]:
        if df[pk].duplicated().any():
            raise RuntimeError(f"PK duplicate in {name}.{pk}")
        if len(df) != C.FIXTURES[name]:
            raise RuntimeError(f"{name} row count {len(df)} != {C.FIXTURES[name]}")

    def missing(left, lcol, right, rcol) -> int:
        return int((~left[lcol].isin(right[rcol])).sum())

    checks = {
        "disp.account": missing(disp, "account_id", acc, "account_id"),
        "disp.client": missing(disp, "client_id", client, "client_id"),
        "trans.account": missing(trans, "account_id", acc, "account_id"),
        "loan.account": missing(loan, "account_id", acc, "account_id"),
        "order.account": missing(order, "account_id", acc, "account_id"),
        "card.disp": missing(card, "disp_id", disp, "disp_id"),
    }
    if any(checks.values()):
        raise RuntimeError(f"FK missing: {checks}")

    if (trans["amount_minor"] < 0).any():
        raise RuntimeError("negative amount")
    unknown_type = set(trans["raw_type"].unique()) - {"PRIJEM", "VYDAJ", "VYBER"}
    if unknown_type:
        raise RuntimeError(f"unknown trans.type {unknown_type}")

    owners = disp[disp["type"] == "OWNER"]
    if owners.groupby("account_id").size().ne(1).any():
        raise RuntimeError("OWNER not exactly 1 per account")
    if set(acc["account_id"]) - set(owners["account_id"]):
        raise RuntimeError("account without OWNER")

    open_map = acc.set_index("account_id")["open_date"]
    if (trans["transaction_date"] < trans["account_id"].map(open_map)).any():
        raise RuntimeError("transaction before account open")
    loan_open = loan.merge(acc[["account_id", "open_date"]], on="account_id")
    if (loan_open["loan_date"] < loan_open["open_date"]).any():
        raise RuntimeError("loan before account open")
    card_acc = card.merge(disp[["disp_id", "account_id"]], on="disp_id").merge(
        acc[["account_id", "open_date"]], on="account_id"
    )
    if (card_acc["issued_date"] < card_acc["open_date"]).any():
        raise RuntimeError("card before account open")

    logger.info("BRONZE hard-fail checks passed")


def assign_category(direction: np.ndarray, operation: np.ndarray, k_symbol: np.ndarray) -> np.ndarray:
    """Purpose overwrites operation. Lowest priority first."""
    op = np.array([(x if isinstance(x, str) else "") for x in operation], dtype=object)
    ks = np.array([(x if isinstance(x, str) else "") for x in k_symbol], dtype=object)
    cat = np.empty(len(direction), dtype=object)
    inflow = direction == "INFLOW"
    cat[inflow] = "CREDIT_OTHER"
    cat[~inflow] = "DEBIT_OTHER"
    cat[inflow & (op == "VKLAD")] = "CREDIT_CASH_DEPOSIT"
    cat[inflow & (op == "PREVOD Z UCTU")] = "CREDIT_TRANSFER"
    cat[~inflow & (op == "PREVOD NA UCET")] = "DEBIT_TRANSFER"
    cat[~inflow & (op == "VYBER")] = "DEBIT_CASH_WITHDRAWAL"
    cat[~inflow & (op == "VYBER KARTOU")] = "DEBIT_CARD_CASH"
    cat[~inflow & (ks == "SANKC. UROK")] = "DEBIT_PENALTY_INTEREST"
    cat[~inflow & (ks == "SLUZBY")] = "DEBIT_BANK_FEE"
    cat[~inflow & (ks == "POJISTNE")] = "DEBIT_INSURANCE"
    cat[~inflow & (ks == "UVER")] = "DEBIT_LOAN_REPAYMENT"
    cat[~inflow & (ks == "SIPO")] = "DEBIT_HOUSEHOLD_SIPO"
    cat[inflow & (ks == "UROK")] = "CREDIT_INTEREST"
    cat[inflow & (ks == "DUCHOD")] = "CREDIT_PENSION"
    return cat


def build_silver(logger: logging.Logger, bronze: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    U.verify(
        logger,
        "거래마다 방향 1개·카테고리 1개만 부여한다",
        "operation과 k_symbol을 같은 레벨로 금액 feature를 만들면 SIPO 이체가 이중 집계된다. 목적을 방식보다 앞에 둔다.",
    )
    trans = bronze["trans"].copy()
    direction = np.where(trans["raw_type"].to_numpy() == "PRIJEM", "INFLOW", "OUTFLOW")
    trans["direction"] = direction
    trans["signed_amount_minor"] = np.where(trans["direction"] == "INFLOW", trans["amount_minor"], -trans["amount_minor"])
    trans["financial_category"] = assign_category(
        trans["direction"].to_numpy(),
        trans["operation"].to_numpy(),
        trans["k_symbol"].to_numpy(),
    )
    expected_in = {"DUCHOD", "UROK"}
    expected_out = {"SIPO", "UVER", "POJISTNE", "SLUZBY", "SANKC. UROK"}
    ks = trans["k_symbol"].fillna("")
    conflict = (
        (ks.isin(expected_in) & (trans["direction"] != "INFLOW"))
        | (ks.isin(expected_out) & (trans["direction"] != "OUTFLOW"))
    )
    trans["taxonomy_conflict"] = conflict.astype("int8")
    if trans["taxonomy_conflict"].sum() != 0:
        raise RuntimeError("taxonomy direction conflict")

    op_map = {
        "VYBER KARTOU": "CARD_WITHDRAWAL",
        "VKLAD": "CASH_DEPOSIT",
        "PREVOD Z UCTU": "INCOMING_BANK_TRANSFER",
        "VYBER": "CASH_WITHDRAWAL",
        "PREVOD NA UCET": "OUTGOING_BANK_TRANSFER",
    }
    trans["operation_norm"] = trans["operation"].map(op_map).fillna("NOT_RECORDED")
    purpose_map = {
        "POJISTNE": "INSURANCE",
        "SLUZBY": "STATEMENT_FEE",
        "UROK": "INTEREST_CREDIT",
        "SANKC. UROK": "PENALTY_INTEREST",
        "SIPO": "HOUSEHOLD_SIPO",
        "DUCHOD": "PENSION",
        "UVER": "LOAN_REPAYMENT",
    }
    trans["purpose_norm"] = trans["k_symbol"].map(purpose_map).fillna("NOT_RECORDED")
    trans["is_zero_amount"] = (trans["amount_minor"] == 0).astype("int8")
    trans["month"] = trans["transaction_date"].map(U.month_start)
    trans["month_num"] = trans["transaction_date"].map(U.month_num)
    trans["day_of_month"] = pd.to_datetime(trans["transaction_date"]).dt.day

    fp_src = (
        trans["direction"].fillna("")
        + "|"
        + trans["bank"].fillna("")
        + "|"
        + trans["partner_account"].fillna("")
    )
    has_cp = trans["bank"].notna() & trans["partner_account"].notna()
    trans["counterparty_fingerprint"] = None
    if has_cp.any():
        trans.loc[has_cp, "counterparty_fingerprint"] = [
            hashlib.sha256(s.encode("utf-8")).hexdigest()[:16] for s in fp_src[has_cp].tolist()
        ]

    silver_tx = trans.rename(columns={"trans_id": "transaction_id", "account_id": "entity_id"})[
        [
            "transaction_id",
            "entity_id",
            "transaction_date",
            "month",
            "month_num",
            "day_of_month",
            "direction",
            "amount_minor",
            "signed_amount_minor",
            "balance_after_minor",
            "raw_type",
            "raw_operation",
            "raw_k_symbol",
            "operation_norm",
            "purpose_norm",
            "financial_category",
            "bank",
            "partner_account",
            "counterparty_fingerprint",
            "is_zero_amount",
            "taxonomy_conflict",
        ]
    ].copy()
    silver_tx["source_dataset"] = "BERKA"

    credit_sum = int(silver_tx.loc[silver_tx["financial_category"].str.startswith("CREDIT"), "amount_minor"].sum())
    debit_sum = int(silver_tx.loc[silver_tx["financial_category"].str.startswith("DEBIT"), "amount_minor"].sum())
    in_sum = int(silver_tx.loc[silver_tx["direction"] == "INFLOW", "amount_minor"].sum())
    out_sum = int(silver_tx.loc[silver_tx["direction"] == "OUTFLOW", "amount_minor"].sum())
    if credit_sum != in_sum or debit_sum != out_sum:
        raise RuntimeError("category sums != direction sums")
    if silver_tx["financial_category"].isna().any():
        raise RuntimeError("unassigned category")

    acc = bronze["account"]
    disp = bronze["disp"]
    client = bronze["client"]
    owners = disp[disp["type"] == "OWNER"][["account_id", "client_id", "disp_id"]]
    n_disp = disp[disp["type"] == "DISPONENT"].groupby("account_id").size().rename("n_disponent")
    owner = owners.merge(client, on="client_id", how="left").merge(
        acc[["account_id", "open_date", "open_month", "open_month_num", "statement_frequency", "district_id"]],
        on="account_id",
        how="left",
        suffixes=("_client", "_account"),
    )
    owner = owner.merge(n_disp, left_on="account_id", right_index=True, how="left")
    owner["n_disponent"] = owner["n_disponent"].fillna(0).astype("int64")
    owner["has_disponent_snapshot"] = (owner["n_disponent"] > 0).astype("int8")
    owner = owner.rename(
        columns={
            "account_id": "entity_id",
            "client_id": "owner_client_id",
            "district_id_client": "owner_residence_district",
            "district_id_account": "account_district",
            "gender": "owner_gender",
            "birth_date": "owner_birth_date",
        }
    )
    dist = bronze["district"][["district_id", "A3"]].rename(columns={"A3": "region"})
    owner = owner.merge(
        dist.rename(columns={"district_id": "owner_residence_district", "region": "owner_region"}),
        on="owner_residence_district",
        how="left",
    )
    owner = owner.merge(
        dist.rename(columns={"district_id": "account_district", "region": "account_region"}),
        on="account_district",
        how="left",
    )
    owner["same_district"] = (owner["owner_residence_district"] == owner["account_district"]).astype("int8")
    silver_owner = owner[
        [
            "entity_id",
            "owner_client_id",
            "disp_id",
            "owner_birth_date",
            "owner_gender",
            "open_date",
            "open_month",
            "open_month_num",
            "statement_frequency",
            "owner_residence_district",
            "account_district",
            "owner_region",
            "account_region",
            "same_district",
            "has_disponent_snapshot",
            "n_disponent",
        ]
    ].copy()

    loan = bronze["loan"].rename(columns={"account_id": "entity_id"})[
        ["loan_id", "entity_id", "loan_date", "amount_minor", "duration", "payment_minor", "status_raw"]
    ].copy()
    loan["grant_month"] = loan["loan_date"].map(U.month_start)
    loan["grant_month_num"] = loan["loan_date"].map(U.month_num)

    card = bronze["card"].merge(
        disp[["disp_id", "account_id", "type"]].rename(columns={"type": "disp_type"}),
        on="disp_id",
        how="left",
    )
    if (card["disp_type"] != "OWNER").any():
        logger.warning("cards on non-OWNER dispositions exist: %s", int((card["disp_type"] != "OWNER").sum()))
    card = card.rename(columns={"account_id": "entity_id"})
    card["issued_month_num"] = card["issued_date"].map(U.month_num)
    silver_card = card[
        ["card_id", "entity_id", "disp_id", "disp_type", "card_type", "issued_date", "issued_month_num"]
    ].copy()

    for name, df in {
        "transactions": silver_tx,
        "account_owner": silver_owner,
        "loan_events": loan,
        "card_events": silver_card,
    }.items():
        out = df.copy()
        for col in out.columns:
            if out[col].dtype == object:
                sample = out[col].dropna()
                if len(sample) and hasattr(sample.iloc[0], "year") and not isinstance(sample.iloc[0], str):
                    out[col] = pd.to_datetime(out[col])
        U.write_parquet(out, C.SILVER / f"{name}.parquet")
        logger.info("SILVER wrote %s rows=%s", name, len(out))

    counts = silver_tx.groupby("financial_category").size().to_dict()
    logger.info("SILVER category counts: %s", counts)
    return {
        "transactions": silver_tx,
        "account_owner": silver_owner,
        "loan_events": loan,
        "card_events": silver_card,
    }
