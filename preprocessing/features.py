from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C
from . import util as U


def assign_stream_ids(df: pd.DataFrame) -> pd.Series:
    cat = df["financial_category"].astype(str)
    sid = pd.Series(pd.NA, index=df.index, dtype="object")
    explicit = cat.isin(C.EXPLICIT_INFLOW_STREAMS + C.EXPLICIT_OUTFLOW_STREAMS)
    sid.loc[explicit] = "CAT::" + cat[explicit]
    xfer = cat.isin(["CREDIT_TRANSFER", "DEBIT_TRANSFER"]) & df["counterparty_fingerprint"].notna()
    sid.loc[xfer] = (
        "XFER::"
        + df.loc[xfer, "direction"].astype(str)
        + "::"
        + df.loc[xfer, "counterparty_fingerprint"].astype(str)
        + "::"
        + cat[xfer]
    )
    sid.loc[cat == "CREDIT_CASH_DEPOSIT"] = "CASH::CREDIT_CASH_DEPOSIT"
    cash_out = cat.isin(["DEBIT_CASH_WITHDRAWAL", "DEBIT_CARD_CASH"])
    sid.loc[cash_out] = "CASH::" + cat[cash_out]
    return sid


def build_stream_months(tx: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    U.verify(
        logger,
        "반복탐지는 각 월말의 과거 6개월만 본다",
        "전체 기간 클러스터를 과거 달에 붙이면 미래 입금이 과거 점수를 오염시킨다. order.csv는 시작일이 없어 쓰지 않는다.",
    )
    use = tx.loc[tx["is_zero_amount"] == 0].copy()
    use["stream_id"] = assign_stream_ids(use)
    use = use[use["stream_id"].notna()]
    sm = (
        use.groupby(["entity_id", "month_num", "stream_id", "financial_category", "direction"], as_index=False)
        .agg(
            monthly_amount_minor=("amount_minor", "sum"),
            day_anchor=("day_of_month", "median"),
        )
    )
    sm["day_anchor"] = np.minimum(sm["day_anchor"], 28.0)
    sm["kind"] = "other"
    sm.loc[sm["financial_category"] == "CREDIT_PENSION", "kind"] = "inflow_regular"
    sm.loc[sm["financial_category"] == "CREDIT_TRANSFER", "kind"] = "inflow_regular"
    sm.loc[sm["financial_category"].isin(C.EXPLICIT_OUTFLOW_STREAMS), "kind"] = "outflow_regular"
    sm.loc[sm["financial_category"] == "DEBIT_TRANSFER", "kind"] = "outflow_regular"
    sm.loc[sm["financial_category"] == "CREDIT_CASH_DEPOSIT", "kind"] = "cash_in"
    sm.loc[sm["financial_category"].isin(["DEBIT_CASH_WITHDRAWAL", "DEBIT_CARD_CASH"]), "kind"] = "cash_out"
    logger.info("stream-months rows=%s streams=%s", len(sm), sm["stream_id"].nunique())
    return sm


def _mad(values: np.ndarray) -> float:
    med = np.median(values)
    return float(np.median(np.abs(values - med)))


def score_window(amounts: np.ndarray, days: np.ndarray) -> dict:
    n = len(amounts)
    coverage = n / float(C.RECURRENCE_LOOKBACK)
    amount_median = float(np.median(amounts))
    amount_mad = _mad(amounts)
    day_mad = _mad(days)
    if amount_median > 0:
        robust_cv = C.ROBUST_CV_FACTOR * amount_mad / amount_median
    else:
        robust_cv = np.nan
    amount_stability = max(0.0, 1.0 - (robust_cv / C.RECURRENCE_CV_SCALE)) if amount_median > 0 else 0.0
    day_stability = max(0.0, 1.0 - (day_mad / C.RECURRENCE_DAY_SCALE))
    score = (
        C.RECURRENCE_W_COVERAGE * coverage
        + C.RECURRENCE_W_AMOUNT * amount_stability
        + C.RECURRENCE_W_DAY * day_stability
    )
    detected = (
        n >= C.RECURRENCE_MIN_ACTIVE
        and amount_median > 0
        and robust_cv <= C.RECURRENCE_MAX_ROBUST_CV
        and day_mad <= C.RECURRENCE_MAX_DAY_MAD
        and score >= C.RECURRENCE_MIN_SCORE
    )
    return {
        "n_active": n,
        "coverage": coverage,
        "amount_median": amount_median,
        "robust_cv": robust_cv,
        "day_mad": day_mad,
        "score": score,
        "detected": bool(detected),
    }


def compute_recurrence(panel: pd.DataFrame, stream_months: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """Causal 6-month recurrence per account-month via explode-to-origin."""
    sm = stream_months.copy()
    pieces = []
    for offset in range(C.RECURRENCE_LOOKBACK):
        tmp = sm.copy()
        tmp["origin_month_num"] = tmp["month_num"] + (C.RECURRENCE_LOOKBACK - 1 - offset)
        pieces.append(tmp)
    long = pd.concat(pieces, ignore_index=True)
    origins = panel[["entity_id", "month_num", "account_age_months"]].rename(columns={"month_num": "origin_month_num"})
    long = long.merge(origins, on=["entity_id", "origin_month_num"], how="inner")
    keys = ["entity_id", "origin_month_num", "stream_id", "kind", "financial_category"]
    g = long.groupby(keys, sort=False)
    long["amt_med"] = g["monthly_amount_minor"].transform("median")
    long["day_med"] = g["day_anchor"].transform("median")
    long["amt_dev"] = (long["monthly_amount_minor"] - long["amt_med"]).abs()
    long["day_dev"] = (long["day_anchor"] - long["day_med"]).abs()
    g = long.groupby(keys, sort=False)
    stream_scores = g.agg(
        n_active=("monthly_amount_minor", "size"),
        amount_median=("monthly_amount_minor", "median"),
        amount_mad=("amt_dev", "median"),
        day_mad=("day_dev", "median"),
    ).reset_index()
    stream_scores["coverage"] = stream_scores["n_active"] / float(C.RECURRENCE_LOOKBACK)
    pos = stream_scores["amount_median"] > 0
    stream_scores["robust_cv"] = np.nan
    stream_scores.loc[pos, "robust_cv"] = (
        C.ROBUST_CV_FACTOR * stream_scores.loc[pos, "amount_mad"] / stream_scores.loc[pos, "amount_median"]
    )
    stream_scores["amount_stability"] = 0.0
    stream_scores.loc[pos, "amount_stability"] = np.maximum(
        0.0, 1.0 - (stream_scores.loc[pos, "robust_cv"] / C.RECURRENCE_CV_SCALE)
    )
    stream_scores["day_stability"] = np.maximum(0.0, 1.0 - (stream_scores["day_mad"] / C.RECURRENCE_DAY_SCALE))
    stream_scores["score"] = (
        C.RECURRENCE_W_COVERAGE * stream_scores["coverage"]
        + C.RECURRENCE_W_AMOUNT * stream_scores["amount_stability"]
        + C.RECURRENCE_W_DAY * stream_scores["day_stability"]
    )
    stream_scores["detected"] = (
        (stream_scores["n_active"] >= C.RECURRENCE_MIN_ACTIVE)
        & (stream_scores["amount_median"] > 0)
        & (stream_scores["robust_cv"] <= C.RECURRENCE_MAX_ROBUST_CV)
        & (stream_scores["day_mad"] <= C.RECURRENCE_MAX_DAY_MAD)
        & (stream_scores["score"] >= C.RECURRENCE_MIN_SCORE)
    )
    stream_scores = stream_scores.rename(columns={"origin_month_num": "month_num"})
    logger.info("recurrence stream-windows=%s detected=%s", len(stream_scores), int(stream_scores["detected"].sum()))

    def _agg_kind(df: pd.DataFrame, kinds: list[str], prefix: str) -> pd.DataFrame:
        sub = df[df["kind"].isin(kinds)].copy()
        if sub.empty:
            return pd.DataFrame(columns=["entity_id", "month_num"])
        score_max_all = sub.groupby(["entity_id", "month_num"], as_index=False)["score"].max()
        score_max_all = score_max_all.rename(columns={"score": f"{prefix}_score_max"})
        det = sub[sub["detected"]].copy()
        if det.empty:
            out = score_max_all.copy()
            out[f"{prefix}_detected"] = 0
            out[f"{prefix}_stream_count"] = 0
            out[f"{prefix}_expected_amount_minor"] = 0
            out[f"{prefix}_coverage_6m"] = 0.0
            out[f"{prefix}_amount_cv_6m"] = np.nan
            return out
        w = np.clip(det["amount_median"].to_numpy(), 1, None)
        det["_w_cov"] = det["coverage"] * w
        det["_w"] = w
        agg = det.groupby(["entity_id", "month_num"], as_index=False).agg(
            **{
                f"{prefix}_stream_count": ("stream_id", "size"),
                f"{prefix}_expected_amount_minor": ("amount_median", "sum"),
                f"{prefix}_amount_cv_6m": ("robust_cv", "mean"),
                "_w_cov": ("_w_cov", "sum"),
                "_w": ("_w", "sum"),
            }
        )
        agg[f"{prefix}_detected"] = 1
        agg[f"{prefix}_coverage_6m"] = agg["_w_cov"] / agg["_w"]
        agg[f"{prefix}_expected_amount_minor"] = agg[f"{prefix}_expected_amount_minor"].round().astype("int64")
        agg = agg.drop(columns=["_w_cov", "_w"])
        out = score_max_all.merge(agg, on=["entity_id", "month_num"], how="left")
        out[f"{prefix}_detected"] = out[f"{prefix}_detected"].fillna(0).astype("int8")
        out[f"{prefix}_stream_count"] = out[f"{prefix}_stream_count"].fillna(0).astype("int64")
        out[f"{prefix}_expected_amount_minor"] = out[f"{prefix}_expected_amount_minor"].fillna(0).astype("int64")
        out[f"{prefix}_coverage_6m"] = out[f"{prefix}_coverage_6m"].fillna(0.0)
        return out

    inf = _agg_kind(stream_scores, ["inflow_regular"], "regular_inflow")
    outf = _agg_kind(stream_scores, ["outflow_regular"], "regular_outflow")

    def _cash_est(df: pd.DataFrame, kind: str, name: str) -> pd.DataFrame:
        sub = df[df["kind"] == kind]
        if sub.empty:
            return pd.DataFrame(columns=["entity_id", "month_num", name])
        det = sub[sub["detected"]]
        if det.empty:
            keys = sub[["entity_id", "month_num"]].drop_duplicates()
            keys[name] = 0
            return keys
        g = det.groupby(["entity_id", "month_num"], as_index=False)["amount_median"].sum()
        g[name] = g["amount_median"].round().astype("int64")
        return g[["entity_id", "month_num", name]]

    cash_in = _cash_est(stream_scores, "cash_in", "recurring_cash_deposit_estimate_minor")
    cash_out = _cash_est(stream_scores, "cash_out", "recurring_cash_withdrawal_estimate_minor")

    feat = panel[["entity_id", "month_num", "account_age_months"]].copy()
    feat = feat.merge(inf, on=["entity_id", "month_num"], how="left")
    feat = feat.merge(outf, on=["entity_id", "month_num"], how="left")
    feat = feat.merge(cash_in, on=["entity_id", "month_num"], how="left")
    feat = feat.merge(cash_out, on=["entity_id", "month_num"], how="left")
    incomplete = feat["account_age_months"] < (C.RECURRENCE_LOOKBACK - 1)
    feat["recurrence_window_incomplete"] = incomplete.astype("int8")
    num_fill0 = [
        "regular_inflow_detected",
        "regular_inflow_stream_count",
        "regular_inflow_expected_amount_minor",
        "regular_outflow_detected",
        "regular_outflow_stream_count",
        "regular_outflow_expected_amount_minor",
        "recurring_cash_deposit_estimate_minor",
        "recurring_cash_withdrawal_estimate_minor",
    ]
    for c in num_fill0:
        if c not in feat.columns:
            feat[c] = 0
        feat.loc[~incomplete, c] = feat.loc[~incomplete, c].fillna(0)
        feat.loc[incomplete, c] = np.nan
    for c in [
        "regular_inflow_score_max",
        "regular_inflow_coverage_6m",
        "regular_inflow_amount_cv_6m",
        "regular_outflow_score_max",
        "regular_outflow_coverage_6m",
        "regular_outflow_amount_cv_6m",
    ]:
        if c not in feat.columns:
            feat[c] = np.nan
        feat.loc[incomplete, c] = np.nan
    feat["recurrence_config"] = C.RECURRENCE_CONFIG_VERSION
    return feat.drop(columns=["account_age_months"])


def add_rolling(panel: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    U.verify(
        logger,
        "rolling은 현재 월 이하만 사용하고 부족 기간을 0으로 채우지 않는다",
        "앞을 0으로 채운 평균은 개설 초기를 저활동인 것처럼 보이게 한다.",
    )
    out = panel.sort_values(["entity_id", "month_num"]).copy()
    out["_neg_net"] = (out["net_cashflow_minor"] < 0).astype("float64")
    out["_no_tx"] = (out["has_transaction"] == 0).astype("float64")
    g = out.groupby("entity_id", sort=False)
    for col, alias in [
        ("gross_inflow_minor", "inflow"),
        ("gross_outflow_minor", "outflow"),
        ("net_cashflow_minor", "net"),
        ("ledger_end_balance_minor", "ledger"),
        ("explicit_contractual_outflow_minor", "contractual"),
    ]:
        for win in (3, 6, 12):
            out[f"{alias}_mean_{win}m"] = g[col].transform(lambda s: s.rolling(win, min_periods=win).mean())
            if alias != "ledger":
                out[f"{alias}_std_{win}m"] = g[col].transform(lambda s: s.rolling(win, min_periods=win).std(ddof=0))
                out[f"{alias}_median_{win}m"] = g[col].transform(lambda s: s.rolling(win, min_periods=win).median())
    out["ledger_min_6m"] = g["ledger_end_balance_minor"].transform(lambda s: s.rolling(6, min_periods=6).min())
    out["ledger_min_12m"] = g["ledger_end_balance_minor"].transform(lambda s: s.rolling(12, min_periods=12).min())
    out["negative_net_month_ratio_6m"] = g["_neg_net"].transform(lambda s: s.rolling(6, min_periods=6).mean())
    out["no_transaction_month_ratio_6m"] = g["_no_tx"].transform(lambda s: s.rolling(6, min_periods=6).mean())
    out = out.drop(columns=["_neg_net", "_no_tx"])
    g = out.groupby("entity_id", sort=False)

    def _ratio(num, den):
        den = den.astype(float)
        outv = np.where(den > 0, num / den, np.nan)
        miss = (den <= 0) | ~np.isfinite(den)
        return outv, miss.astype("int8")

    out["contractual_like_share_6m"], out["contractual_like_share_6m_denom_missing"] = _ratio(
        out["contractual_mean_6m"], out["outflow_mean_6m"]
    )
    out["regular_inflow_share_6m"], out["regular_inflow_share_6m_denom_missing"] = _ratio(
        out["regular_inflow_expected_amount_minor"], out["inflow_mean_6m"]
    )
    buf_num = np.clip(out["ledger_end_balance_minor"].astype(float), 0, None)
    out["cash_buffer_months_6m"], out["cash_buffer_months_6m_denom_missing"] = _ratio(
        buf_num, out["outflow_mean_6m"]
    )
    out["inflow_cv_6m"], out["inflow_cv_6m_denom_missing"] = _ratio(out["inflow_std_6m"], out["inflow_mean_6m"])
    out["outflow_cv_6m"], out["outflow_cv_6m_denom_missing"] = _ratio(out["outflow_std_6m"], out["outflow_mean_6m"])
    out["net_volatility_6m"] = out["net_std_6m"]
    lag_parts = []
    for col, alias in [
        ("gross_inflow_minor", "inflow"),
        ("gross_outflow_minor", "outflow"),
        ("net_cashflow_minor", "net"),
        ("tx_count", "tx_count"),
        ("ledger_end_balance_minor", "ledger"),
    ]:
        shifted = g[col]
        for lag in range(12):
            lag_parts.append(shifted.shift(lag).rename(f"{alias}_lag{lag}"))
    out = pd.concat([out] + lag_parts, axis=1)
    return out
