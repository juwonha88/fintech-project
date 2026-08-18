from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C
from . import util as U

CAT_AMOUNT_COLS = [f"cat_{c.lower()}_amount_minor" for c in C.CATEGORIES]
CAT_COUNT_COLS = [f"cat_{c.lower()}_count" for c in C.CATEGORIES]

SEQUENCE_OBS_COLS = (
    [
        "gross_inflow_minor",
        "gross_outflow_minor",
        "net_cashflow_minor",
        "tx_count",
        "has_transaction",
        "active_day_count",
        "ledger_end_balance_minor",
        "month_sin",
        "month_cos",
        "account_age_months",
        "exposure_fraction",
        "balance_staleness_days",
        "balance_stat_missing",
        "regular_inflow_expected_amount_minor",
        "regular_outflow_expected_amount_minor",
        "regular_inflow_score_max",
        "regular_outflow_score_max",
        "loan_known",
        "loan_remaining_months_proxy",
        "card_active",
        "explicit_contractual_outflow_minor",
    ]
    + CAT_AMOUNT_COLS
)

XGB_NUM_COLS = (
    [
        "gross_inflow_minor",
        "gross_outflow_minor",
        "net_cashflow_minor",
        "tx_count",
        "inflow_tx_count",
        "outflow_tx_count",
        "active_day_count",
        "has_transaction",
        "ledger_end_balance_minor",
        "tx_post_balance_min_minor",
        "tx_post_balance_max_minor",
        "tx_post_balance_mean_minor",
        "balance_staleness_days",
        "balance_stat_missing",
        "month_sin",
        "month_cos",
        "account_age_months",
        "exposure_fraction",
        "exposure_days",
        "is_opening_month",
        "owner_age_years",
        "age_28_39",
        "same_district",
        "loan_known",
        "loan_original_amount_minor",
        "loan_contract_duration_months",
        "loan_contract_payment_minor",
        "loan_age_months",
        "loan_remaining_months_proxy",
        "card_active",
        "card_age_months",
        "regular_inflow_detected",
        "regular_inflow_stream_count",
        "regular_inflow_expected_amount_minor",
        "regular_inflow_score_max",
        "regular_inflow_coverage_6m",
        "regular_inflow_amount_cv_6m",
        "regular_outflow_detected",
        "regular_outflow_stream_count",
        "regular_outflow_expected_amount_minor",
        "regular_outflow_score_max",
        "regular_outflow_coverage_6m",
        "regular_outflow_amount_cv_6m",
        "recurring_cash_deposit_estimate_minor",
        "recurring_cash_withdrawal_estimate_minor",
        "recurrence_window_incomplete",
        "explicit_contractual_outflow_minor",
        "inflow_mean_3m",
        "inflow_mean_6m",
        "inflow_mean_12m",
        "outflow_mean_3m",
        "outflow_mean_6m",
        "outflow_mean_12m",
        "net_mean_3m",
        "net_mean_6m",
        "net_mean_12m",
        "inflow_std_6m",
        "outflow_std_6m",
        "net_std_6m",
        "inflow_median_6m",
        "outflow_median_6m",
        "ledger_min_6m",
        "ledger_min_12m",
        "negative_net_month_ratio_6m",
        "no_transaction_month_ratio_6m",
        "contractual_like_share_6m",
        "contractual_like_share_6m_denom_missing",
        "regular_inflow_share_6m",
        "regular_inflow_share_6m_denom_missing",
        "cash_buffer_months_6m",
        "cash_buffer_months_6m_denom_missing",
        "inflow_cv_6m",
        "inflow_cv_6m_denom_missing",
        "outflow_cv_6m",
        "outflow_cv_6m_denom_missing",
        "net_volatility_6m",
    ]
    + [f"inflow_lag{i}" for i in range(12)]
    + [f"outflow_lag{i}" for i in range(12)]
    + [f"net_lag{i}" for i in range(12)]
    + CAT_AMOUNT_COLS
    + CAT_COUNT_COLS
    + [
        "expected_regular_inflow_h1",
        "expected_regular_inflow_h2",
        "expected_regular_inflow_h3",
        "expected_fixed_outflow_h1",
        "expected_fixed_outflow_h2",
        "expected_fixed_outflow_h3",
        "known_loan_remaining_h1",
        "known_loan_remaining_h2",
        "known_loan_remaining_h3",
        "known_month_sin_h1",
        "known_month_sin_h2",
        "known_month_sin_h3",
        "known_month_cos_h1",
        "known_month_cos_h2",
        "known_month_cos_h3",
    ]
)

XGB_CAT_COLS = ["statement_frequency", "owner_gender", "card_type", "owner_region"]
XGB_KEYS = [
    "entity_id",
    "origin_month_num",
    "split",
    "age_28_39",
    "seen_entity_at_fit",
    "entity_fit_slice",
    "unseen_entity_due_to_window_eligibility",
]
Y_COLS = [
    "y_gross_inflow_h1",
    "y_gross_inflow_h2",
    "y_gross_inflow_h3",
    "y_gross_outflow_h1",
    "y_gross_outflow_h2",
    "y_gross_outflow_h3",
    "y_net_cashflow_h1",
    "y_net_cashflow_h2",
    "y_net_cashflow_h3",
    "y_inflow_3m_sum",
    "y_outflow_3m_sum",
    "y_net_3m_sum",
]


def _encoder_frame(features: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Long encoder rows: 12 months per window, never including t+1..t+3 facts."""
    keys = windows[["entity_id", "origin_month_num"]].copy()
    pieces = []
    feat_cols = ["entity_id", "month_num"] + [c for c in SEQUENCE_OBS_COLS if c in features.columns]
    slim = features[feat_cols]
    for lag in range(C.ENCODER_MONTHS):
        tmp = keys.copy()
        tmp["month_num"] = tmp["origin_month_num"] - (C.ENCODER_MONTHS - 1 - lag)
        tmp["encoder_step"] = lag
        pieces.append(tmp)
    long = pd.concat(pieces, ignore_index=True)
    long = long.merge(slim, on=["entity_id", "month_num"], how="left")
    sizes = long.groupby(["entity_id", "origin_month_num"]).size()
    if not (sizes == C.ENCODER_MONTHS).all():
        raise RuntimeError("encoder length is not 12 for every window")
    if long["gross_inflow_minor"].isna().any():
        raise RuntimeError("encoder month missing from panel")
    return long


def build_naive_view(features: pd.DataFrame, windows: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    U.verify(
        logger,
        "Naive는 같은 윈도우의 encoder만 사용한다",
        "last value / rolling mean / seasonal12. Deep model이 이것을 못 이기면 전처리를 먼저 의심한다.",
    )
    model = windows[windows["split"].isin(["train", "val", "test"])].copy()
    enc = _encoder_frame(features, model)

    def _from_pivot(col: str, prefix: str) -> pd.DataFrame:
        piv = enc.pivot(index=["entity_id", "origin_month_num"], columns="encoder_step", values=col)
        piv = piv.reindex(columns=list(range(C.ENCODER_MONTHS)))
        if piv.isna().any().any():
            raise RuntimeError(f"naive encoder gap in {col}")
        out = pd.DataFrame(
            {
                "naive_last": piv[C.ENCODER_MONTHS - 1],
                "naive_mean3": piv[list(range(C.ENCODER_MONTHS - 3, C.ENCODER_MONTHS))].mean(axis=1),
                "naive_mean6": piv[list(range(C.ENCODER_MONTHS - 6, C.ENCODER_MONTHS))].mean(axis=1),
                "naive_mean12": piv.mean(axis=1),
                "naive_seasonal_h1": piv[0],
                "naive_seasonal_h2": piv[1],
                "naive_seasonal_h3": piv[2],
            }
        )
        out = out.rename(columns=lambda c: c.replace("naive_", f"{prefix}_"))
        return out.reset_index()

    inf = _from_pivot("gross_inflow_minor", "naive_inflow")
    outf = _from_pivot("gross_outflow_minor", "naive_outflow")
    net = _from_pivot("net_cashflow_minor", "naive_net")
    view = model[XGB_KEYS + Y_COLS].merge(inf, on=["entity_id", "origin_month_num"])
    view = view.merge(outf, on=["entity_id", "origin_month_num"])
    view = view.merge(net, on=["entity_id", "origin_month_num"])
    for h in (1, 2, 3):
        view[f"naive_inflow_h{h}_last"] = view["naive_inflow_last"]
        view[f"naive_outflow_h{h}_last"] = view["naive_outflow_last"]
        view[f"naive_inflow_h{h}_mean12"] = view["naive_inflow_mean12"]
        view[f"naive_outflow_h{h}_mean12"] = view["naive_outflow_mean12"]
        view[f"naive_net_h{h}_from_io"] = view[f"naive_inflow_h{h}_last"] - view[f"naive_outflow_h{h}_last"]
    U.write_parquet(view, C.VIEWS / "naive" / "windows.parquet")
    logger.info("VIEW naive rows=%s", len(view))
    return view


def _onehot_train_only(df: pd.DataFrame, train_mask: pd.Series, col: str) -> tuple[pd.DataFrame, list[str]]:
    vocab = sorted(df.loc[train_mask, col].fillna("UNK").astype(str).unique().tolist())
    if "UNK" not in vocab:
        vocab.append("UNK")
    series = df[col].fillna("UNK").astype(str)
    series = series.where(series.isin(vocab), "UNK")
    dummies = pd.get_dummies(series, prefix=col, dtype="int8")
    expected = [f"{col}_{v}" for v in vocab]
    for name in expected:
        if name not in dummies.columns:
            dummies[name] = np.int8(0)
    return dummies[expected], vocab


def build_xgboost_view(windows: pd.DataFrame, logger: logging.Logger) -> dict:
    U.verify(
        logger,
        "XGBoost 범주 one-hot과 결측 채움은 train vocabulary만 본다",
        "전체 기간으로 vocab/imputer를 구하면 validation/test 정보가 학습 행렬에 들어간다.",
    )
    model = windows[windows["split"].isin(["train", "val", "test"])].copy()
    missing_num = [c for c in XGB_NUM_COLS if c not in model.columns]
    if missing_num:
        raise RuntimeError(f"xgboost missing numeric cols: {missing_num[:12]}")
    train_mask = model["split"] == "train"
    dummy_parts = []
    vocabs = {}
    for col in XGB_CAT_COLS:
        dummies, vocab = _onehot_train_only(model, train_mask, col)
        dummy_parts.append(dummies)
        vocabs[col] = vocab
        logger.info("XGB vocab %s size=%s", col, len(vocab))

    # train-only median impute for numeric (does not use val/test)
    num = model[XGB_NUM_COLS].copy()
    med = num.loc[train_mask].median(numeric_only=True)
    was_na = num.isna()
    num = num.fillna(med)
    # remaining NA (column all-NA in train) → 0, with mask already in *_denom_missing
    num = num.fillna(0)

    feats = pd.concat([num.reset_index(drop=True)] + [d.reset_index(drop=True) for d in dummy_parts], axis=1)
    feature_names = list(feats.columns)
    if any(n == "entity_id" or n.startswith("entity_id_") for n in feature_names):
        raise RuntimeError("entity_id leaked into xgboost features")
    keys = model[XGB_KEYS + Y_COLS].reset_index(drop=True)
    out = pd.concat([keys, feats], axis=1)
    out = out.loc[:, ~out.columns.duplicated()].copy()
    for split in ("train", "val", "test"):
        part = out[out["split"] == split]
        U.write_parquet(part, C.VIEWS / "xgboost" / f"{split}.parquet")
        logger.info("VIEW xgboost %s rows=%s cols=%s", split, len(part), part.shape[1])
    U.write_json(
        {
            "feature_names": feature_names,
            "numeric_cols": XGB_NUM_COLS,
            "categorical_cols": XGB_CAT_COLS,
            "vocabs": vocabs,
            "target_cols": Y_COLS,
            "imputer": "train_median",
            "lag_convention": "lag0=origin t, lag11=t-11",
        },
        C.VIEWS / "xgboost" / "schema.json",
    )
    na_frac = float(was_na.loc[train_mask].mean().mean())
    logger.info("XGB train numeric NA fraction before impute=%.6f", na_frac)
    return {"feature_names": feature_names, "vocabs": vocabs}


def build_sequence_views(features: pd.DataFrame, windows: pd.DataFrame, logger: logging.Logger) -> None:
    import shutil

    U.verify(
        logger,
        "신경망 scale은 윈도우 encoder 안에서만 구한다",
        "전체 기간 P99/scaler는 미래 규모 정보를 과거 표본에 넣는다. metric은 원 통화로 되돌린 뒤 계산한다.",
    )
    U.verify(
        logger,
        "TFT decoder에 미래 실측 거래·미래 카드·미래 대출을 넣지 않는다",
        "known-future는 달력과 origin에서 확정된 계획값뿐이다.",
    )
    model = windows[windows["split"].isin(["train", "val", "test"])].copy()
    enc = _encoder_frame(features, model)
    enc["mid_flow"] = (enc["gross_inflow_minor"].astype(float) + enc["gross_outflow_minor"].astype(float)) / 2.0
    scales = enc.groupby(["entity_id", "origin_month_num"], as_index=False)["mid_flow"].median()
    scales["cash_scale_minor"] = np.maximum(100.0, scales["mid_flow"])
    scales = scales.drop(columns=["mid_flow"])
    enc = enc.merge(scales, on=["entity_id", "origin_month_num"], how="left")
    enc = enc.merge(model[["entity_id", "origin_month_num", "split"]], on=["entity_id", "origin_month_num"], how="left")

    def _log_nonneg(x, scale):
        return np.log1p(np.clip(x.astype(float), 0, None) / scale)

    def _log_signed(x, scale):
        x = x.astype(float)
        return np.sign(x) * np.log1p(np.abs(x) / scale)

    enc["inflow_log1p_scaled"] = _log_nonneg(enc["gross_inflow_minor"], enc["cash_scale_minor"])
    enc["outflow_log1p_scaled"] = _log_nonneg(enc["gross_outflow_minor"], enc["cash_scale_minor"])
    enc["net_log1p_scaled"] = _log_signed(enc["net_cashflow_minor"], enc["cash_scale_minor"])
    enc["ledger_log1p_scaled"] = _log_signed(enc["ledger_end_balance_minor"], enc["cash_scale_minor"])
    enc = enc.drop(columns=["mid_flow"], errors="ignore")

    static = model[XGB_KEYS + ["statement_frequency", "owner_gender", "open_month_num"]].merge(
        scales, on=["entity_id", "origin_month_num"]
    )
    known_future_cols = (
        XGB_KEYS
        + [f"expected_regular_inflow_h{h}" for h in (1, 2, 3)]
        + [f"expected_fixed_outflow_h{h}" for h in (1, 2, 3)]
        + [f"known_loan_remaining_h{h}" for h in (1, 2, 3)]
        + [f"known_month_sin_h{h}" for h in (1, 2, 3)]
        + [f"known_month_cos_h{h}" for h in (1, 2, 3)]
        + [f"known_account_age_months_h{h}" for h in (1, 2, 3)]
        + ["availability_class"]
        + Y_COLS
    )
    known = model[known_future_cols].merge(scales, on=["entity_id", "origin_month_num"])
    forbidden = {"gross_inflow_minor", "gross_outflow_minor", "net_cashflow_minor", "has_transaction"}
    if forbidden & set(known.columns):
        raise RuntimeError("observed cashflow columns leaked into known-future")

    root = C.VIEWS / "cnn_lstm"
    for split in ("train", "val", "test"):
        dest = root / split
        U.write_parquet(enc[enc["split"] == split], dest / "encoder_long.parquet")
        U.write_parquet(static[static["split"] == split], dest / "static.parquet")
        U.write_parquet(known[known["split"] == split], dest / "known_future.parquet")
        U.write_parquet(model.loc[model["split"] == split, XGB_KEYS + Y_COLS], dest / "targets.parquet")
        logger.info("VIEW cnn_lstm %s encoder_rows=%s", split, int((enc["split"] == split).sum()))

    schema = {
        "observed_cols": SEQUENCE_OBS_COLS,
        "scaled_cols": [
            "inflow_log1p_scaled",
            "outflow_log1p_scaled",
            "net_log1p_scaled",
            "ledger_log1p_scaled",
        ],
        "cash_scale": "max(1 currency unit, median_encoder((in+out)/2))",
        "forbidden_in_decoder_observed": sorted(forbidden),
        "group_key": "entity_id (not a feature)",
        "context_length": C.ENCODER_MONTHS,
        "prediction_length": C.HORIZON_MONTHS,
        "note": "deepar/tft folders are copies of cnn_lstm; column roles differ at training time only",
    }
    U.write_json(schema, root / "schema.json")
    for other in ("deepar", "tft"):
        dest = C.VIEWS / other
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(root, dest)
        logger.info("VIEW copied cnn_lstm -> %s", other)
