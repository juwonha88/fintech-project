from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd

from . import config as C
from . import util as U


def _split_label(origin_month_num: pd.Series) -> pd.Series:
    h1 = origin_month_num + 1
    h2 = origin_month_num + 2
    h3 = origin_month_num + 3
    y1 = (h1 - 1) // 12
    y2 = (h2 - 1) // 12
    y3 = (h3 - 1) // 12
    train_end = C.TRAIN_TARGET_END[0] * 12 + C.TRAIN_TARGET_END[1]
    train = h3 <= train_end
    val = (y1 == C.VAL_YEAR) & (y2 == C.VAL_YEAR) & (y3 == C.VAL_YEAR)
    test = (y1 == C.TEST_YEAR) & (y2 == C.TEST_YEAR) & (y3 == C.TEST_YEAR)
    overlap = train.astype("int8") + val.astype("int8") + test.astype("int8")
    if (overlap > 1).any():
        raise RuntimeError("split labels overlap")
    lab = pd.Series("boundary", index=origin_month_num.index, dtype="object")
    lab.loc[train] = "train"
    lab.loc[val] = "val"
    lab.loc[test] = "test"
    return lab


def build_windows(features: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    U.verify(
        logger,
        "12→3 윈도우는 개설 전/마지막 거래 후를 0으로 채우지 않는다",
        "패널에 t-11..t 와 t+1..t+3 이 실제로 있을 때만 표본이 된다. 그래서 모든 기본 표본은 진짜 12개월 history다.",
    )
    U.verify(
        logger,
        "한 표본의 3개월 label은 통째로 한 split에만 넣는다",
        "target_end<=1996-12 이 train, 1997 전체가 val, 1998 전체가 test. 연도 경계 창은 어느 쪽에도 넣지 않는다.",
    )
    panel = features.sort_values(["entity_id", "month_num"]).copy()
    last = panel.groupby("entity_id")["month_num"].transform("max")
    elig = (panel["account_age_months"] >= (C.ENCODER_MONTHS - 1)) & (
        panel["month_num"] + C.HORIZON_MONTHS <= last
    )
    origin = panel.loc[elig].copy()
    origin = origin.rename(columns={"month_num": "origin_month_num", "month": "origin_month"})
    origin["encoder_start_month_num"] = origin["origin_month_num"] - (C.ENCODER_MONTHS - 1)
    origin["encoder_end_month_num"] = origin["origin_month_num"]
    origin["target_start_month_num"] = origin["origin_month_num"] + 1
    origin["target_end_month_num"] = origin["origin_month_num"] + C.HORIZON_MONTHS
    if not (origin["encoder_end_month_num"] < origin["target_start_month_num"]).all():
        raise RuntimeError("encoder overlaps target")

    tgt_cols = ["entity_id", "month_num", "gross_inflow_minor", "gross_outflow_minor", "net_cashflow_minor"]
    tgt = panel[tgt_cols]
    win = origin.copy()
    for h in range(1, C.HORIZON_MONTHS + 1):
        t = tgt.rename(
            columns={
                "month_num": "target_month_num",
                "gross_inflow_minor": f"y_gross_inflow_h{h}",
                "gross_outflow_minor": f"y_gross_outflow_h{h}",
                "net_cashflow_minor": f"y_net_cashflow_h{h}",
            }
        )
        t["origin_month_num"] = t["target_month_num"] - h
        win = win.merge(
            t[
                [
                    "entity_id",
                    "origin_month_num",
                    f"y_gross_inflow_h{h}",
                    f"y_gross_outflow_h{h}",
                    f"y_net_cashflow_h{h}",
                ]
            ],
            on=["entity_id", "origin_month_num"],
            how="left",
        )
        if win[f"y_gross_inflow_h{h}"].isna().any():
            raise RuntimeError(f"missing target h{h}")

    for h in range(1, C.HORIZON_MONTHS + 1):
        if not (
            win[f"y_net_cashflow_h{h}"]
            == win[f"y_gross_inflow_h{h}"] - win[f"y_gross_outflow_h{h}"]
        ).all():
            raise RuntimeError(f"target identity broken at h{h}")

    win["y_inflow_3m_sum"] = win["y_gross_inflow_h1"] + win["y_gross_inflow_h2"] + win["y_gross_inflow_h3"]
    win["y_outflow_3m_sum"] = win["y_gross_outflow_h1"] + win["y_gross_outflow_h2"] + win["y_gross_outflow_h3"]
    win["y_net_3m_sum"] = win["y_net_cashflow_h1"] + win["y_net_cashflow_h2"] + win["y_net_cashflow_h3"]
    if not (win["y_net_3m_sum"] == win["y_inflow_3m_sum"] - win["y_outflow_3m_sum"]).all():
        raise RuntimeError("3m target identity broken")

    win["split"] = _split_label(win["origin_month_num"])
    train_entities = set(win.loc[win["split"] == "train", "entity_id"].unique())
    win["seen_entity_at_fit"] = win["entity_id"].isin(train_entities).astype("int8")
    cutoff = date(C.TRAIN_TARGET_END[0], C.TRAIN_TARGET_END[1], 31)
    open_dates = pd.to_datetime(win["open_date"]).dt.date
    opened_by_cutoff = np.array([d <= cutoff for d in open_dates])
    unseen = (win["split"] == "test") & (win["seen_entity_at_fit"] == 0)
    reason = np.full(len(win), "", dtype=object)
    reason[win["seen_entity_at_fit"] == 1] = "seen_entity_at_fit"
    reason[unseen & opened_by_cutoff] = "opened_by_train_cutoff_but_no_train_window"
    reason[unseen & ~opened_by_cutoff] = "opened_after_train_cutoff_but_has_full_encoder_at_test"
    win["entity_fit_slice"] = reason
    win["unseen_entity_due_to_window_eligibility"] = unseen.astype("int8")

    # origin-derived known future: copy origin recurrence / remaining loan, never target-month facts
    U.verify(
        logger,
        "decoder 계획값은 origin에서 한 번 계산한 복사만 쓴다",
        "target 달의 실제 반복입금·신규 카드·신규 대출을 넣으면 누수다.",
    )
    for h in range(1, C.HORIZON_MONTHS + 1):
        win[f"expected_regular_inflow_h{h}"] = win["regular_inflow_expected_amount_minor"]
        win[f"expected_fixed_outflow_h{h}"] = win["regular_outflow_expected_amount_minor"]
        win[f"known_loan_remaining_h{h}"] = np.where(
            win["loan_known"] == 1,
            np.maximum(win["loan_remaining_months_proxy"] - h, 0),
            0,
        )
        tgt_month_num = win["origin_month_num"] + h
        win[f"known_month_of_year_h{h}"] = ((tgt_month_num - 1) % 12) + 1
        win[f"known_month_sin_h{h}"] = np.sin(2 * np.pi * (win[f"known_month_of_year_h{h}"] - 1) / 12)
        win[f"known_month_cos_h{h}"] = np.cos(2 * np.pi * (win[f"known_month_of_year_h{h}"] - 1) / 12)
        win[f"known_account_age_months_h{h}"] = win["account_age_months"] + h
    win["availability_class"] = "origin_derived_plan"
    win["encoder_months"] = C.ENCODER_MONTHS
    win["horizon_months"] = C.HORIZON_MONTHS

    n_all = len(win)
    n_train = int((win["split"] == "train").sum())
    n_val = int((win["split"] == "val").sum())
    n_test = int((win["split"] == "test").sum())
    logger.info(
        "WINDOWS all=%s train=%s val=%s test=%s boundary=%s",
        n_all,
        n_train,
        n_val,
        n_test,
        int((win["split"] == "boundary").sum()),
    )
    if n_all != C.FIXTURES["all_12_3_windows"]:
        raise RuntimeError(f"all windows {n_all} != fixture {C.FIXTURES['all_12_3_windows']}")
    if n_train != C.FIXTURES["train_windows"] or n_val != C.FIXTURES["val_windows"] or n_test != C.FIXTURES["test_windows"]:
        raise RuntimeError(f"split counts {n_train}/{n_val}/{n_test} != fixture")

    test = win[win["split"] == "test"]
    n_seen = int((test["seen_entity_at_fit"] == 1).sum())
    n_unseen = int((test["seen_entity_at_fit"] == 0).sum())
    if n_seen != C.FIXTURES["test_seen"] or n_unseen != C.FIXTURES["test_unseen"]:
        raise RuntimeError(f"test seen/unseen {n_seen}/{n_unseen} != fixture")
    unseen_acc = test.loc[test["seen_entity_at_fit"] == 0, "entity_id"].nunique()
    opened_ok = test.loc[
        (test["seen_entity_at_fit"] == 0)
        & (test["entity_fit_slice"] == "opened_by_train_cutoff_but_no_train_window"),
        "entity_id",
    ].nunique()
    if unseen_acc != C.FIXTURES["unseen_accounts"]:
        raise RuntimeError(f"unseen accounts {unseen_acc} != fixture")
    if opened_ok != C.FIXTURES["unseen_opened_by_cutoff"]:
        raise RuntimeError(f"unseen opened-by-cutoff accounts {opened_ok} != fixture")

    for split, key in [("train", "train_age_28_39"), ("val", "val_age_28_39"), ("test", "test_age_28_39")]:
        n = int(((win["split"] == split) & (win["age_28_39"] == 1)).sum())
        if n != C.FIXTURES[key]:
            raise RuntimeError(f"{split} age 28-39 {n} != {C.FIXTURES[key]}")

    logger.info("WINDOW fixtures matched")
    return win
