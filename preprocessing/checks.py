from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C


def extra_bronze_checks(bronze: dict[str, pd.DataFrame], logger: logging.Logger) -> None:
    trans = bronze["trans"]
    loan = bronze["loan"]
    n_zero = int((trans["amount_minor"] == 0).sum())
    n_neg_bal = int((trans["balance_after_minor"] < 0).sum())
    if n_zero != C.FIXTURES["zero_amount"]:
        raise RuntimeError(f"zero amount {n_zero} != {C.FIXTURES['zero_amount']}")
    if n_neg_bal != C.FIXTURES["neg_balance_tx"]:
        raise RuntimeError(f"neg balance tx {n_neg_bal} != {C.FIXTURES['neg_balance_tx']}")
    # loan identity: amount = duration * monthly payment (Berka)
    ident = loan["amount_minor"] == loan["duration"] * loan["payment_minor"]
    if not ident.all():
        raise RuntimeError(f"loan amount != duration*payment for {int((~ident).sum())} rows")
    logger.info("extra bronze checks passed zero=%s neg_bal=%s loan_ident=682", n_zero, n_neg_bal)


def naive_sanity(naive: pd.DataFrame, logger: logging.Logger) -> dict:
    """Report MAE in major currency units (koruna), not a model selection step."""
    out = {}
    val = naive[naive["split"] == "val"]
    for split, df in [("val", val), ("test", naive[naive["split"] == "test"])]:
        rec = {}
        for h in (1, 2, 3):
            rec[f"inflow_h{h}_last_mae_kc"] = float(
                np.mean(np.abs(df[f"y_gross_inflow_h{h}"] - df[f"naive_inflow_h{h}_last"])) / 100.0
            )
            rec[f"outflow_h{h}_last_mae_kc"] = float(
                np.mean(np.abs(df[f"y_gross_outflow_h{h}"] - df[f"naive_outflow_h{h}_last"])) / 100.0
            )
            rec[f"inflow_h{h}_seasonal_mae_kc"] = float(
                np.mean(np.abs(df[f"y_gross_inflow_h{h}"] - df[f"naive_inflow_seasonal_h{h}"])) / 100.0
            )
            rec[f"inflow_h{h}_mean12_mae_kc"] = float(
                np.mean(np.abs(df[f"y_gross_inflow_h{h}"] - df[f"naive_inflow_mean12"])) / 100.0
            )
        rec["inflow_3m_last_mae_kc"] = float(
            np.mean(
                np.abs(
                    df["y_inflow_3m_sum"]
                    - (df["naive_inflow_last"] * 3)
                )
            )
            / 100.0
        )
        out[split] = rec
        logger.info("NAIVE %s inflow_h1 last MAE=%.1f Kc seasonal=%.1f mean12=%.1f",
                    split, rec["inflow_h1_last_mae_kc"], rec["inflow_h1_seasonal_mae_kc"], rec["inflow_h1_mean12_mae_kc"])
    return out
