from pathlib import Path

ROOT = Path(r"C:\Users\juwon\Downloads\FINTECH")
ARCHIVE = ROOT / "archive"
DATA = ROOT / "data"
RAW = DATA / "raw" / "berka"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
VIEWS = DATA / "views"
WORK = DATA / "work"
LOGS = ROOT / "logs"

SOURCE_FILES = [
    "account.csv",
    "client.csv",
    "disp.csv",
    "trans.csv",
    "loan.csv",
    "card.csv",
    "order.csv",
    "district.csv",
]

ENCODER_MONTHS = 12
HORIZON_MONTHS = 3
RECURRENCE_LOOKBACK = 6
RECURRENCE_CONFIG_VERSION = "recurrence_v1"

# Hard flag (frozen config; not a natural constant)
RECURRENCE_MIN_ACTIVE = 4
RECURRENCE_MAX_ROBUST_CV = 0.25
RECURRENCE_MAX_DAY_MAD = 5.0
RECURRENCE_MIN_SCORE = 0.70
RECURRENCE_CV_SCALE = 0.30
RECURRENCE_DAY_SCALE = 7.0
RECURRENCE_W_COVERAGE = 0.45
RECURRENCE_W_AMOUNT = 0.35
RECURRENCE_W_DAY = 0.20
ROBUST_CV_FACTOR = 1.4826

TRAIN_TARGET_END = (1996, 12)
VAL_YEAR = 1997
TEST_YEAR = 1998

CATEGORIES = [
    "CREDIT_PENSION",
    "CREDIT_INTEREST",
    "CREDIT_TRANSFER",
    "CREDIT_CASH_DEPOSIT",
    "CREDIT_OTHER",
    "DEBIT_HOUSEHOLD_SIPO",
    "DEBIT_LOAN_REPAYMENT",
    "DEBIT_INSURANCE",
    "DEBIT_BANK_FEE",
    "DEBIT_PENALTY_INTEREST",
    "DEBIT_CARD_CASH",
    "DEBIT_CASH_WITHDRAWAL",
    "DEBIT_TRANSFER",
    "DEBIT_OTHER",
]

INFLOW_CATEGORIES = [c for c in CATEGORIES if c.startswith("CREDIT_")]
OUTFLOW_CATEGORIES = [c for c in CATEGORIES if c.startswith("DEBIT_")]

EXPLICIT_INFLOW_STREAMS = ["CREDIT_PENSION"]
EXPLICIT_OUTFLOW_STREAMS = [
    "DEBIT_HOUSEHOLD_SIPO",
    "DEBIT_LOAN_REPAYMENT",
    "DEBIT_INSURANCE",
]
CONTRACTUAL_CATS = [
    "DEBIT_HOUSEHOLD_SIPO",
    "DEBIT_LOAN_REPAYMENT",
    "DEBIT_INSURANCE",
    "DEBIT_BANK_FEE",
]

FREQ_MAP = {
    "POPLATEK MESICNE": "MONTHLY",
    "POPLATEK TYDNE": "WEEKLY",
    "POPLATEK PO OBRATU": "AFTER_TRANSACTION",
}

FIXTURES = {
    "account": 4500,
    "client": 5369,
    "disp": 5369,
    "trans": 1056320,
    "loan": 682,
    "card": 892,
    "order": 6471,
    "district": 77,
    "owner": 4500,
    "disponent": 869,
    "panel": 185326,
    "observed_months": 185057,
    "gap_months": 269,
    "train_windows": 42529,
    "val_windows": 28419,
    "test_windows": 39967,
    "all_12_3_windows": 122398,
    "train_age_28_39": 9154,
    "val_age_28_39": 6273,
    "test_age_28_39": 8739,
    "test_seen": 21149,
    "test_unseen": 18818,
    "unseen_accounts": 2243,
    "unseen_opened_by_cutoff": 1474,
    "zero_amount": 14,
    "neg_balance_tx": 2999,
}
