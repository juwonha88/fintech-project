from __future__ import annotations

import calendar
import hashlib
import json
import logging
import shutil
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def setup_logger() -> logging.Logger:
    C.LOGS.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("berka_preprocess")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(C.LOGS / "preprocess.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def verify(logger: logging.Logger, title: str, rationale: str, ok: bool = True) -> None:
    status = "PASS" if ok else "FAIL"
    logger.info("[VERIFY:%s] %s", status, title)
    logger.info("  rationale: %s", rationale)
    if not ok:
        raise RuntimeError(f"Logical verification failed: {title}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def money_minor(series: pd.Series) -> pd.Series:
    return np.round(pd.to_numeric(series, errors="raise") * 100).astype("int64")


def parse_event_yymmdd(value) -> date:
    n = int(str(value).strip())
    yy, mm, dd = n // 10000, (n // 100) % 100, n % 100
    year = 1900 + yy
    if year < 1993 or year > 1998:
        raise ValueError(f"event year out of range: {value}")
    return date(year, mm, dd)


def parse_card_issued(value) -> date:
    raw = str(value).strip()[:6]
    return parse_event_yymmdd(raw)


def parse_birth_number(value) -> tuple[date, str]:
    s = str(value).strip().zfill(6)
    yy = int(s[:2])
    mm_raw = int(s[2:4])
    dd = int(s[4:6])
    female = mm_raw > 50
    mm = mm_raw - 50 if female else mm_raw
    birth = date(1900 + yy, mm, dd)
    return birth, ("F" if female else "M")


def completed_age(birth: date, on: date) -> int:
    age = on.year - birth.year
    if (on.month, on.day) < (birth.month, birth.day):
        age -= 1
    return age


def month_start(d: date) -> date:
    return date(d.year, d.month, 1)


def month_end(d: date) -> date:
    return date(d.year, d.month, calendar.monthrange(d.year, d.month)[1])


def month_num(d: date | pd.Timestamp) -> int:
    return int(d.year * 12 + d.month)


def month_num_to_date(n: int) -> date:
    y, m = divmod(n - 1, 12)
    return date(y, m + 1, 1)


def month_sin(month: int) -> float:
    return float(np.sin(2 * np.pi * (month - 1) / 12))


def month_cos(month: int) -> float:
    return float(np.cos(2 * np.pi * (month - 1) / 12))


def read_berka_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", quotechar='"', dtype=str, keep_default_na=False)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def copy_raw(logger: logging.Logger) -> dict:
    C.RAW.mkdir(parents=True, exist_ok=True)
    manifest = {"copied_at": datetime.now().isoformat(timespec="seconds"), "files": {}}
    for name in C.SOURCE_FILES:
        src = C.ARCHIVE / name
        dst = C.RAW / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, dst)
        digest = sha256_file(src)
        nlines = 0
        with src.open("r", encoding="utf-8", errors="replace") as f:
            nlines = sum(1 for _ in f) - 1
        manifest["files"][name] = {
            "bytes": src.stat().st_size,
            "sha256": digest,
            "data_rows_approx": nlines,
        }
        logger.info("RAW copied %s sha256=%s rows~%s", name, digest[:12], nlines)
    write_json(manifest, C.DATA / "raw_manifest.json")
    return manifest
