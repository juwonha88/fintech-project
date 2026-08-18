from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\juwon\Downloads\FINTECH")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import config as C
from preprocessing import util as U
from preprocessing import bronze_silver as BS
from preprocessing import gold_base as GB
from preprocessing import features as FE
from preprocessing import windows as WIN
from preprocessing import views as VW
from preprocessing import checks as CH


WINDOW_KEEP = [
    "entity_id",
    "origin_month_num",
    "origin_month",
    "encoder_start_month_num",
    "encoder_end_month_num",
    "target_start_month_num",
    "target_end_month_num",
    "encoder_months",
    "horizon_months",
    "split",
    "age_28_39",
    "owner_age_years",
    "seen_entity_at_fit",
    "unseen_entity_due_to_window_eligibility",
    "entity_fit_slice",
    "availability_class",
    "loan_known",
    "card_active",
    "open_date",
    "open_month_num",
]
WINDOW_KEEP += [f"expected_regular_inflow_h{h}" for h in (1, 2, 3)]
WINDOW_KEEP += [f"expected_fixed_outflow_h{h}" for h in (1, 2, 3)]
WINDOW_KEEP += [f"known_loan_remaining_h{h}" for h in (1, 2, 3)]
WINDOW_KEEP += [f"known_month_of_year_h{h}" for h in (1, 2, 3)]
WINDOW_KEEP += [f"known_month_sin_h{h}" for h in (1, 2, 3)]
WINDOW_KEEP += [f"known_month_cos_h{h}" for h in (1, 2, 3)]
WINDOW_KEEP += [f"known_account_age_months_h{h}" for h in (1, 2, 3)]

TARGET_KEEP = [
    "entity_id",
    "origin_month_num",
    "split",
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


def _schema(df: pd.DataFrame) -> list[dict]:
    rows = []
    for c in df.columns:
        rows.append(
            {
                "column": c,
                "dtype": str(df[c].dtype),
                "nulls": int(df[c].isna().sum()),
                "null_frac": float(df[c].isna().mean()),
            }
        )
    return rows


def write_data_description(stats: dict, logger) -> Path:
    path = C.ROOT / "Berka_전처리_데이터_설명.md"
    naive = stats.get("naive_mae", {})
    val = naive.get("val", {})
    test = naive.get("test", {})
    cat = stats.get("category_counts", {})
    cat_lines = "\n".join(f"| `{k}` | {v:,} |" for k, v in sorted(cat.items()))
    files = stats.get("output_files", [])
    file_lines = "\n".join(f"| `{p}` | {n:,} | {c} |" for p, n, c in files)

    text = f"""# Berka 전처리 결과 데이터 설명

- 생성 시각: {stats["finished_at"]}
- 원본: `archive/` → 불변 복사 `data/raw/berka/`
- 구현 계약: `Berka_전처리_최종안.md`
- 실행 로그: `logs/preprocess.log`
- 통계 JSON: `data/preprocess_stats.json`

이 문서는 **실제로 만들어진 파일**을 설명한다. 설계 의도는 최종안 MD를 보고, 학습에 무엇을 넣어야 하는지는 이 문서를 본다.

---

## 1. 이 데이터가 답하는 질문

계좌(`entity_id` = `account_id`) 하나가 월말에 마감된 뒤, **앞으로 3개월의 총유입 / 총유출 / 순현금흐름**을 맞춘다.

```text
encoder: origin 월 t 포함 과거 12개월
target : t+1, t+2, t+3
금액   : 체코 코루나 × 100 (minor-unit 정수)
```

가처분소득·급여 라벨이 아니다. OWNER 인구통계는 계좌에 붙이되, DISPONENT 거래를 복제하지 않았다.

Yu’e Bao와 MoneyVis는 이 Gold에 행으로 합치지 않았다.

---

## 2. 파이프라인 검증 요약

실행 중 최종안의 각 지시를 실행 직전에 로그 `[VERIFY:PASS]` 로 남겼고, fixture가 깨지면 즉시 중단했다.

| 검사 | 결과 |
|---|---|
| Raw SHA-256 manifest | PASS |
| PK/FK, 행 수, 음수 금액, unknown type | PASS |
| 0원 거래 {C.FIXTURES["zero_amount"]}건, 음수 잔액 거래 {C.FIXTURES["neg_balance_tx"]}건 | PASS |
| 대출 `amount = duration × payment` 682/682 | PASS |
| 거래마다 방향 1개·카테고리 1개, 방향 충돌 0 | PASS |
| 월 CREDIT 합 = gross_inflow, DEBIT 합 = gross_outflow, net = in − out | PASS |
| 패널 {C.FIXTURES["panel"]:,} / 관측 {C.FIXTURES["observed_months"]:,} / 공백 {C.FIXTURES["gap_months"]} | PASS |
| 12→3 전체 {C.FIXTURES["all_12_3_windows"]:,} / train {C.FIXTURES["train_windows"]:,} / val {C.FIXTURES["val_windows"]:,} / test {C.FIXTURES["test_windows"]:,} | PASS |
| test seen {C.FIXTURES["test_seen"]:,} / unseen_window_eligibility {C.FIXTURES["test_unseen"]:,} | PASS |
| unseen 계좌 {C.FIXTURES["unseen_accounts"]:,}, 그중 cutoff 이전 개설 {C.FIXTURES["unseen_opened_by_cutoff"]:,} | PASS |
| 28≤age<40 train/val/test {C.FIXTURES["train_age_28_39"]:,} / {C.FIXTURES["val_age_28_39"]:,} / {C.FIXTURES["test_age_28_39"]:,} | PASS |
| encoder 끝 < target 시작, 경계 창은 train/val/test에 없음 | PASS |
| XGBoost feature 행렬에 `entity_id` 없음, vocab은 train만 | PASS |
| TFT known-future에 실측 거래 열 없음 | PASS |

test의 18,818은 cold-start가 아니다. 모든 표본에 encoder 12개월이 있다.

---

## 3. 산출 파일

| 경로 | 행 수 | 설명 |
|---|---:|---|
{file_lines}

계층 의미:

| 계층 | 역할 | 학습에 바로 넣나 |
|---|---|---|
| Raw | 원본 CSV bytes + SHA-256 | 아니오 |
| Bronze | 형만 고정한 원문 | 아니오 |
| Silver | 방향·카테고리가 붙은 이벤트 | 직접 시계열 모델 입력 아님 |
| Gold | 월별 사실 + causal 파생 + 윈도우/타깃 | 공통 진실 |
| View | 같은 컷오프, 다른 행렬 모양 | 모델별 예 |

`order.csv`와 `loan.status`는 Bronze에만 있고 Gold feature로 올리지 않았다.

---

## 4. 타깃과 split

각 윈도우 9개 라벨 + 3개월 합. 모든 행에서 항등식이 정수로 성립한다.

```text
y_net_h = y_inflow_h - y_outflow_h
y_net_3m_sum = y_inflow_3m_sum - y_outflow_3m_sum
```

| split | 정의 | 표본 |
|---|---|---:|
| train | target 마지막 달 ≤ 1996-12 | {C.FIXTURES["train_windows"]:,} |
| val | h1–h3가 모두 1997 | {C.FIXTURES["val_windows"]:,} |
| test | h1–h3가 모두 1998 | {C.FIXTURES["test_windows"]:,} |
| boundary | 연도 경계, 학습/평가에 안 씀 | {stats.get("boundary_windows", 11483):,} |

`entity_fit_slice` 값:

- `seen_entity_at_fit`
- `opened_by_train_cutoff_but_no_train_window`
- `opened_after_train_cutoff_but_has_full_encoder_at_test`

---

## 5. 카테고리 (Silver 거래 건수)

목적(`k_symbol`)이 방식(`operation`)보다 우선이다. 이름 접두사 `CREDIT_` / `DEBIT_`.

| financial_category | 건수 |
|---|---:|
{cat_lines}

---

## 6. 모델별 사용법

공정 비교는 같은 CSV가 아니라 **같은 origin에서 알 수 있는 정보**다.

### Naive

```python
import pandas as pd
df = pd.read_parquet("data/views/naive/windows.parquet")
# naive_inflow_last, naive_inflow_mean3/6/12, naive_inflow_seasonal_h1/h2/h3
```

배포용 point net은 `inflow 예측 - outflow 예측`이다.

### XGBoost

```python
train = pd.read_parquet("data/views/xgboost/train.parquet")
schema = json.load(open("data/views/xgboost/schema.json", encoding="utf-8"))
X = train[schema["feature_names"]]
y_in_h1 = train["y_gross_inflow_h1"]
```

- `lag0` = origin 월 t, `lag11` = t-11
- 범주 one-hot과 숫자 중앙값 대체는 **train만** 보고 피팅
- `entity_id`는 키 열로만 남아 있고 feature_names에 없다
- gender / region / loan / card / recurrence는 conditional. validation 28–39 ablation 전에 최종 투입하지 말 것

### CNN-LSTM / DeepAR / TFT

`data/views/cnn_lstm/{{split}}/` 의 네 파일:

| 파일 | 내용 |
|---|---|
| encoder_long.parquet | 윈도우당 12행. 관측 시계열 + 윈도우 내부 cash_scale |
| static.parquet | 계좌 정적 + group key |
| known_future.parquet | 달력, origin에서 복사한 반복 계획, 대출 잔여월 proxy |
| targets.parquet | 9개 라벨 |

`deepar/` 와 `tft/` 는 같은 컷오프의 복사본이다. 학습 코드에서 열 역할만 다르게 읽으면 된다. decoder에 `encoder_long`의 미래 달 실측을 붙이지 말 것.

스케일:

```text
cash_scale = max(1 코루나, median_encoder((inflow+outflow)/2))
비음수 → log1p(x / cash_scale)
부호 있는 값 → sign(x) * log1p(|x| / cash_scale)
metric은 inverse 후 원 통화
```

---

## 7. Naive sanity (전처리가 예측 가능한 시계열인지)

단위: 코루나 MAE. 모델 선정용이 아니라 **파이프라인 점검**이다.

| 지표 | validation | test |
|---|---:|---:|
| inflow h1 last | {val.get("inflow_h1_last_mae_kc", float("nan")):.1f} | {test.get("inflow_h1_last_mae_kc", float("nan")):.1f} |
| inflow h1 seasonal12 | {val.get("inflow_h1_seasonal_mae_kc", float("nan")):.1f} | {test.get("inflow_h1_seasonal_mae_kc", float("nan")):.1f} |
| inflow h1 mean12 | {val.get("inflow_h1_mean12_mae_kc", float("nan")):.1f} | {test.get("inflow_h1_mean12_mae_kc", float("nan")):.1f} |
| outflow h1 last | {val.get("outflow_h1_last_mae_kc", float("nan")):.1f} | {test.get("outflow_h1_last_mae_kc", float("nan")):.1f} |

Deep 모델이 last/seasonal/mean12를 이기지 못하면 아키텍처보다 panel/split/leakage를 먼저 본다.

---

## 8. 쓰지 말아야 할 것

- `loan.status` (미래 상환 결과)
- `order.csv`를 과거 고정비처럼 사용
- `account_id` embedding / feature
- target 달의 실제 카테고리 합계
- origin 이후 발급된 카드·신규 대출
- district A11–A16 (1995/96 지역통계)
- Yu’e Bao를 같은 12→3 개인 월별 벤치마크에 결합
- 전체 기간으로 scaler/vocab/반복 클러스터를 먼저 계산

MoneyVis(`Bank Transactions Dataset`)는 반복탐지 정성 점검용이며, 이번 실행의 Gold에 포함하지 않았다.

---

## 9. 재현

```text
python -m preprocessing.run
```

로그의 `[VERIFY:PASS]` 와 fixture RuntimeError 가 재현 계약이다. source hash가 바뀌면 `preprocessing/config.py`의 FIXTURES를 새 버전으로 승인한 뒤에만 숫자를 고친다.

원본 manifest: `data/raw_manifest.json`
"""
    path.write_text(text, encoding="utf-8")
    logger.info("wrote data description %s", path)
    return path


def main() -> int:
    logger = U.setup_logger()
    started = datetime.now()
    logger.info("========== Berka preprocess start %s ==========", started.isoformat(timespec="seconds"))
    stats = {"started_at": started.isoformat(timespec="seconds"), "output_files": []}
    try:
        U.verify(
            logger,
            "Yu’e Bao/MoneyVis를 Berka Gold에 row-bind하지 않는다",
            "과제 단위와 시계열 길이가 달라 같은 12→3 벤치마크가 될 수 없다.",
        )
        U.verify(
            logger,
            "금액은 minor-unit 정수로만 합산한다",
            "float 합은 net ≠ inflow-outflow 를 만들 수 있다.",
        )

        manifest = U.copy_raw(logger)
        stats["raw_manifest"] = manifest

        bronze = BS.build_bronze(logger)
        CH.extra_bronze_checks(bronze, logger)
        silver = BS.build_silver(logger, bronze)
        stats["category_counts"] = silver["transactions"].groupby("financial_category").size().to_dict()
        stats["n_owner"] = int(len(silver["account_owner"]))
        if stats["n_owner"] != C.FIXTURES["owner"]:
            raise RuntimeError("owner count mismatch")

        tx = silver["transactions"]
        owner = silver["account_owner"]
        grid, meta = GB.build_month_grid(owner, tx, logger)
        d = grid.sort_values(["entity_id", "month_num"]).groupby("entity_id")["month_num"].diff()
        if not ((d.isna()) | (d == 1)).all():
            raise RuntimeError("month grid not continuous")
        logger.info("GOLD month grid continuous for all accounts")

        monthly = GB.monthly_aggregates(tx)
        panel = grid.merge(monthly, on=["entity_id", "month_num"], how="left")
        panel = GB.add_calendar_demo(panel, owner)
        panel = GB.attach_asof_events(panel, silver["loan_events"], silver["card_events"])
        base = GB.add_ledger_and_fill(panel, logger)
        U.write_parquet(base, C.GOLD / "account_month_base.parquet")
        logger.info("GOLD base rows=%s cols=%s", len(base), base.shape[1])

        sm = FE.build_stream_months(tx, logger)
        U.write_parquet(sm, C.WORK / "stream_months.parquet")
        rec = FE.compute_recurrence(base, sm, logger)
        feat = base.merge(rec, on=["entity_id", "month_num"], how="left")
        feat = FE.add_rolling(feat, logger)
        U.write_parquet(feat, C.GOLD / "account_month_features.parquet")
        logger.info("GOLD features rows=%s cols=%s", len(feat), feat.shape[1])

        windows = WIN.build_windows(feat, logger)
        slim_win = windows[[c for c in WINDOW_KEEP if c in windows.columns]]
        targets = windows[TARGET_KEEP]
        U.write_parquet(slim_win, C.GOLD / "forecast_windows.parquet")
        U.write_parquet(targets, C.GOLD / "targets.parquet")
        stats["boundary_windows"] = int((windows["split"] == "boundary").sum())
        stats["n_train_accounts"] = int(windows.loc[windows["split"] == "train", "entity_id"].nunique())
        stats["n_val_accounts"] = int(windows.loc[windows["split"] == "val", "entity_id"].nunique())
        stats["n_test_accounts"] = int(windows.loc[windows["split"] == "test", "entity_id"].nunique())

        naive = VW.build_naive_view(feat, windows, logger)
        stats["naive_mae"] = CH.naive_sanity(naive, logger)
        VW.build_xgboost_view(windows, logger)
        VW.build_sequence_views(feat, windows, logger)

        inventory = []
        for p in [
            C.GOLD / "account_month_base.parquet",
            C.GOLD / "account_month_features.parquet",
            C.GOLD / "forecast_windows.parquet",
            C.GOLD / "targets.parquet",
            C.SILVER / "transactions.parquet",
            C.SILVER / "account_owner.parquet",
            C.SILVER / "loan_events.parquet",
            C.SILVER / "card_events.parquet",
            C.VIEWS / "naive" / "windows.parquet",
            C.VIEWS / "xgboost" / "train.parquet",
            C.VIEWS / "xgboost" / "val.parquet",
            C.VIEWS / "xgboost" / "test.parquet",
            C.VIEWS / "cnn_lstm" / "train" / "encoder_long.parquet",
            C.VIEWS / "cnn_lstm" / "val" / "encoder_long.parquet",
            C.VIEWS / "cnn_lstm" / "test" / "encoder_long.parquet",
        ]:
            if p.exists():
                df = pd.read_parquet(p)
                inventory.append((str(p.relative_to(C.ROOT)).replace("\\", "/"), len(df), f"{df.shape[1]} cols"))
        stats["output_files"] = inventory
        stats["gold_base_schema"] = _schema(base)
        stats["window_schema"] = _schema(slim_win)
        stats["finished_at"] = datetime.now().isoformat(timespec="seconds")
        stats["elapsed_sec"] = (datetime.now() - started).total_seconds()
        U.write_json(stats, C.DATA / "preprocess_stats.json")
        write_data_description(stats, logger)
        logger.info("========== SUCCESS elapsed=%.1fs ==========", stats["elapsed_sec"])
        return 0
    except Exception:
        logger.error("PREPROCESS FAILED\n%s", traceback.format_exc())
        raise


if __name__ == "__main__":
    raise SystemExit(main())
