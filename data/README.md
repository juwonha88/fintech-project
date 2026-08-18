# Berka 전처리 데이터

이 폴더는 체코 PKDD’99 은행 데이터(Berka, 1993–1998)를 **계좌 월별 현금흐름 예측**용으로 만든 결과다. 코드를 재현하려면 형제 폴더 [`../preprocessing`](../preprocessing/README.md)에서 `python -m preprocessing.run`을 실행한다.

처음 보는 사람은 이 순서만 보면 된다.

1. [무엇을 맞추는가](#무엇을-맞추는가)
2. [모델은 어느 파일을 읽나](#모델은-어느-파일을-읽나)
3. [공통 약속](#공통-약속)
4. [파이프라인](#파이프라인)
5. [범주 값 사전](#범주-값-사전)
6. [파일별 컬럼](#파일별-컬럼)
7. [학습에 넣지 않는 것](#학습에-넣지-않는-것)

---

## 무엇을 맞추는가

한 표본은 계좌 하나 × origin 월 `t` 하나다. `t`월이 **이미 끝난 뒤** 배치로 돌아간다고 가정한다.

| | 구간 | 의미 |
|---|---|---|
| encoder | `t-11` … `t` (12개월) | 그 시점에 알 수 있는 과거 |
| target | `t+1`, `t+2`, `t+3` | 맞춰야 하는 미래 |

타깃 3종 × 3개월 = 9개 라벨.

- `y_gross_inflow_h*` : 그 달 계좌 **총유입**
- `y_gross_outflow_h*` : 그 달 계좌 **총유출**
- `y_net_cashflow_h*` : 총유입 − 총유출

가처분소득, 월급, 카드 소비액이 아니다. Berka는 한 은행 계좌 장부만 보여 준다. 배포용 점예측 순액은 `유입̂ − 유출̂`로 맞춘다. 세 값을 독립 회귀하면 항등식이 깨질 수 있다.

`entity_id`는 `account_id`다. 거래가 계좌에 붙고, 각 계좌 OWNER는 1명이다. DISPONENT(공동 권한자) 거래를 복제하지 않는다. 같은 돈을 두 번 세게 되고, 가족 등록 시점도 없다.

---

## 모델은 어느 파일을 읽나

**공통 진실은 `gold/`**, **학습 루프가 여는 파일은 `views/`** 다. Bronze/Silver는 재료와 감사 층이다.

| 모델 | 읽을 경로 | 한 행의 의미 |
|---|---|---|
| Naive | `views/naive/windows.parquet` | 창 1개. encoder로 만든 바닥 예측 + 정답 |
| XGBoost | `views/xgboost/{train,val,test}.parquet` | 창 1개. lag/rolling을 펼친 표. 열 목록은 `schema.json`의 `feature_names` |
| CNN-LSTM / DeepAR / TFT | `views/cnn_lstm/{train,val,test}/` | 창마다 encoder 12행 + static 1행 + known-future 1행 + targets. `deepar/`, `tft/`는 같은 컷오프 복사 |

XGBoost 행렬에 `entity_id`는 키로만 있고 feature가 아니다. 시퀀스 모델도 `entity_id`는 시계열을 묶는 키이지 임베딩 입력이 아니다.

시간 split (라벨 3개월이 통째로 한쪽에만 들어감):

| `split` | 정의 | 표본 | 계좌 |
|---|---|---:|---:|
| `train` | target 마지막 달 ≤ 1996-12 | 42,529 | 2,124 |
| `val` | h1–h3가 모두 1997 | 28,419 | 3,367 |
| `test` | h1–h3가 모두 1998 | 39,967 | 4,361 |
| `boundary` | 연도 경계. 학습/평가 제외 | 11,483 | — |

test의 18,818은 cold-start가 아니다. 모든 창에 encoder 12개월이 있다. 뜻은 “학습 창에 그 계좌가 없었다”이다. 컬럼 `entity_fit_slice`를 본다.

---

## 공통 약속

**금액.** 이름에 `_minor`가 있으면 코루나 × 100을 반올림한 정수다. 1,000 Kc → `100000`. float 합산으로 `net ≠ inflow - outflow`가 되는 일을 막기 위함이다. 사람이 읽는 코루나로 보려면 `/ 100`.

**달 번호.** `month_num = year * 12 + month`. 1993-01 = 23917. 달끼리 더하고 빼기용이다. `month`는 그 달 1일.

**lag 이름.** `inflow_lag0` = origin 월 `t`의 유입. `inflow_lag11` = `t-11`. lag1이 현재가 아니다.

**결측 vs 0.** 0은 “관측했고 값이 없음”(거래 0건, 반복 미검출). null은 “아직 계산 불가”(개설 직후 6개월 창이 안 참, 분모 0). 분모가 없으면 값 열은 null이고 `*_denom_missing=1`.

**정보 컷오프.** 어떤 feature의 원천 시각도 origin 월 말일을 넘지 않는다. target 달의 실제 거래·카테고리·신규 카드·신규 대출을 입력에 넣지 않는다.

---

## 파이프라인

단일 `preprocessing.py`는 없다. 진입점은 `python -m preprocessing.run`.

```text
archive CSV 8개
  └ util.copy_raw
      → data/raw/berka/*.csv + raw_manifest.json
  └ bronze_silver.build_bronze
      → data/bronze/*.parquet          # 형만 고정. 원문 코드 보존
  └ bronze_silver.build_silver
      → data/silver/transactions.parquet
      → data/silver/account_owner.parquet
      → data/silver/loan_events.parquet
      → data/silver/card_events.parquet
  └ gold_base (격자 + 월합계 + as-of + 원장)
      → data/gold/account_month_base.parquet
  └ features (인과 6m 반복 + rolling + lag)
      → data/gold/account_month_features.parquet
      → data/work/stream_months.parquet   # 중간
  └ windows.build_windows
      → data/gold/forecast_windows.parquet
      → data/gold/targets.parquet
  └ views
      → data/views/naive|xgboost|cnn_lstm|deepar|tft
```

| 원본 CSV | 최종으로 남는 경로 |
|---|---|
| `trans.csv` | Silver 거래 → Gold 월 합계·반복·타깃 |
| `account.csv` | Silver OWNER (개설일, 명세서 주기, 지점) |
| `client.csv` | Silver OWNER (생일, 성별, 거주지) |
| `disp.csv` | OWNER 1명 연결, 카드→계좌. DISPONENT 시계열 복제 없음 |
| `loan.csv` | Silver 대출 이벤트 → Gold as-of. **status는 제외** |
| `card.csv` | Silver 카드 이벤트 → Gold as-of |
| `district.csv` | 권역 이름 A3만 OWNER에 붙임. A11–A16 경제수치는 버림 |
| `order.csv` | **Bronze에서 종료.** 시작일이 없어 과거 고정비로 쓰면 누수 |

논리 요약.

- 거래마다 방향 1개, 카테고리 1개. 목적(`k_symbol`)이 방식(`operation`)보다 우선. 같은 돈을 SIPO와 이체에 이중 집계하지 않기 위함이다.
- 월 격자는 개설월~마지막 거래월만. 개설 전/데이터 종료 후를 0으로 채우지 않는다. 공백월 269행은 간격 유지를 위해 남기고 `has_transaction=0`.
- 월말 잔액은 파일 마지막 거래 잔액이 아니라 **개설 0에서 net 누적**. 같은 날 거래 순서가 없어 파일 순서 잔액 연쇄가 자주 깨진다.
- 반복탐지는 각 월말의 과거 6개월만. 전체 기간 클러스터를 과거에 붙이지 않는다. 급여라고 이름 붙이지 않는다.
- 12→3 창은 패널에 열두 달+세 달이 **실제로 있을 때만**. 그래서 모든 학습 표본에 진짜 12개월 이력이 있다.

---

## 범주 값 사전

컬럼을 읽기 전에 이 표를 본다. 모델 one-hot은 **train 어휘만** 보고 만들고, 없는 값은 `UNK`다.

### `direction`

| 값 | 정의 | 원천 |
|---|---|---|
| `INFLOW` | 계좌로 들어온 돈 | `trans.type == PRIJEM` |
| `OUTFLOW` | 계좌에서 나간 돈 | `VYDAJ` 또는 `VYBER` |

### `financial_category`

거래 1건에 값 1개. 낮은 우선순위부터 덮어쓴다: 방향 기본값 → operation → **k_symbol이 최종**.

| 값 | 의미 | 원천 | 이번 파일 건수 |
|---|---|---|---:|
| `CREDIT_PENSION` | 연금 입금. 급여가 아님 | 유입 + `k_symbol=DUCHOD` | 30,338 |
| `CREDIT_INTEREST` | 수신이자. 거의 매달 소액. 반복입금 추정에서 **제외** | 유입 + `UROK` | 183,114 |
| `CREDIT_TRANSFER` | 다른 계좌에서 온 이체 | 유입 + `operation=PREVOD Z UCTU` (목적이 이자를/연금을 덮지 않은 경우) | 34,888 |
| `CREDIT_CASH_DEPOSIT` | 현금 입금 | 유입 + `VKLAD` | 156,743 |
| `CREDIT_OTHER` | 위가 아닌 유입 | 기본값 | **0** |
| `DEBIT_HOUSEHOLD_SIPO` | 체코 가계 자동이체(공과금·집세 등이 묶일 수 있음). 집세만은 아님 | 유출 + `SIPO` | 118,065 |
| `DEBIT_LOAN_REPAYMENT` | 대출 상환 | 유출 + `UVER` | 13,580 |
| `DEBIT_INSURANCE` | 보험료 | 유출 + `POJISTNE` | 18,500 |
| `DEBIT_BANK_FEE` | 은행 수수료 | 유출 + `SLUZBY` | 155,832 |
| `DEBIT_PENALTY_INTEREST` | 연체/패널티 이자 | 유출 + `SANKC. UROK` | 1,577 |
| `DEBIT_CARD_CASH` | 카드로 현금 인출 | 유출 + `VYBER KARTOU` | 8,036 |
| `DEBIT_CASH_WITHDRAWAL` | 창구/ATM 현금 인출. 가맹점 소비 전체가 아님 | 유출 + `VYBER` | 274,675 |
| `DEBIT_TRANSFER` | 다른 계좌로 보낸 이체 (SIPO/UVER/보험이 아닌 것) | 유출 + `PREVOD NA UCET` | 60,972 |
| `DEBIT_OTHER` | 위가 아닌 유출 | 기본값 | **0** |

Gold 열 `cat_<이름소문자>_amount_minor` / `_count`는 이 14칸을 월 합계한 것이다. CREDIT 합 = 그 달 `gross_inflow_minor`, DEBIT 합 = `gross_outflow_minor`.

### `operation_norm` / `purpose_norm`

방식과 목적을 **따로** 남겨 둔 감사 열이다. 금액 feature로 둘 다 쓰면 이중 집계다. 학습 기본 입력은 `financial_category` 쪽이다.

| `operation_norm` | 원문 `operation` |
|---|---|
| `CASH_DEPOSIT` | `VKLAD` |
| `INCOMING_BANK_TRANSFER` | `PREVOD Z UCTU` |
| `OUTGOING_BANK_TRANSFER` | `PREVOD NA UCET` |
| `CASH_WITHDRAWAL` | `VYBER` |
| `CARD_WITHDRAWAL` | `VYBER KARTOU` |
| `NOT_RECORDED` | 빈 값 |

| `purpose_norm` | 원문 `k_symbol` |
|---|---|
| `PENSION` | `DUCHOD` |
| `INTEREST_CREDIT` | `UROK` |
| `HOUSEHOLD_SIPO` | `SIPO` |
| `LOAN_REPAYMENT` | `UVER` |
| `INSURANCE` | `POJISTNE` |
| `STATEMENT_FEE` | `SLUZBY` |
| `PENALTY_INTEREST` | `SANKC. UROK` |
| `NOT_RECORDED` | 빈 값 |

### `statement_frequency`

계좌 명세서 주기. **순서가 있는 숫자가 아니다.** 0/1/2로 넣지 않는다.

| 값 | 원문 | 의미 |
|---|---|---|
| `MONTHLY` | `POPLATEK MESICNE` | 월별 명세서 |
| `WEEKLY` | `POPLATEK TYDNE` | 주별 명세서 |
| `AFTER_TRANSACTION` | `POPLATEK PO OBRATU` | 거래 후 명세서 |
| `UNK` | (뷰 one-hot) | train에 없던 값 |

### `owner_gender`

출생번호 월+50이면 여성. 서비스 필수 변수가 아니라 **conditional**(28–39 validation ablation 후 투입).

| 값 | 의미 |
|---|---|
| `F` | 여성 |
| `M` | 남성 |
| `UNK` | 뷰에서 train 밖 값 |

### `card_type`

| 값 | 의미 |
|---|---|
| `NONE` | 그 달 말 기준 아직 발급되지 않음 (Gold as-of) |
| `classic` | 일반 카드 |
| `gold` | 골드 |
| `junior` | 주니어 |
| `UNK` | 뷰 one-hot |

발급일 이후의 달에만 classic/gold/junior가 된다. origin 이후 발급분은 그 창이 모른다.

### `disp_type` (카드 이벤트)

| 값 | 의미 |
|---|---|
| `OWNER` | 계좌 소유자 권한에 발급 |
| `DISPONENT` | 공동 권한자에 발급. 거래 시계열로 복제하지 않음 |

### `split`

| 값 | 의미 |
|---|---|
| `train` | 맞춰야 할 3개월이 1996-12 이전에서 끝남. 가중치 fit |
| `val` | 맞춰야 할 3개월이 전부 1997 |
| `test` | 맞춰야 할 3개월이 전부 1998 |
| `boundary` | 1996/97 또는 1997/98에 걸쳐 있음. **쓰지 않음** |

### `entity_fit_slice`

frozen train(1996까지) 기준. test 18,818을 cold-start라고 쓰지 말 것.

| 값 | 의미 |
|---|---|
| `seen_entity_at_fit` | 이 계좌가 train에 적격 창을 하나라도 가짐 |
| `opened_by_train_cutoff_but_no_train_window` | 1996-12-31 이전 개설인데, 12개월 encoder가 train origin까지 안 참 |
| `opened_after_train_cutoff_but_has_full_encoder_at_test` | cutoff 이후 개설. test origin에는 12개월 이력이 있음 |
| `""` (빈 문자열) | train/val/boundary 행. test unseen이 아님 |

### `owner_region` / `account_region`

`district.A3` 권역 이름. **지점 ID나 1995/96 실업·범죄 수치가 아니다.**

`Prague`, `central Bohemia`, `east Bohemia`, `north Bohemia`, `north Moravia`, `south Bohemia`, `south Moravia`, `west Bohemia`, 뷰에서 `UNK`.

`owner_region` = OWNER 거주지 권역. `account_region` = 계좌 지점 권역. 둘이 다른 계좌가 409개라, 지점을 거주지라고 부르지 않는다.

### 0/1 플래그

이름이 `_missing`, `_detected`, `has_`, `_known`, `age_28_39` 등이면 0/1이다. `age_28_39=1`은 origin(또는 그 행의 달) **말일 만 나이**가 `28 ≤ age < 40`. 학습 데이터를 이 플래그로 자르지 않는다. 보고 슬라이스용이다.

### `availability_class`

창 파일에만 있다. 값은 `origin_derived_plan`. decoder 미래값은 origin에서 복사했다는 표시다.

### `source_dataset`

지금은 항상 `BERKA`. 다른 데이터와 row-bind하지 않았다는 표시.

### `status_raw` (대출, 학습 금지)

만기 시점 결과 코드. origin에서 보면 미래다. A 정상종료, B 채무불이행 종료, C 진행·정상, D 진행·연체. **feature로 쓰지 않는다.**

### `recurrence_config`

지금은 `recurrence_v1`. 하드 컷(활성월≥4, robust_cv≤0.25, day_mad≤5, score≥0.70)의 버전 이름. 문헌 상수가 아니다.

---

## 파일별 컬럼

경로는 이 폴더(`data/`) 기준이다.

### `raw/berka/` + `raw_manifest.json`

원본 CSV 불변 복사. SHA-256·바이트·행 수. 학습 입력이 아니다.

### `bronze/*.parquet`

형만 고친 원문. 금액은 이미 minor 정수, 날짜는 명시 파서. 원문 코드 열을 지우지 않는다. 모델은 여기 대신 Silver/Gold를 본다.

| 파일 | 행 | 원본 |
|---|---:|---|
| `account.parquet` | 4,500 | account.csv |
| `client.parquet` | 5,369 | client.csv |
| `disp.parquet` | 5,369 | disp.csv |
| `trans.parquet` | 1,056,320 | trans.csv |
| `loan.parquet` | 682 | loan.csv |
| `card.parquet` | 892 | card.csv |
| `order.parquet` | 6,471 | order.csv (**여기까지**) |
| `district.parquet` | 77 | district.csv |

---

### `silver/transactions.parquet` — 거래 1,056,320행

한 행 = 거래 1건. 원천: Bronze `trans`. 모델은 이 파일을 직접 시계열로 넣지 않고 Gold로 월 집계한다.

| 컬럼 | 정의 | 처리 |
|---|---|---|
| `transaction_id` | 거래 PK | `trans_id` |
| `entity_id` | 계좌 | `account_id` |
| `transaction_date` | 거래일 | YYMMDD |
| `month` / `month_num` | 거래가 속한 달 | 날짜에서 추출 |
| `day_of_month` | 그 달의 일 | 반복탐지 날짜 앵커 |
| `direction` | `INFLOW`/`OUTFLOW` | 위 사전 |
| `amount_minor` | 양수 금액 | 원문 amount × 100 |
| `signed_amount_minor` | 유입 +, 유출 − | 월 net의 원천 |
| `balance_after_minor` | 원본이 적는 거래 후 잔액 | **월말 canonical 잔액이 아님** |
| `raw_type` `raw_operation` `raw_k_symbol` | 원문 | 감사 |
| `operation_norm` `purpose_norm` | 영어 정규화 | 위 사전 |
| `financial_category` | 상호배타 1칸 | 목적 우선 |
| `bank` `partner_account` | 상대 은행·계좌 | 빈 값은 null |
| `counterparty_fingerprint` | 상대 지문 | `direction\|bank\|account` SHA-256 앞 16자. 둘 다 있을 때만 |
| `is_zero_amount` | 0원 거래 | 14건. 반복탐지에서 제외 |
| `taxonomy_conflict` | 목적과 방향 충돌 | 이번 파일 전부 0 |
| `source_dataset` | `BERKA` | |

---

### `silver/account_owner.parquet` — 4,500행

한 행 = 계좌 1개 = OWNER 1명. 원천: account + client + disp + district.A3.

| 컬럼 | 정의 |
|---|---|
| `entity_id` | 계좌 |
| `owner_client_id` | OWNER 고객번호 |
| `disp_id` | OWNER 권한 레코드 |
| `owner_birth_date` | 출생번호에서 복원한 생일 |
| `owner_gender` | `F`/`M` |
| `open_date` `open_month` `open_month_num` | 개설. 이번 파일은 첫 거래일 = 개설일 4,500/4,500 |
| `statement_frequency` | `MONTHLY`/`WEEKLY`/`AFTER_TRANSACTION` |
| `owner_residence_district` | OWNER 거주지 번호 (`client.district_id`) |
| `account_district` | 계좌 지점 번호. 거주지 아님 |
| `owner_region` `account_region` | 위 번호의 A3 권역 이름 |
| `same_district` | 거주지 번호 = 지점 번호 |
| `has_disponent_snapshot` | 파일 시점에 공동권한자 존재. **가족 수 아님** |
| `n_disponent` | 공동권한자 명수. 모델 feature 금지 |

---

### `silver/loan_events.parquet` — 682행

한 행 = 대출 실행 1건. 계좌당 1:1 조인으로 코드를 고정하지 않았다. Gold에서 월마다 as-of로 고른다.

| 컬럼 | 정의 |
|---|---|
| `loan_id` `entity_id` | PK, 계좌 |
| `loan_date` `grant_month` `grant_month_num` | 실행 시점 |
| `amount_minor` | 원금 |
| `duration` | 계약 개월 |
| `payment_minor` | 월 상환액. 전 행 `amount = duration × payment` |
| `status_raw` | 학습 금지. 위 사전 |

---

### `silver/card_events.parquet` — 892행

| 컬럼 | 정의 |
|---|---|
| `card_id` `entity_id` `disp_id` | PK, 계좌, 권한 |
| `disp_type` | `OWNER`/`DISPONENT` |
| `card_type` | `classic`/`gold`/`junior` (원문 소문자) |
| `issued_date` `issued_month_num` | 발급. 앞 6자리 YYMMDD |

---

### `gold/account_month_base.parquet` — 185,326행 × 89열

한 행 = 계좌 × 달. **그 달에 관측된 사실**만. rolling/반복은 다음 파일.

격자: 개설월~마지막 거래월 연속. 관측 185,057 / 거래 없는 공백월 269.

**키·달력**

| 컬럼 | 정의 | 모델 역할 |
|---|---|---|
| `entity_id` `month_num` `month` | 계좌, 달 | 키. feature 아님 |
| `time_idx` | 1993-01을 0으로 하는 달 인덱스 | 일부 라이브러리용 |
| `year` `month_of_year` `days_in_month` | 달력 | known-future 가능 |
| `month_sin` `month_cos` | `sin/cos(2π(month-1)/12)` | 12와 1이 멀리 떨어지지 않게 |
| `account_age_months` | 개설월=0 | 계좌 연령 |
| `is_opening_month` | 개설월이면 1 | |
| `exposure_days` `exposure_fraction` | 그 달 열려 있던 일수 / 달 길이 | 개설월 과소 관측 보정 |
| `owner_age_years` | 그 달 **말일** 만 나이 | conditional |
| `age_28_39` | 28≤age<40 | 보고 슬라이스. 학습 필터 아님 |
| `open_date` `open_month_num` `owner_birth_date` | OWNER에서 복제 | 나이 계산 원천 |
| `source_dataset` | `BERKA` | |

**현금흐름 (타깃의 월 원천)**

| 컬럼 | 정의 |
|---|---|
| `gross_inflow_minor` | 그 달 유입 합. 공백월 0 |
| `gross_outflow_minor` | 그 달 유출 합 |
| `net_cashflow_minor` | signed 합 = 유입 − 유출 |
| `tx_count` `inflow_tx_count` `outflow_tx_count` | 건수 |
| `active_day_count` | 거래가 있던 날짜 수 |
| `zero_amount_tx_count` | 0원 건수 |
| `max_inflow_minor` `max_outflow_minor` | 그 달 최대 1건. 해당 방향 거래 없으면 null |
| `max_inflow_share` `max_outflow_share` | 최대건 / 월합. 분모 0이면 null |
| `unique_in_counterparties` `unique_out_counterparties` | 지문 있는 상대 수 |
| `has_transaction` | 그 달 거래 존재 |
| `cat_*_amount_minor` `cat_*_count` | 14 카테고리 월 합. 상호배타 |

**잔액**

| 컬럼 | 정의 |
|---|---|
| `ledger_end_balance_minor` | 개설 0 + 월 net 누적. **canonical 월말 잔액** |
| `tx_post_balance_min/max/mean_minor` | 원본 거래후잔액의 그 달 통계. 공백월 null |
| `balance_stat_missing` | 위 통계를 못 만듦 (`has_transaction=0`) |
| `last_tx_day` | 그 달 마지막 거래일. 공백월 null |
| `balance_staleness_days` | 마지막 거래 후 경과일. 공백월은 이전 값 + 그 달 일수 |
| `negative_balance_tx_count` `ever_negative_in_month` | 거래후 잔액 < 0 |

**대출·카드 as-of (그 달 말 기준 이미 알려진 것만)**

| 컬럼 | 정의 |
|---|---|
| `loan_known` | 이미 실행된 대출이 있음 |
| `loan_not_yet_observed` | 아직 없음 (1이면 계약 열은 0) |
| `loan_original_amount_minor` `loan_contract_duration_months` `loan_contract_payment_minor` | 계약 |
| `loan_age_months` | 실행월부터 경과 |
| `loan_remaining_months_proxy` | `max(duration - age, 0)`. 조기상환은 모름 |
| `card_active` `card_type` `card_age_months` `card_not_yet_issued` | 발급 이후만 활성. 미발급이면 type=`NONE` |

여러 건이면 그 달까지 알려진 것 중 **가장 늦은 실행/발급** 1건.

**정적 (OWNER 복제)**

`statement_frequency`, `owner_gender`, `owner_region`, `account_region`, `same_district`, `has_disponent_snapshot`. 성별·지역·공동권한은 core가 아니다. `has_disponent_snapshot`은 가족 feature로 쓰지 않는다.

`explicit_contractual_outflow_minor` = 그 달 SIPO+대출상환+보험+수수료. “고정비”라고 단정하지 않고, 목적이 명시된 계약성 유출 합이다.

---

### `gold/account_month_features.parquet` — 185,326행 × 219열

base의 모든 열 + 그 달 **이하만** 본 파생. 앞을 0으로 채워 평균을 만들지 않는다. 길이가 부족하면 null.

**반복탐지 (급여 아님).** 창 = 그 달 포함 과거 6개월. 줄기 키: 명시 목적(연금/SIPO/상환/보험)은 카테고리, 이체는 상대 지문, 현금은 별도. 이자 제외. 0원 제외.

점수: coverage 0.45 + 금액안정 0.35 + 날짜안정 0.20. 하드 플래그는 `recurrence_v1`.

| 컬럼 | 정의 |
|---|---|
| `regular_inflow_detected` | 자격 유입 줄기 ≥1 |
| `regular_inflow_stream_count` | 그 개수 |
| `regular_inflow_expected_amount_minor` | 자격 줄기 6m 금액 중앙값 합. decoder에 복사할 계획값 |
| `regular_inflow_score_max` `coverage_6m` `amount_cv_6m` | 점수·커버리지·변동 |
| `regular_outflow_*` | 유출 줄기, 같은 규칙 |
| `recurring_cash_deposit_estimate_minor` | 현금입금 줄기 추정. 위 유입 칸에 합치지 않음 |
| `recurring_cash_withdrawal_estimate_minor` | 현금/카드출금 줄기 |
| `recurrence_window_incomplete` | 계좌나이 <5. 이때 반복 열은 0이 아니라 null |
| `recurrence_config` | `recurrence_v1` |

**rolling.** `{inflow,outflow,net,contractual,ledger}_mean_{3,6,12}m` 등. std는 ddof=0. ledger는 min 6m/12m도 있음.

| 컬럼 | 정의 |
|---|---|
| `negative_net_month_ratio_6m` | 최근 6개월 중 net<0 비율 |
| `no_transaction_month_ratio_6m` | 거래 없는 달 비율 |
| `contractual_like_share_6m` | 6m 계약성유출평균 / 6m 유출평균 |
| `regular_inflow_share_6m` | 반복유입추정 / 6m 유입평균 |
| `cash_buffer_months_6m` | max(원장,0) / 6m 유출평균 |
| `inflow_cv_6m` `outflow_cv_6m` | std/mean |
| `net_volatility_6m` | net std 6m |
| `*_denom_missing` | 분모를 못 씀 |

**lag.** `inflow_lag0`…`lag11`, 같은 방식으로 `outflow_`, `net_`, `tx_count_`, `ledger_`. XGBoost가 시퀀스 대신 이 열을 읽는다. 12→3 origin에서는 12개가 모두 정의됨.

---

### `gold/forecast_windows.parquet` — 122,398행

한 행 = 예측 1회. 패널에 t−11…t 와 t+1…t+3가 있을 때만 만든다.

| 컬럼 | 정의 |
|---|---|
| `entity_id` `origin_month_num` `origin_month` | 창 키. origin = `t` |
| `encoder_start/end_month_num` | t−11, t |
| `target_start/end_month_num` | t+1, t+3 |
| `encoder_months` `horizon_months` | 12, 3 |
| `split` | train/val/test/boundary |
| `age_28_39` `owner_age_years` | **origin 말일** 기준 |
| `open_date` `open_month_num` | 개설 |
| `loan_known` `card_active` | origin as-of |
| `seen_entity_at_fit` | train에 창이 있었는가 |
| `unseen_entity_due_to_window_eligibility` | test이고 train 창 없음 |
| `entity_fit_slice` | 위 사전 |
| `expected_regular_inflow_h1..h3` | origin 반복유입추정의 **복사** 3번 |
| `expected_fixed_outflow_h1..h3` | origin 반복유출추정 복사 |
| `known_loan_remaining_h*` | origin 잔여개월 − h |
| `known_month_of_year_h*` `known_month_sin/cos_h*` | 미래 달력. origin에서 이미 앎 |
| `known_account_age_months_h*` | origin 나이 + h |
| `availability_class` | `origin_derived_plan` |

이 미래 열은 TFT known-future용이다. 실제 target 달 거래가 아니다.

---

### `gold/targets.parquet` — 122,398행

키: `entity_id`, `origin_month_num`, `split`.

| 컬럼 | 정의 |
|---|---|
| `y_gross_inflow_h1..h3` | t+1..t+3 총유입 |
| `y_gross_outflow_h1..h3` | 총유출 |
| `y_net_cashflow_h1..h3` | 순액. 행마다 inflow−outflow와 정수로 일치 |
| `y_inflow_3m_sum` `y_outflow_3m_sum` `y_net_3m_sum` | 세 달 합 |

원천: Gold base의 해당 월 `gross_*` / `net_*`.

---

### `views/naive/windows.parquet` — 110,915행 (boundary 제외)

encoder 12개월만 사용한 바닥 예측. 딥모델이 이거보다 나쁘면 전처리를 먼저 본다.

정답 열은 targets와 동일. 예측 열:

| 접두 | 의미 |
|---|---|
| `naive_inflow_last` | origin 달 유입을 세 달에 복사 |
| `naive_inflow_mean3/6/12` | encoder 끝 3/6/12개월 평균 |
| `naive_inflow_seasonal_h1` | encoder[0] = t−11 (h1의 1년 전) |
| `seasonal_h2` `h3` | t−10, t−9 |
| `naive_outflow_*` `naive_net_*` | 동일 |
| `naive_net_h*_from_io` | 유입 last − 유출 last |

슬라이스 키(`split`, `age_28_39`, `entity_fit_slice` 등)가 같이 있다.

---

### `views/xgboost/{train,val,test}.parquet`

창 1행 = origin 시점 feature + 정답. `schema.json`의 `feature_names`만 모델에 넣는다.

포함된 것: Gold origin 행의 총액·건수·원장·카테고리·rolling·lag0–11·반복점수, origin에서 복사한 미래 달력/계획, train-only one-hot(`statement_frequency_*`, `owner_gender_*`, `card_type_*`, `owner_region_*`), train 중앙값으로 채운 숫자.

넣지 않은 것: `entity_id`를 feature로. `n_disponent`. `status_raw`. target 달 실측 거래.

성별·지역·대출·카드·반복 플래그는 **conditional**. 현금흐름+lag 바닥을 먼저 보고 28–39 val에서 이득 있는 것만 남긴다.

---

### `views/cnn_lstm/{split}/` (deepar·tft 동일)

| 파일 | 행 구조 | 넣는 칸 |
|---|---|---|
| `encoder_long.parquet` | 창 × 12 | past observed. `encoder_step` 0=t−11, 11=t |
| `static.parquet` | 창 × 1 | 명세서 주기, 성별(ablation), 개설월, `cash_scale_minor` |
| `known_future.parquet` | 창 × 1 | 달력 h1–h3, 반복 계획 복사, 대출 잔여 proxy. **실측 유입/유출 없음** |
| `targets.parquet` | 창 × 1 | 9 라벨 |

`encoder_long` 추가 열:

| 컬럼 | 정의 |
|---|---|
| `encoder_step` | 0…11 |
| `cash_scale_minor` | 그 창 encoder의 median((in+out)/2), 최소 100 (1 Kc) |
| `inflow_log1p_scaled` | `log1p(inflow / scale)` |
| `outflow_log1p_scaled` | 동일, 유출 |
| `net_log1p_scaled` `ledger_log1p_scaled` | `sign(x) * log1p(\|x\|/scale)` |

스케일은 **그 창 encoder만** 본다. 전체 기간 P99/scaler 금지. metric은 inverse 후 원 통화.

decoder에 `encoder_long`의 미래 달 실측을 붙이지 않는다.

---

### `work/stream_months.parquet`

반복탐지 중간 테이블. 학습 입력이 아니다. 계좌×달×스트림의 월 금액과 날짜 앵커.

---

## 학습에 넣지 않는 것

| 항목 | 이유 |
|---|---|
| `loan.status` / `status_raw` | 미래 상환 결과 |
| `order.csv` | 시작일 없음. 1998 스냅샷을 과거 고정비로 쓰기 쉬움 |
| `entity_id` embedding | ID 암기. 학습 창에 없던 계좌 왜곡 |
| target 달 실제 카테고리 합 | 타깃 누수 |
| origin 이후 카드·대출 | 그 시점에 모름 |
| district A11–A16 | 1995/96 지역통계, 전이 낮음, 시점 누수 |
| `account.district_id`를 거주지로 | 지점임. 409건 불일치 |
| DISPONENT 수 = 가족 | 권한자 ≠ 가구원, 등록 시점 없음 |
| 전체 기간 scaler/vocab/반복 클러스터 | 미래를 과거에 넣음 |

---

## 숫자 계약 (이번 archive)

패널 185,326 / 관측 185,057 / 공백 269. 창 122,398 → train 42,529 / val 28,419 / test 39,967. test seen 21,149 / unseen 18,818. 28–39: 9,154 / 6,273 / 8,739. 0원 거래 14, 음수잔액 거래 2,999.

원본 해시: `raw_manifest.json`. 해시가 바뀌면 이 숫자를 함부로 고치지 않는다.
