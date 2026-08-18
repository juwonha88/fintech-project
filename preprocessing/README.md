# preprocessing

Berka 원본 CSV를 월별 현금흐름 예측용 parquet로 바꾸는 코드다. 산출물은 `../data/`에 쓴다.

## 과제

계좌(`entity_id` = `account_id`)마다, 이미 끝난 최근 12개월만 보고 다음 3개월의 총유입·총유출·순현금흐름을 맞춘다. 가처분소득·급여 예측이 아니다.

```text
python -m preprocessing.run
```

패키지 루트(이 폴더의 부모)에서 실행한다. 의존: `pandas`, `numpy`, `pyarrow`.

## 모듈

| 파일 | 역할 |
|---|---|
| `run.py` | 진입점. 아래를 순서대로 호출하고 fixture가 깨지면 중단 |
| `config.py` | 경로, 12→3 길이, 반복탐지 상수, 행 수 fixture |
| `util.py` | SHA-256 복사, YYMMDD/출생번호/금액 파서, 로그, parquet 쓰기 |
| `bronze_silver.py` | 형 고정(Bronze) + 방향·카테고리(Silver) |
| `gold_base.py` | 월 격자, 월 합계, 대출/카드 as-of, 원장 잔액 |
| `features.py` | 인과 6개월 반복탐지, rolling, lag |
| `windows.py` | 12→3 창, 시간 split, 9개 타깃 |
| `views.py` | Naive / XGBoost / 시퀀스 행렬 |
| `checks.py` | 0원·대출항등식, Naive MAE |

## 데이터 흐름

원본 8개 CSV → 코드 → 산출 파일은 [`../data/README.md`](../data/README.md)에 있다. 모델이 읽는 것은 Gold가 아니라 **View**다. Gold는 공통 정의다.

`order.csv`와 `loan.status`는 Bronze에서 멈추고 학습 입력으로 올리지 않는다.

## 검증

로그: `../logs/preprocess.log`. 단계마다 `[VERIFY:PASS]`를 남기고, `config.FIXTURES`와 행 수가 다르면 `RuntimeError`로 죽는다. 원본 SHA-256이 바뀌면 fixture를 새 버전으로 승인한 뒤에만 숫자를 고친다.
