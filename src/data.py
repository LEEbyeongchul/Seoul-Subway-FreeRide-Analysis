"""데이터 로드와 피처 생성 — 평가(evaluate.py)와 예측(forecast.py)이 공유하는 단일 원천.

핵심 설계: 타깃을 '일별 무임승차량'이 아니라 '65세 이상 1인당 일별 승차 횟수'로 둔다.
총량은 고령 인구에 비례해 늘기 때문에, 총량을 그대로 트리 모델에 넣으면 학습 구간 밖의
증가분을 따라가지 못한다(트리는 외삽하지 않는다). 인구는 통계청 추계를 곱해 명시적으로 넣는다.
"""
from __future__ import annotations

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAILY_XLSX = ROOT / "data" / "daily_freeride_weather_2019_2025.xlsx"
POP_XLSX = ROOT / "data" / "seoul_elderly_population_2019_2050.xlsx"

WEATHER = ["min_temp", "max_temp", "rain", "pm10", "pm25"]
CALENDAR = ["year", "month", "dayofweek", "is_weekend", "is_holiday", "is_covid", "doy_sin", "doy_cos"]
# 휴일 구조 피처 — 검증 연도(2024) 오차의 대부분이 공휴일에서 나와 추가했다 (공휴일 MAPE 22.6% vs 평일 4.0%)
HOLIDAY_STRUCT = ["holiday_type", "is_off", "prev_off", "next_off", "off_run"]
FEATURES = CALENDAR + HOLIDAY_STRUCT
COVID_YEARS = (2020, 2021, 2022)


def load_population() -> pd.Series:
    """서울시 65세 이상 인구(중위 추계, 매년 7월 1일 기준). index=연도."""
    raw = pd.read_excel(POP_XLSX, header=None).iloc[3:, :2]
    raw.columns = ["year", "elderly_pop"]
    return raw.astype({"year": int, "elderly_pop": int}).set_index("year")["elderly_pop"]


def _holiday_type(name) -> int:
    """0 평일·주말 / 1 일반 공휴일 / 2 설·추석 연휴(전날·다음날·대체) / 3 설·추석 당일."""
    if not isinstance(name, str):
        return 0
    if name in ("설날", "추석"):
        return 3
    if "설날" in name or "추석" in name:
        return 2
    return 1


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """날짜에서 결정되는 피처. 미래 날짜에도 그대로 계산할 수 있는 것만 넣는다."""
    d = df.copy()
    date = d["date"]
    d["year"] = date.dt.year
    d["month"] = date.dt.month
    d["dayofweek"] = date.dt.dayofweek
    d["is_weekend"] = (d["dayofweek"] >= 5).astype(int)
    kr = holidays.KR(years=range(int(d["year"].min()), int(d["year"].max()) + 1), language="ko")
    name = date.dt.date.map(lambda x: kr.get(x))
    d["is_holiday"] = name.notna().astype(int)
    d["holiday_type"] = name.map(_holiday_type)
    # 쉬는 날(주말·공휴일)의 앞뒤 관계와 연휴 길이. 데이터가 날짜순으로 연속이라고 가정한다.
    off = ((d["is_weekend"] == 1) | (d["is_holiday"] == 1)).astype(int)
    d["is_off"] = off
    d["prev_off"] = off.shift(1).fillna(0).astype(int)
    d["next_off"] = off.shift(-1).fillna(0).astype(int)
    d["off_run"] = off.groupby((off != off.shift()).cumsum()).transform("sum") * off
    d["is_covid"] = d["year"].isin(COVID_YEARS).astype(int)
    doy = date.dt.dayofyear
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return d


def load_daily() -> pd.DataFrame:
    """일별 무임승차량 + 기상 + 달력 피처 + 고령 인구 + 1인당 승차율."""
    d = pd.read_excel(DAILY_XLSX)
    d = d.rename(columns={
        "날짜": "date", "일별무임승차량": "rides",
        "최저기온": "min_temp", "최고기온": "max_temp", "강수량": "rain",
        "미세먼지": "pm10", "초미세먼지": "pm25",
    })
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)
    d[WEATHER] = d[WEATHER].interpolate(limit_direction="both")  # 결측 1건(최저기온)
    d = add_calendar(d)
    d["elderly_pop"] = d["year"].map(load_population())
    d["rate"] = d["rides"] / d["elderly_pop"]  # 65세 이상 1인당 일별 승차 횟수
    return d


def typical_weather(train: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """예측 시점에는 실제 기상을 모른다. 학습 구간의 (월, 요일) 평균 기상으로 대체한다."""
    prof = train.groupby(["month", "dayofweek"])[WEATHER].mean()
    out = target.copy()
    vals = prof.reindex(pd.MultiIndex.from_frame(out[["month", "dayofweek"]])).to_numpy()
    out[WEATHER] = vals
    return out
