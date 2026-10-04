"""모델 선택과 최종 평가.

    python src/evaluate.py

프로토콜
  1) 검증: 2019~2023 학습 → 2024 예측. 타깃 정의·피처·모델은 이 표만 보고 고른다.
  2) 테스트: 고른 구성 하나를 2019~2024 로 다시 학습 → 2025 예측. 한 번만 본다.
  3) 불확실성: 테스트 MAPE 는 주 단위 블록 부트스트랩 95% 구간,
     일별 예측 구간은 검증 연도 잔차 분위수(split conformal)로 만들고 2025 에서 포함률을 확인한다.

결과는 results/ 에 CSV 와 그림으로 남는다.
"""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from data import CALENDAR, FEATURES, ROOT, WEATHER, load_daily, typical_weather

warnings.filterwarnings("ignore")
RESULTS = ROOT / "results"
SEED = 10

# 팀 원본 노트북의 하이퍼파라미터를 그대로 쓴다. 검증 연도에서 깊이 2~5 · 트리 200~800 · 학습률 0.03/0.1 을
# 바꿔 봐도 MAPE 가 3.97~4.6% 안에서 움직여(대부분 4.0% 안팎), 튜닝으로 얻을 것이 없다고 판단했다.
XGB_PARAMS = dict(max_depth=3, n_estimators=200, learning_rate=0.1, subsample=1.0, colsample_bytree=0.9,
                  min_child_weight=10, reg_alpha=1.0, random_state=SEED, n_jobs=4, verbosity=0)
LGB_PARAMS = dict(max_depth=3, n_estimators=200, learning_rate=0.1, subsample=1.0, colsample_bytree=0.9,
                  min_child_samples=10, reg_alpha=1.0, random_state=SEED, n_jobs=4, verbose=-1)

# 그림 색 (범주형 1·2번 슬롯), 글자·격자는 중립색
C_ACTUAL, C_PRED, C_MUTED = "#52514e", "#2a78d6", "#b9b8b2"
C_ALT = "#eb6834"


def mape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p) / y) * 100)


def total_error(y, p) -> float:
    """기간 총량 오차(%). 재정 추계에는 일별 오차보다 이 값이 중요하다."""
    return float((np.sum(p) / np.sum(y) - 1) * 100)


def make_model(kind: str, features: list[str]):
    if kind == "xgb":
        return XGBRegressor(**XGB_PARAMS)
    if kind == "lgbm":
        return LGBMRegressor(**LGB_PARAMS)
    cat = [c for c in ("month", "dayofweek", "holiday_type") if c in features]
    num = [c for c in features if c not in cat]
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat), ("num", StandardScaler(), num)])
    return make_pipeline(prep, Ridge(alpha=1.0))


def fit_predict(train, test, features, kind="xgb", target="rate"):
    """log 타깃으로 학습해 승차량(명)으로 돌려준다. target='rate' 면 1인당 승차율 × 인구."""
    test = test.copy()
    test["is_covid"] = 0
    model = make_model(kind, features)
    model.fit(train[features], np.log(train[target]))
    pred = np.exp(model.predict(test[features]))
    return pred * test["elderly_pop"].to_numpy() if target == "rate" else pred


def baselines(full, train, test) -> dict[str, np.ndarray]:
    last = train[train["year"] == train["year"].max()]
    key3 = pd.MultiIndex.from_frame(test[["month", "dayofweek", "is_holiday"]])
    key2 = pd.MultiIndex.from_frame(test[["dayofweek", "is_holiday"]])

    def profile(col):
        fine = last.groupby(["month", "dayofweek", "is_holiday"])[col].mean().reindex(key3).to_numpy()
        coarse = last.groupby(["dayofweek", "is_holiday"])[col].mean().reindex(key2).to_numpy()
        return np.where(np.isnan(fine), coarse, fine)

    lag = full.set_index("date")["rides"].reindex(test["date"] - pd.Timedelta(days=364)).to_numpy()
    return {
        "기준선 A · 364일 전 같은 요일 값": lag,
        "기준선 B · 직전 연도 (월·요일·공휴일) 평균 총량": profile("rides"),
        "기준선 C · 직전 연도 평균 1인당 승차율 × 인구": profile("rate") * test["elderly_pop"].to_numpy(),
    }


def candidates(train, test) -> dict[str, np.ndarray]:
    """검증에서 비교하는 구성. 한 번에 하나씩만 바꾼다."""
    typ = typical_weather(train, test)
    out = {
        "원본 방식 · 총량 타깃 · XGB+LGBM · 평균 기상": (
            fit_predict(train, typ, CALENDAR + WEATHER, "xgb", "rides")
            + fit_predict(train, typ, CALENDAR + WEATHER, "lgbm", "rides")) / 2,
        "1인당 타깃 · XGB · 달력만": fit_predict(train, test, CALENDAR, "xgb"),
        "1인당 타깃 · XGB · 달력 + 평균 기상": fit_predict(train, typ, CALENDAR + WEATHER, "xgb"),
        "1인당 타깃 · XGB · 달력 + 실측 기상 (참고: 예측 시점엔 모름)": fit_predict(train, test, CALENDAR + WEATHER, "xgb"),
        "1인당 타깃 · Ridge · 달력 + 휴일 구조": fit_predict(train, test, FEATURES, "ridge"),
        "1인당 타깃 · LGBM · 달력 + 휴일 구조": fit_predict(train, test, FEATURES, "lgbm"),
        "1인당 타깃 · XGB · 달력 + 휴일 구조  ← 채택": fit_predict(train, test, FEATURES, "xgb"),
    }
    out["1인당 타깃 · XGB+LGBM 평균 · 달력 + 휴일 구조"] = (
        out["1인당 타깃 · XGB · 달력 + 휴일 구조  ← 채택"] + out["1인당 타깃 · LGBM · 달력 + 휴일 구조"]) / 2
    return out


def score_table(y, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = [{"구성": k, "일별 MAPE(%)": mape(y, p), "연간 총량 오차(%)": total_error(y, p)} for k, p in preds.items()]
    return pd.DataFrame(rows).round(2)


def bootstrap_mape_ci(dates, y, p, n=2000, seed=SEED) -> tuple[float, float]:
    """주 단위 블록 부트스트랩. 일별 오차는 요일·연휴로 묶여 있어 날짜를 낱개로 뽑으면 구간이 과소 추정된다."""
    ape = np.abs(np.asarray(y, float) - np.asarray(p, float)) / np.asarray(y, float) * 100
    weeks = pd.Series(ape).groupby(pd.to_datetime(dates).dt.isocalendar().week.to_numpy()).apply(np.array).to_list()
    rng = np.random.default_rng(seed)
    stats = [np.concatenate([weeks[i] for i in rng.integers(0, len(weeks), len(weeks))]).mean() for _ in range(n)]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(C_MUTED)
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(axis="y", color="#e7e6e1", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    RESULTS.mkdir(exist_ok=True)
    d = load_daily()

    # ── 0. 왜 1인당 승차율인가: 연도별 총량과 1인당 승차율 ─────────────────────
    yearly = d.groupby("year").agg(rides=("rides", "sum"), elderly_pop=("elderly_pop", "first"))
    yearly["rides_per_elder"] = yearly["rides"] / yearly["elderly_pop"]
    yearly.round(1).to_csv(RESULTS / "yearly_summary.csv", encoding="utf-8-sig")

    # ── 1. 검증 (2019~2023 → 2024) ──────────────────────────────────────────
    tr, va = d[d["year"] <= 2023], d[d["year"] == 2024]
    val_preds = {**baselines(d, tr, va), **candidates(tr, va)}
    val = score_table(va["rides"], val_preds)
    val.to_csv(RESULTS / "validation_2024.csv", index=False, encoding="utf-8-sig")

    chosen = "1인당 타깃 · XGB · 달력 + 휴일 구조  ← 채택"
    val_rel_resid = (va["rides"].to_numpy() - val_preds[chosen]) / val_preds[chosen]

    # ── 2. 테스트 (2019~2024 → 2025), 한 번만 ────────────────────────────────
    tr2, te = d[d["year"] <= 2024], d[d["year"] == 2025]
    y = te["rides"].to_numpy()
    test_preds = baselines(d, tr2, te)
    typ = typical_weather(tr2, te)
    test_preds["원본 방식 · 총량 타깃 · XGB+LGBM · 평균 기상"] = (
        fit_predict(tr2, typ, CALENDAR + WEATHER, "xgb", "rides")
        + fit_predict(tr2, typ, CALENDAR + WEATHER, "lgbm", "rides")) / 2
    final = fit_predict(tr2, te, FEATURES, "xgb")
    test_preds["채택 · 1인당 타깃 · XGB · 달력 + 휴일 구조"] = final
    test = score_table(y, test_preds)
    ci = {k: bootstrap_mape_ci(te["date"], y, p) for k, p in test_preds.items()}
    test["MAPE 95% 구간"] = [f"{ci[k][0]:.2f} ~ {ci[k][1]:.2f}" for k in test["구성"]]
    test.to_csv(RESULTS / "test_2025.csv", index=False, encoding="utf-8-sig")

    # 일별 90% 예측 구간: 검증 연도 상대 잔차의 5·95 분위수
    q_lo, q_hi = np.quantile(val_rel_resid, [0.05, 0.95])
    lower, upper = final * (1 + q_lo), final * (1 + q_hi)
    coverage = float(np.mean((y >= lower) & (y <= upper)) * 100)
    hol = te["is_holiday"].to_numpy() == 1
    summary = {
        "test_mape": mape(y, final), "test_mape_ci": ci["채택 · 1인당 타깃 · XGB · 달력 + 휴일 구조"],
        "test_total_error_pct": total_error(y, final),
        "test_mape_holiday": mape(y[hol], final[hol]), "test_mape_non_holiday": mape(y[~hol], final[~hol]),
        "interval_rel": (float(q_lo), float(q_hi)), "interval_coverage_2025_pct": coverage,
    }
    pd.Series(summary).to_json(RESULTS / "test_summary.json", force_ascii=False, indent=2)
    pd.DataFrame({"date": te["date"].dt.date, "actual": y, "pred": final.round(0),
                  "lower90": lower.round(0), "upper90": upper.round(0)}).to_csv(
        RESULTS / "test_2025_daily_predictions.csv", index=False)

    # ── 3. 그림 ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="#fcfcfb")
    for ax, col, title, scale in [(axes[0], "rides", "Annual free rides (million)", 1e6),
                                  (axes[1], "rides_per_elder", "Rides per resident aged 65+ per year", 1)]:
        bars = ax.bar(yearly.index.astype(str), yearly[col] / scale, color=C_PRED, width=0.62)
        for b, yr in zip(bars, yearly.index):
            if yr in (2020, 2021, 2022):
                b.set_color(C_MUTED)
        ax.bar_label(bars, fmt="%.0f", fontsize=8, color="#52514e", padding=2)
        ax.set_title(title, fontsize=10, loc="left", color="#0b0b0b")
        ax.set_facecolor("#fcfcfb")
        style(ax)
    axes[1].text(0.99, 0.97, "grey = COVID years", transform=axes[1].transAxes, ha="right", va="top",
                 fontsize=8, color="#52514e")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig1_total_vs_per_capita.png", dpi=160)
    plt.close(fig)

    wk = pd.DataFrame({"date": te["date"], "actual": y, "pred": final, "lo": lower, "hi": upper}) \
        .set_index("date").resample("W").sum().iloc[1:-1] / 1e6
    fig, ax = plt.subplots(figsize=(10, 3.6), facecolor="#fcfcfb")
    ax.fill_between(wk.index, wk["lo"], wk["hi"], color=C_PRED, alpha=0.15, linewidth=0, label="90% interval")
    ax.plot(wk.index, wk["actual"], color=C_ACTUAL, linewidth=2, label="Actual")
    ax.plot(wk.index, wk["pred"], color=C_PRED, linewidth=2, label="Predicted")
    ax.set_title("2025 hold-out: weekly free rides (million)", fontsize=10, loc="left", color="#0b0b0b")
    ax.set_ylim(0, None)
    ax.set_facecolor("#fcfcfb")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig2_test_2025_weekly.png", dpi=160)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("[연도별 요약]\n", yearly.round(1).to_string())
    print("\n[검증 2024]\n", val.to_string(index=False))
    print("\n[테스트 2025]\n", test.to_string(index=False))
    print("\n[요약]", {k: (np.round(v, 3).tolist() if not isinstance(v, float) else round(v, 3)) for k, v in summary.items()})


if __name__ == "__main__":
    main()
