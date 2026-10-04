"""2026~2050 장기 수요 전망.

    python src/forecast.py

전망 = (모델이 낸 1인당 일별 승차율) × (통계청 서울 65세 이상 인구 중위 추계).

모델이 하는 일은 요일·계절·휴일에 따른 '일별 배분'과 '최근 1인당 승차율 수준'을 정하는 것까지다.
25년에 걸친 증가분은 전부 인구 추계에서 나온다. 트리 모델은 학습 구간 밖 연도를 마지막 연도와
같게 취급하므로, 이 전망은 "1인당 승차율이 2025년 수준에서 유지된다"는 가정과 같다.
그 가정이 틀릴 때의 폭을 시나리오로 함께 낸다.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import FEATURES, ROOT, add_calendar, load_daily, load_population
from evaluate import C_ALT, C_MUTED, C_PRED, RESULTS, fit_predict, style

ORIGINAL_CSV = ROOT / "data" / "forecast_2026_2050_original.csv"
DECLINE_PER_YEAR = 0.005  # 하방 시나리오: 1인당 승차율이 매년 0.5% 감소 (가정값, 근거 데이터 없음)


def main():
    RESULTS.mkdir(exist_ok=True)
    d = load_daily()
    pop = load_population()

    future = add_calendar(pd.DataFrame({"date": pd.date_range("2026-01-01", "2050-12-31")}))
    future["elderly_pop"] = future["year"].map(pop)
    future["pred"] = fit_predict(d, future, FEATURES, "xgb")  # 2019~2025 전체로 학습

    out = future.groupby("year").agg(elderly_pop=("elderly_pop", "first"), base=("pred", "sum"))
    out["rides_per_elder"] = out["base"] / out["elderly_pop"]

    rate_2019 = d.loc[d["year"] == 2019, "rides"].sum() / pop[2019]
    out["high_2019_rate"] = rate_2019 * out["elderly_pop"]
    out["low_declining_rate"] = out["base"] * (1 - DECLINE_PER_YEAR) ** (out.index - 2025)

    orig = pd.read_csv(ORIGINAL_CSV).set_index("year")["연간_총_최종수요"]
    out["original_notebook"] = orig
    out["base_vs_original_pct"] = (out["base"] / orig - 1) * 100

    cols = ["elderly_pop", "rides_per_elder", "low_declining_rate", "base", "high_2019_rate",
            "original_notebook", "base_vs_original_pct"]
    out[cols].round(1).to_csv(RESULTS / "forecast_2026_2050.csv", encoding="utf-8-sig")

    hist = d.groupby("year")["rides"].sum() / 1e6
    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#fcfcfb")
    ax.fill_between(out.index, out["low_declining_rate"] / 1e6, out["high_2019_rate"] / 1e6,
                    color=C_PRED, alpha=0.13, linewidth=0, label="Scenario range")
    ax.plot(hist.index, hist.values, color="#52514e", linewidth=2, marker="o", markersize=4, label="Actual")
    ax.plot(out.index, out["base"] / 1e6, color=C_PRED, linewidth=2, label="Forecast (2025 per-capita rate held)")
    ax.plot(out.index, orig / 1e6, color=C_ALT, linewidth=2, linestyle=(0, (4, 2)), label="Original notebook")
    for yr in (2030, 2040, 2050):
        ax.annotate(f"{out.loc[yr, 'base'] / 1e6:.0f}", (yr, out.loc[yr, "base"] / 1e6), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8, color="#0b0b0b")
    ax.set_title("Seoul subway senior free rides per year (million)", fontsize=10, loc="left", color="#0b0b0b")
    ax.set_ylim(0, None)
    ax.set_facecolor("#fcfcfb")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig3_forecast_2026_2050.png", dpi=160)
    plt.close(fig)

    pd.set_option("display.width", 200)
    show = out.loc[[2026, 2030, 2035, 2040, 2045, 2050], cols].copy()
    for c in ("low_declining_rate", "base", "high_2019_rate", "original_notebook"):
        show[c] = (show[c] / 1e6).round(1)
    print(show.round(1).to_string())
    print("2019 1인당 연간 승차:", round(rate_2019, 1), "| 2025 실측 총량(백만):", round(hist[2025], 1))


if __name__ == "__main__":
    main()
