import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import matplotlib
matplotlib.use("MacOSX")  # 改成 "Agg" 如果不需要彈出視窗，或在無 display 環境跑

import os
import pandas as pd
from Regime_detect import RegimeEngine

DATA_DIR = "./data"

ohlcv = pd.read_csv(
    os.path.join(DATA_DIR, "kline_linear.csv"),
    parse_dates=["timestamp"],
).set_index("timestamp").sort_index()

funding = pd.read_csv(
    os.path.join(DATA_DIR, "funding_rate_linear.csv"),
    parse_dates=["timestamp"],
).set_index("timestamp").sort_index()

open_interest = pd.read_csv(
    os.path.join(DATA_DIR, "open_interest_linear.csv"),
    parse_dates=["timestamp"],
).set_index("timestamp").sort_index()

engine = RegimeEngine(
    reference_symbol="BTC",  # 如果資料裡沒有 BTC，可以用 ETH / SOL
    trend_kwargs={"ma_slow": 200, "pct_window": 252},
    vol_kwargs={"pct_window": 252},
    breadth_kwargs={"corr_window": 30, "pca_window": 60},
)

result = engine.compute(
    ohlcv=ohlcv,
    funding=funding,
    open_interest=open_interest,
)

print(result.features.shape)
print(result.labels.shape)
print(result.labels.tail())

result.dashboard()

# --- export ---
from Regime_detect import to_csv, plot_regime_chart

# 輸出 CSV（只有標籤）― 預設存到 Regime_detect/output/
to_csv(result, "Regime_detect/output/regime_labels.csv")

# 輸出 CSV（標籤 + 所有特徵）
to_csv(result, "Regime_detect/output/regime_full.csv", include_features=True)

# 繪製 trend_regime 圖（存檔 + 顯示）
plot_regime_chart(
    result,
    ohlcv=ohlcv,
    label_column="trend_regime",
    symbol="BTC",
    output_path="Regime_detect/output/trend_regime_chart.png",
    show=True,
)

# 繪製 breadth_regime 圖（只存檔，不彈出視窗）
plot_regime_chart(
    result,
    ohlcv=ohlcv,
    label_column="breadth_regime",
    symbol="BTC",
    output_path="Regime_detect/output/breadth_regime_chart.png",
    show=False,
)