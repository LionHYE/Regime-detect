"""
Regime Detect — Flask web UI
Run: python Regime_detect/app.py
Then open http://localhost:5050
"""

from __future__ import annotations

import io
import os
import sys
import base64
import traceback
from pathlib import Path

# ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, jsonify, request, send_from_directory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd

app = Flask(__name__, static_folder="static", static_url_path="/static")

DATA_DIR   = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _load_csv(name: str) -> pd.DataFrame | None:
    p = DATA_DIR / name
    if not p.exists():
        return None
    df = pd.read_csv(p, parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()
    return df


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return send_from_directory(Path(__file__).parent, "app.html")


@app.get("/api/data-files")
def list_data_files():
    """Return which expected CSV files exist in data/."""
    files = {
        "ohlcv":         (DATA_DIR / "kline_linear.csv").exists(),
        "funding":       (DATA_DIR / "funding_rate_linear.csv").exists(),
        "open_interest": (DATA_DIR / "open_interest_linear.csv").exists(),
        "orderbook":     any(DATA_DIR.glob("orderbook_*_linear.csv")),
    }
    return jsonify(files)


@app.post("/api/fetch")
def fetch_data():
    """Download data from Bybit via phandas.fetch_bybit_all."""
    body = request.json or {}
    symbols    = body.get("symbols", ["BTC"])
    timeframe  = body.get("timeframe", "1d")
    start_date = body.get("start_date", "2022-01-01")
    end_date   = body.get("end_date") or None

    try:
        from phandas import fetch_bybit_all
        fetch_bybit_all(
            symbols=symbols,
            timeframe=timeframe,
            start_date=start_date,
            end_date=end_date,
            output_dir=str(DATA_DIR),
            category="linear",
            return_panel=False,
        )
        # check what landed
        files = {
            "ohlcv":         (DATA_DIR / "kline_linear.csv").exists(),
            "funding":       (DATA_DIR / "funding_rate_linear.csv").exists(),
            "open_interest": (DATA_DIR / "open_interest_linear.csv").exists(),
            "orderbook":     any(DATA_DIR.glob("orderbook_*_linear.csv")),
        }
        return jsonify({"ok": True, "files": files})
    except Exception:
        return jsonify({"ok": False, "error": traceback.format_exc()}), 500


@app.post("/api/run")
def run_regime():
    """Run RegimeEngine and return base64 PNG charts + CSV paths."""
    body = request.json or {}

    ref_symbol   = body.get("reference_symbol", "BTC")
    label_cols   = body.get("label_columns", ["trend_regime"])
    chart_symbol = body.get("chart_symbol", ref_symbol)

    use_funding  = body.get("use_funding", True)
    use_oi       = body.get("use_open_interest", True)
    use_orderbook= body.get("use_orderbook", False)

    trend_kw   = body.get("trend_kwargs", {})
    vol_kw     = body.get("vol_kwargs", {})
    breadth_kw = body.get("breadth_kwargs", {})

    try:
        from Regime_detect import RegimeEngine
        from Regime_detect.export import plot_regime_chart, to_csv

        ohlcv = _load_csv("kline_linear.csv")
        if ohlcv is None:
            return jsonify({"ok": False, "error": "kline_linear.csv not found in data/"}), 400

        funding = _load_csv("funding_rate_linear.csv") if use_funding else None
        oi      = _load_csv("open_interest_linear.csv") if use_oi else None

        orderbook = None
        if use_orderbook:
            ob_files = list(DATA_DIR.glob("orderbook_*_linear.csv"))
            if ob_files:
                orderbook = pd.concat(
                    [pd.read_csv(f, parse_dates=["timestamp"]) for f in ob_files],
                    ignore_index=True,
                )

        engine = RegimeEngine(
            reference_symbol=ref_symbol,
            trend_kwargs=trend_kw or None,
            vol_kwargs=vol_kw or None,
            breadth_kwargs=breadth_kw or None,
        )
        result = engine.compute(ohlcv=ohlcv, funding=funding, open_interest=oi, orderbook=orderbook)

        # --- CSV export ---
        csv_path = OUTPUT_DIR / "regime_labels.csv"
        to_csv(result, csv_path)

        # --- charts ---
        charts = {}
        available_cols = result.labels.columns.tolist()
        for col in label_cols:
            if col not in available_cols:
                continue
            fig, ax = plt.subplots(figsize=(14, 5))

            from Regime_detect.export import _BAND_COLOURS
            import matplotlib.patches as mpatches

            df = ohlcv.copy()
            if chart_symbol and "symbol" in df.columns:
                df = df[df["symbol"] == chart_symbol]
            df = df.sort_index()
            close = df["close"].astype(float)

            label_series = result.labels[col].reindex(df.index, method="ffill")

            # build runs
            runs = []
            prev, start_i = None, None
            for i, (ts, lbl) in enumerate(label_series.items()):
                if pd.isna(lbl):
                    if start_i is not None:
                        runs.append({"label": prev, "slice": slice(start_i, i + 1)})
                        start_i = None; prev = None
                    continue
                if lbl != prev:
                    if start_i is not None:
                        runs.append({"label": prev, "slice": slice(start_i, i + 1)})
                    start_i = i; prev = lbl
            if start_i is not None:
                runs.append({"label": prev, "slice": slice(start_i, len(df))})

            unique_labels = sorted({r["label"] for r in runs})
            cmap = {lbl: _BAND_COLOURS[i % len(_BAND_COLOURS)] for i, lbl in enumerate(unique_labels)}

            idx = df.index
            vals = close.values
            for run in runs:
                sl = run["slice"]
                ax.plot(idx[sl], vals[sl], color=cmap[run["label"]], linewidth=1.5)

            import matplotlib.dates as mdates
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            fig.autofmt_xdate(rotation=30)
            ax.set_xlim(idx[0], idx[-1])
            ax.set_ylabel("Close Price")
            sym_str = f" — {chart_symbol}" if chart_symbol else ""
            ax.set_title(f"{col}{sym_str}", fontsize=12, fontweight="bold")
            patches = [mpatches.Patch(color=cmap[l], label=l) for l in unique_labels]
            ax.legend(handles=patches, loc="upper left", fontsize=8, framealpha=0.8)
            ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
            plt.tight_layout()

            charts[col] = _fig_to_b64(fig)

        # stats summary
        stats_out = {}
        for col in label_cols:
            if col in result.stats:
                stats_out[col] = result.stats[col]

        return jsonify({
            "ok": True,
            "charts": charts,
            "stats": stats_out,
            "available_columns": available_cols,
            "csv": str(csv_path),
        })

    except Exception:
        return jsonify({"ok": False, "error": traceback.format_exc()}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=False)
