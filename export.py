"""
Regime export utilities.

Functions
---------
to_csv(result, path, include_features)
    Save regime labels (and optionally features) to CSV.

plot_regime_chart(result, ohlcv, label_column, symbol, output_path, show)
    Close-price line chart coloured by regime — each contiguous run gets its
    own colour segment; legend in upper-left.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

_DEFAULT_OUTPUT_DIR = Path(__file__).parent / "output"


def to_csv(
    result,
    path: str | Path | None = None,
    include_features: bool = False,
) -> Path:
    """
    Write regime labels (and optionally features) to a CSV file.

    Parameters
    ----------
    result          : RegimeResult returned by RegimeEngine.compute()
    path            : output file path (default: 'regime_output.csv')
    include_features: if True, also write all feature columns

    Returns
    -------
    Path of the written file.
    """
    if path is None:
        _DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = _DEFAULT_OUTPUT_DIR / "regime_output.csv"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if include_features:
        out = pd.concat([result.features, result.labels], axis=1)
    else:
        out = result.labels.copy()

    out.to_csv(path)
    print(f"[Regime] Saved → {path.resolve()}  ({len(out)} rows, {len(out.columns)} columns)")
    return path


# ---------------------------------------------------------------------------
# Candlestick + regime band chart
# ---------------------------------------------------------------------------

# Colour palette for up to 8 distinct regime labels
_BAND_COLOURS = [
    "#2196F3",  # blue
    "#F44336",  # red
    "#4CAF50",  # green
    "#FF9800",  # orange
    "#9C27B0",  # purple
    "#00BCD4",  # cyan
    "#FFEB3B",  # yellow
    "#795548",  # brown
]


def plot_regime_chart(
    result,
    ohlcv: pd.DataFrame,
    label_column: str,
    symbol: Optional[str] = None,
    output_path: Optional[str | Path] = None,
    show: bool = True,
    figsize: tuple[int, int] = (16, 6),
    title: Optional[str] = None,
    linewidth: float = 1.5,
) -> None:
    """
    Draw a close-price line chart where each contiguous regime run is
    rendered in a distinct colour.  Legend in the upper-left corner.

    Parameters
    ----------
    result       : RegimeResult from RegimeEngine.compute()
    ohlcv        : OHLCV DataFrame (timestamp index, must have 'close').
                   Multi-symbol DataFrames are filtered to `symbol`.
    label_column : column in result.labels to colour by
                   (e.g. 'trend_regime', 'vol_level', 'breadth_regime').
    symbol       : symbol to plot when ohlcv has a 'symbol' column.
    output_path  : save path (PNG/SVG/PDF); skipped if None.
    show         : call plt.show() when True (default True).
    figsize      : figure size (default (16, 6)).
    title        : chart title; auto-generated if None.
    linewidth    : line thickness (default 1.5).
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import matplotlib.dates as mdates
    except ImportError:
        raise ImportError("matplotlib is required: pip install matplotlib")

    if label_column not in result.labels.columns:
        available = result.labels.columns.tolist()
        raise KeyError(f"'{label_column}' not found. Available: {available}")

    # --- prepare price data ---
    df = ohlcv.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    if symbol and "symbol" in df.columns:
        df = df[df["symbol"] == symbol]
        if df.empty:
            available = ohlcv["symbol"].unique().tolist() if "symbol" in ohlcv.columns else []
            raise ValueError(
                f"No rows found for symbol='{symbol}'. "
                f"Available symbols: {available}"
            )
    df = df.sort_index()

    if df.empty:
        raise ValueError("ohlcv is empty after filtering — nothing to plot.")
    if "close" not in df.columns:
        raise ValueError("ohlcv must have a 'close' column.")

    close = df["close"].astype(float)

    # --- align labels to price index ---
    label_series = result.labels[label_column].reindex(df.index, method="ffill")

    # --- build contiguous runs ---
    runs: list[dict] = []
    prev_label = None
    run_start_idx = None

    for i, (ts, lbl) in enumerate(label_series.items()):
        if pd.isna(lbl):
            if run_start_idx is not None:
                runs.append({"label": prev_label, "slice": slice(run_start_idx, i + 1)})
                run_start_idx = None
                prev_label = None
            continue
        if lbl != prev_label:
            if run_start_idx is not None:
                # overlap by 1 point so segments connect without gaps
                runs.append({"label": prev_label, "slice": slice(run_start_idx, i + 1)})
            run_start_idx = i
            prev_label = lbl
    if run_start_idx is not None:
        runs.append({"label": prev_label, "slice": slice(run_start_idx, len(df))})

    # --- assign colours ---
    unique_labels = sorted({r["label"] for r in runs})
    colour_map = {lbl: _BAND_COLOURS[i % len(_BAND_COLOURS)] for i, lbl in enumerate(unique_labels)}

    # -----------------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)

    close_vals = close.values
    index_vals = df.index

    for run in runs:
        sl = run["slice"]
        colour = colour_map[run["label"]]
        ax.plot(index_vals[sl], close_vals[sl], color=colour, linewidth=linewidth, zorder=3)

    # --- axes formatting ---
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlim(index_vals[0], index_vals[-1])
    ax.set_ylabel("Close Price")

    sym_str = f" — {symbol}" if symbol else ""
    ax.set_title(title or f"{label_column}{sym_str}", fontsize=13, fontweight="bold")

    # --- legend ---
    legend_patches = [
        mpatches.Patch(color=colour_map[lbl], label=lbl)
        for lbl in unique_labels
    ]
    ax.legend(handles=legend_patches, loc="upper left", fontsize=8, framealpha=0.8)

    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.5)

    plt.tight_layout()

    if output_path is None:
        _DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        sym_str_safe = f"_{symbol}" if symbol else ""
        output_path = _DEFAULT_OUTPUT_DIR / f"{label_column}{sym_str_safe}.png"
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"[Regime] Chart saved → {output_path.resolve()}")

    if show:
        plt.show()
    else:
        plt.close(fig)
