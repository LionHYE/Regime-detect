"""
Trend Regime
============
Inputs  : OHLCV DataFrame for a reference asset (typically BTC or the universe leader).
Outputs : features (raw + percentile) and labels {Bull Trend, Bear Trend, Sideways / Chop}.

All rolling statistics use only past data (min_periods enforced, no shift leakage).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .base import BaseRegime, rolling_percentile, regime_stats


class TrendRegime(BaseRegime):
    """
    Rule-based trend regime labeling.

    Parameters
    ----------
    ma_fast : int   MA period for fast moving average (default 50)
    ma_slow : int   MA period for slow MA / golden-cross anchor (default 200)
    adx_period : int  ATR/ADX smoothing window (default 14)
    return_window : int  Look-back window for momentum return (default 30)
    slope_window : int  Window to estimate MA slope via linear regression (default 20)
    pct_window : int   Rolling window for percentile rank features (default 252)
    breakout_window : int  N-day high/low channel for breakout score (default 20)
    """

    def __init__(
        self,
        ma_fast: int = 50,
        ma_slow: int = 200,
        adx_period: int = 14,
        return_window: int = 30,
        slope_window: int = 20,
        pct_window: int = 252,
        breakout_window: int = 20,
    ):
        self.ma_fast = ma_fast
        self.ma_slow = ma_slow
        self.adx_period = adx_period
        self.return_window = return_window
        self.slope_window = slope_window
        self.pct_window = pct_window
        self.breakout_window = breakout_window

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _adx(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """Wilder-smoothed ADX (no lookahead)."""
        n = self.adx_period
        prev_close = close.shift(1)

        tr = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        up_move = high - high.shift(1)
        dn_move = low.shift(1) - low

        plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)

        def wilder(arr: np.ndarray, period: int) -> np.ndarray:
            out = np.full(len(arr), np.nan)
            start = period - 1
            if start >= len(arr):
                return out
            out[start] = arr[:period].sum()
            for i in range(start + 1, len(arr)):
                out[i] = out[i - 1] - out[i - 1] / period + arr[i]
            return out

        tr_arr = tr.to_numpy(dtype=float)
        pdm_arr = plus_dm.astype(float)
        ndm_arr = minus_dm.astype(float)

        atr_s = wilder(tr_arr, n)
        pdm_s = wilder(pdm_arr, n)
        ndm_s = wilder(ndm_arr, n)

        with np.errstate(divide="ignore", invalid="ignore"):
            pdi = np.where(atr_s > 0, 100 * pdm_s / atr_s, 0.0)
            ndi = np.where(atr_s > 0, 100 * ndm_s / atr_s, 0.0)
            dx = np.where((pdi + ndi) > 0, 100 * np.abs(pdi - ndi) / (pdi + ndi), 0.0)

        adx_arr = wilder(dx, n)
        return pd.Series(adx_arr, index=close.index, name="adx")

    def _ma_slope(self, series: pd.Series) -> pd.Series:
        """Linear-regression slope of log(price) over slope_window bars (annualised)."""
        w = self.slope_window

        def _slope(x: np.ndarray) -> float:
            if np.any(~np.isfinite(x)):
                return np.nan
            t = np.arange(len(x), dtype=float)
            return float(np.polyfit(t, np.log(x), 1)[0])

        raw_slope = series.rolling(w, min_periods=w // 2).apply(_slope, raw=True)
        return raw_slope * 252  # annualised log-return slope

    def _breakout_score(self, close: pd.Series, high: pd.Series, low: pd.Series) -> pd.Series:
        """
        Position of today's close within the N-day high/low channel → [−1, 1].
        +1 = new high breakout, −1 = new low breakout.
        Uses shift(1) so today's bar is not included in the channel.
        """
        w = self.breakout_window
        roll_high = high.shift(1).rolling(w, min_periods=w // 2).max()
        roll_low = low.shift(1).rolling(w, min_periods=w // 2).min()
        channel = roll_high - roll_low
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(channel > 0, 2 * (close - roll_low) / channel - 1, 0.0)
        return pd.Series(score, index=close.index, name="breakout_score")

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def compute(
        self,
        ohlcv: pd.DataFrame,
        symbol: str | None = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Parameters
        ----------
        ohlcv : DataFrame with columns [open, high, low, close, volume],
                indexed by timestamp (DatetimeIndex or sortable string index).
                If the DataFrame contains multiple symbols pass `symbol` to filter.
        symbol : optional filter applied to a 'symbol' column.

        Returns
        -------
        features : DataFrame indexed by timestamp
        labels   : DataFrame with column 'trend_regime'
        stats    : dict with per-label statistics
        """
        df = ohlcv.copy()
        if symbol and "symbol" in df.columns:
            df = df[df["symbol"] == symbol]
        df = df.sort_index()

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        feat = pd.DataFrame(index=df.index)

        # --- raw features ---
        feat["ma_fast"] = close.ewm(span=self.ma_fast, adjust=False, min_periods=self.ma_fast // 2).mean()
        feat["ma_slow"] = close.ewm(span=self.ma_slow, adjust=False, min_periods=self.ma_slow // 2).mean()
        feat["above_ma_slow"] = (close > feat["ma_slow"]).astype(float)
        feat["golden_cross"] = (feat["ma_fast"] > feat["ma_slow"]).astype(float)
        feat[f"return_{self.return_window}d"] = close.pct_change(self.return_window)
        feat["adx"] = self._adx(high, low, close)
        feat["ma_slope"] = self._ma_slope(close)
        feat["breakout_score"] = self._breakout_score(close, high, low)

        # --- percentile features ---
        feat["adx_pct"] = rolling_percentile(feat["adx"], self.pct_window)
        feat["return_pct"] = rolling_percentile(feat[f"return_{self.return_window}d"], self.pct_window)
        feat["slope_pct"] = rolling_percentile(feat["ma_slope"], self.pct_window)
        feat["breakout_pct"] = rolling_percentile(feat["breakout_score"], self.pct_window)

        # --- trend strength composite ---
        # average the percentile signals into a composite [0,1]
        strength_cols = ["adx_pct", "return_pct", "slope_pct", "breakout_pct"]
        feat["trend_strength"] = feat[strength_cols].mean(axis=1)

        # --- labels ---
        labels = pd.DataFrame(index=df.index)

        bull = feat["above_ma_slow"].astype(bool) & (feat[f"return_{self.return_window}d"] > 0)
        bear = ~feat["above_ma_slow"].astype(bool) & (feat[f"return_{self.return_window}d"] < 0)

        trend_label = pd.Series("Sideways / Chop", index=df.index)
        trend_label[bull] = "Bull Trend"
        trend_label[bear] = "Bear Trend"
        labels["trend_regime"] = trend_label

        # optional sub-label: strength bucket
        strength_label = pd.cut(
            feat["trend_strength"],
            bins=[-np.inf, 0.33, 0.66, np.inf],
            labels=["Low", "Medium", "High"],
        )
        labels["trend_strength_bucket"] = strength_label

        stats = regime_stats(labels["trend_regime"])

        return feat, labels, stats
