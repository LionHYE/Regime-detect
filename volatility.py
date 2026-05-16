"""
Volatility Regime
=================
Inputs  : OHLCV DataFrame (single asset, typically universe leader or BTC).
Outputs : features (realized vol, ATR, range percentiles) and
          labels   {Low Vol, Normal Vol, High Vol, Vol Expansion, Vol Compression}.

All rolling statistics use only past data.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .base import BaseRegime, rolling_percentile, regime_stats


class VolatilityRegime(BaseRegime):
    """
    Rule-based volatility regime labeling.

    Parameters
    ----------
    short_vol_window : int  Realized-vol window for short-term (default 20)
    long_vol_window  : int  Realized-vol window for long-term (default 30)
    atr_period       : int  ATR window (default 14)
    pct_window       : int  Rolling window for percentile rank (default 252)
    expansion_ratio  : float  Short/long vol ratio threshold for expansion (default 1.3)
    compression_ratio: float  Short/long vol ratio threshold for compression (default 0.75)
    low_vol_pct      : float  Percentile below which we label Low Vol (default 0.25)
    high_vol_pct     : float  Percentile above which we label High Vol (default 0.75)
    """

    def __init__(
        self,
        short_vol_window: int = 20,
        long_vol_window: int = 30,
        atr_period: int = 14,
        pct_window: int = 252,
        expansion_ratio: float = 1.3,
        compression_ratio: float = 0.75,
        low_vol_pct: float = 0.25,
        high_vol_pct: float = 0.75,
    ):
        self.short_vol_window = short_vol_window
        self.long_vol_window = long_vol_window
        self.atr_period = atr_period
        self.pct_window = pct_window
        self.expansion_ratio = expansion_ratio
        self.compression_ratio = compression_ratio
        self.low_vol_pct = low_vol_pct
        self.high_vol_pct = high_vol_pct

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _realized_vol(self, close: pd.Series, window: int) -> pd.Series:
        """Annualised realised volatility (log-return std × √252)."""
        log_ret = np.log(close / close.shift(1))
        return log_ret.rolling(window, min_periods=window // 2).std() * np.sqrt(252)

    def _atr(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """Average True Range (Wilder smoothing)."""
        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        return tr.rolling(self.atr_period, min_periods=self.atr_period // 2).mean()

    def _intraday_range(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """Intraday range normalised by prior close."""
        return (high - low) / close.shift(1)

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
        ohlcv  : DataFrame with [open, high, low, close, volume], timestamp index.
        symbol : optional filter on a 'symbol' column.

        Returns
        -------
        features, labels, stats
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
        feat["rv_short"] = self._realized_vol(close, self.short_vol_window)
        feat["rv_long"] = self._realized_vol(close, self.long_vol_window)
        feat["atr"] = self._atr(high, low, close)
        feat["atr_pct_of_price"] = feat["atr"] / close
        feat["intraday_range"] = self._intraday_range(high, low, close)
        with np.errstate(divide="ignore", invalid="ignore"):
            feat["vol_ratio"] = feat["rv_short"] / feat["rv_long"]

        # --- percentile features ---
        feat["rv_short_pct"] = rolling_percentile(feat["rv_short"], self.pct_window)
        feat["rv_long_pct"] = rolling_percentile(feat["rv_long"], self.pct_window)
        feat["atr_pct"] = rolling_percentile(feat["atr_pct_of_price"], self.pct_window)
        feat["range_pct"] = rolling_percentile(feat["intraday_range"], self.pct_window)

        # --- vol-level label (primary) ---
        vol_level = pd.Series("Normal Vol", index=df.index)
        vol_level[feat["rv_short_pct"] <= self.low_vol_pct] = "Low Vol"
        vol_level[feat["rv_short_pct"] >= self.high_vol_pct] = "High Vol"

        # --- vol-regime label (expansion / compression) ---
        vol_regime = pd.Series("Neutral", index=df.index)
        vol_regime[feat["vol_ratio"] >= self.expansion_ratio] = "Vol Expansion"
        vol_regime[feat["vol_ratio"] <= self.compression_ratio] = "Vol Compression"

        labels = pd.DataFrame(index=df.index)
        labels["vol_level"] = vol_level
        labels["vol_regime"] = vol_regime

        stats = {
            "vol_level": regime_stats(labels["vol_level"]),
            "vol_regime": regime_stats(labels["vol_regime"]),
        }

        return feat, labels, stats
