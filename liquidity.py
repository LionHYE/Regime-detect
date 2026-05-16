"""
Liquidity Regime
================
Inputs  : OHLCV universe DataFrame (all coins stacked, long format, 'symbol' column)
          and optionally an orderbook snapshot DataFrame.
Outputs : features (dollar-volume, spread proxy, depth) and
          labels   {High Liquidity, Normal Liquidity, Low Liquidity}.

All rolling stats use only past data.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .base import BaseRegime, rolling_percentile, regime_stats


class LiquidityRegime(BaseRegime):
    """
    Rule-based liquidity regime labeling.

    Parameters
    ----------
    dollar_vol_window : int  Rolling window for dollar-volume (default 20)
    pct_window        : int  Rolling window for percentile rank (default 252)
    top_n             : int  Number of top coins to compute breadth liquidity (default 5)
    low_liq_pct       : float  Percentile threshold for Low Liquidity label (default 0.25)
    high_liq_pct      : float  Percentile threshold for High Liquidity label (default 0.75)
    reference_symbol  : str  Symbol to use as primary liquidity gauge when available
    """

    def __init__(
        self,
        dollar_vol_window: int = 20,
        pct_window: int = 252,
        top_n: int = 5,
        low_liq_pct: float = 0.25,
        high_liq_pct: float = 0.75,
        reference_symbol: str = "BTC",
    ):
        self.dollar_vol_window = dollar_vol_window
        self.pct_window = pct_window
        self.top_n = top_n
        self.low_liq_pct = low_liq_pct
        self.high_liq_pct = high_liq_pct
        self.reference_symbol = reference_symbol

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _spread_proxy(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """
        Corwin-Schultz (2012) high-low spread estimator.
        Approximates bid-ask spread from daily high/low ratios.
        Negative values are clamped to 0 (theory: only valid ≥0).
        """
        beta = (np.log(high / low) ** 2).rolling(2, min_periods=2).sum()
        gamma = np.log(
            pd.concat([high, high.shift(1)], axis=1).max(axis=1) /
            pd.concat([low, low.shift(1)], axis=1).min(axis=1)
        ) ** 2

        k2 = (np.sqrt(2) - 1) / (3 - 2 * np.sqrt(2))
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2)) - np.sqrt(gamma / (3 - 2 * np.sqrt(2)))

        spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
        return spread.clip(lower=0)

    def _orderbook_depth(self, orderbook: pd.DataFrame, timestamp: pd.Index) -> pd.Series:
        """
        Aggregate orderbook depth (total bid + ask notional) aligned to a daily timestamp index.
        Returns NaN if orderbook is not provided or cannot be aligned.
        """
        if orderbook is None or orderbook.empty:
            return pd.Series(np.nan, index=timestamp)

        ob = orderbook.copy()
        ob["timestamp"] = pd.to_datetime(ob["timestamp"])
        ob["notional"] = ob["price"] * ob["amount"]

        daily_depth = (
            ob.groupby(ob["timestamp"].dt.normalize())["notional"]
            .sum()
            .rename("orderbook_depth")
        )
        return daily_depth.reindex(timestamp)

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def compute(
        self,
        ohlcv: pd.DataFrame,
        orderbook: pd.DataFrame | None = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Parameters
        ----------
        ohlcv    : long-format DataFrame with [open, high, low, close, volume, symbol],
                   timestamp index.  Multiple symbols OK.
        orderbook: optional snapshot DataFrame with [price, amount, side, timestamp, symbol].

        Returns
        -------
        features, labels, stats
        """
        df = ohlcv.copy().sort_index()

        # --- try to find the reference symbol for primary liquidity gauge ---
        symbols = df["symbol"].unique() if "symbol" in df.columns else []
        ref_sym = self.reference_symbol if self.reference_symbol in symbols else (symbols[0] if len(symbols) else None)

        if ref_sym:
            ref_df = df[df["symbol"] == ref_sym].copy()
        else:
            ref_df = df.copy()

        close = ref_df["close"].astype(float)
        high = ref_df["high"].astype(float)
        low = ref_df["low"].astype(float)
        volume = ref_df["volume"].astype(float)

        feat = pd.DataFrame(index=ref_df.index)

        # --- raw features ---
        feat["dollar_volume"] = close * volume
        feat["dollar_volume_ma"] = (
            feat["dollar_volume"].rolling(self.dollar_vol_window, min_periods=self.dollar_vol_window // 2).mean()
        )
        feat["volume_ma"] = volume.rolling(self.dollar_vol_window, min_periods=self.dollar_vol_window // 2).mean()
        feat["spread_proxy"] = self._spread_proxy(high, low, close)
        feat["turnover"] = volume / volume.rolling(self.dollar_vol_window, min_periods=self.dollar_vol_window // 2).mean()

        # orderbook depth (optional)
        feat["orderbook_depth"] = self._orderbook_depth(orderbook, ref_df.index)

        # universe-wide breadth liquidity (top-N by avg dollar volume)
        if "symbol" in df.columns and len(symbols) > 1:
            sym_dvol = (
                df.assign(dvol=df["close"] * df["volume"])
                .groupby("symbol")["dvol"]
                .mean()
                .nlargest(self.top_n)
                .index.tolist()
            )
            top_n_df = df[df["symbol"].isin(sym_dvol)]
            breadth_dvol = (
                top_n_df.groupby(top_n_df.index).apply(
                    lambda g: (g["close"] * g["volume"]).sum()
                )
            )
            feat["breadth_dollar_vol"] = breadth_dvol.reindex(ref_df.index)
        else:
            feat["breadth_dollar_vol"] = feat["dollar_volume"]

        # --- percentile features ---
        feat["dollar_vol_pct"] = rolling_percentile(feat["dollar_volume_ma"], self.pct_window)
        feat["volume_pct"] = rolling_percentile(feat["volume_ma"], self.pct_window)
        feat["spread_pct"] = rolling_percentile(feat["spread_proxy"], self.pct_window)
        if feat["orderbook_depth"].notna().sum() > 10:
            feat["depth_pct"] = rolling_percentile(feat["orderbook_depth"], self.pct_window)
        else:
            feat["depth_pct"] = np.nan

        # composite: average available liquidity signals (higher = more liquid)
        liq_signals = ["dollar_vol_pct", "volume_pct"]
        # spread is inverted (higher spread = lower liquidity)
        feat["spread_inv_pct"] = 1 - feat["spread_pct"]
        liq_signals.append("spread_inv_pct")
        if feat["depth_pct"].notna().sum() > 10:
            liq_signals.append("depth_pct")
        feat["liquidity_composite"] = feat[liq_signals].mean(axis=1)

        # --- labels ---
        liq_label = pd.Series("Normal Liquidity", index=ref_df.index)
        liq_label[feat["liquidity_composite"] <= self.low_liq_pct] = "Low Liquidity"
        liq_label[feat["liquidity_composite"] >= self.high_liq_pct] = "High Liquidity"

        labels = pd.DataFrame(index=ref_df.index)
        labels["liquidity_regime"] = liq_label

        stats = regime_stats(labels["liquidity_regime"])

        return feat, labels, stats
