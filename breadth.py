"""
Breadth / Market Structure Regime
==================================
Inputs  : universe OHLCV DataFrame (all coins, long format, 'symbol' column).
Outputs : features (advance-decline, BTC dominance, correlation, PCA) and
          labels   {Broad Risk-On, BTC-led Market, Alt Season,
                    Risk-Off, High Correlation Panic}.

All rolling stats use only past data.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .base import BaseRegime, rolling_percentile, regime_stats


class BreadthRegime(BaseRegime):
    """
    Rule-based breadth / market-structure regime labeling.

    Parameters
    ----------
    ma_window          : int    MA window for above-MA breadth (default 50)
    pct_window         : int    Rolling window for percentile rank (default 252)
    corr_window        : int    Rolling window for pairwise correlation (default 30)
    pca_window         : int    Rolling window for PCA PC1 explained variance (default 60)
    btc_symbol         : str    Symbol treated as BTC (default 'BTC')
    risk_on_thresh     : float  Min fraction above MA50 for Broad Risk-On (default 0.70)
    risk_off_thresh    : float  Max fraction above MA50 for Risk-Off (default 0.30)
    alt_season_thresh  : float  Alt/BTC relative perf threshold for Alt Season (default 0.05)
    panic_corr_thresh  : float  Average pairwise corr threshold for Panic (default 0.85)
    """

    def __init__(
        self,
        ma_window: int = 50,
        pct_window: int = 252,
        corr_window: int = 30,
        pca_window: int = 60,
        btc_symbol: str = "BTC",
        risk_on_thresh: float = 0.70,
        risk_off_thresh: float = 0.30,
        alt_season_thresh: float = 0.05,
        panic_corr_thresh: float = 0.85,
    ):
        self.ma_window = ma_window
        self.pct_window = pct_window
        self.corr_window = corr_window
        self.pca_window = pca_window
        self.btc_symbol = btc_symbol
        self.risk_on_thresh = risk_on_thresh
        self.risk_off_thresh = risk_off_thresh
        self.alt_season_thresh = alt_season_thresh
        self.panic_corr_thresh = panic_corr_thresh

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _returns_wide(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Pivot close prices to wide, compute log returns."""
        if "symbol" in ohlcv.columns:
            wide = ohlcv.pivot_table(index=ohlcv.index, columns="symbol", values="close")
        else:
            wide = ohlcv[["close"]]
        return np.log(wide / wide.shift(1))

    def _above_ma_fraction(self, ohlcv: pd.DataFrame) -> pd.Series:
        """Fraction of symbols whose close is above their MA(ma_window)."""
        if "symbol" not in ohlcv.columns:
            return pd.Series(np.nan, index=ohlcv.index)
        wide_close = ohlcv.pivot_table(index=ohlcv.index, columns="symbol", values="close")
        ma = wide_close.ewm(span=self.ma_window, adjust=False, min_periods=self.ma_window // 2).mean()
        above = (wide_close > ma).astype(float)
        return above.mean(axis=1)

    def _advance_decline(self, returns_wide: pd.DataFrame) -> pd.Series:
        """Daily advance-decline ratio: #advancing / #total."""
        advancing = (returns_wide > 0).sum(axis=1)
        total = returns_wide.notna().sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(total > 0, advancing / total, np.nan)

    def _avg_pairwise_corr(self, returns_wide: pd.DataFrame) -> pd.Series:
        """Rolling average pairwise correlation across all column pairs."""
        result = []
        cols = returns_wide.columns.tolist()
        idx = returns_wide.index

        if len(cols) < 2:
            return pd.Series(np.nan, index=idx)

        for i in range(len(idx)):
            if i < self.corr_window:
                result.append(np.nan)
                continue
            window_df = returns_wide.iloc[i - self.corr_window: i]
            corr_mat = window_df.corr()
            # upper triangle (excluding diagonal)
            upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
            vals = upper.values.flatten()
            vals = vals[np.isfinite(vals)]
            result.append(float(np.mean(vals)) if len(vals) > 0 else np.nan)

        return pd.Series(result, index=idx, name="avg_pairwise_corr")

    def _pca_pc1_variance(self, returns_wide: pd.DataFrame) -> pd.Series:
        """Rolling PCA PC1 explained variance ratio."""
        from numpy.linalg import svd

        result = []
        idx = returns_wide.index

        for i in range(len(idx)):
            if i < self.pca_window:
                result.append(np.nan)
                continue
            window = returns_wide.iloc[i - self.pca_window: i].dropna(axis=1)
            if window.shape[1] < 2 or window.shape[0] < 2:
                result.append(np.nan)
                continue
            X = window.values
            X = X - X.mean(axis=0)
            try:
                _, s, _ = svd(X, full_matrices=False)
                total_var = (s ** 2).sum()
                result.append(float(s[0] ** 2 / total_var) if total_var > 0 else np.nan)
            except Exception:
                result.append(np.nan)

        return pd.Series(result, index=idx, name="pca_pc1_var")

    def _btc_dominance_change(self, ohlcv: pd.DataFrame) -> pd.Series:
        """
        BTC market-cap proxy dominance change:
        BTC_close / sum(all_close), differenced.
        Positive → BTC gaining dominance.
        """
        if "symbol" not in ohlcv.columns or self.btc_symbol not in ohlcv["symbol"].unique():
            return pd.Series(np.nan, index=ohlcv.index.unique())

        wide = ohlcv.pivot_table(index=ohlcv.index, columns="symbol", values="close")
        if self.btc_symbol not in wide.columns:
            return pd.Series(np.nan, index=wide.index)

        btc_dom = wide[self.btc_symbol] / wide.sum(axis=1)
        return btc_dom.diff()

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def compute(
        self,
        ohlcv: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Parameters
        ----------
        ohlcv : long-format DataFrame with [open, high, low, close, volume, symbol],
                timestamp index.

        Returns
        -------
        features, labels, stats
        """
        df = ohlcv.copy().sort_index()
        symbols = df["symbol"].unique().tolist() if "symbol" in df.columns else []

        returns_wide = self._returns_wide(df)
        ref_idx = returns_wide.index

        feat = pd.DataFrame(index=ref_idx)

        # --- raw features ---
        feat["frac_above_ma"] = self._above_ma_fraction(df).reindex(ref_idx)
        feat["advance_decline"] = pd.Series(
            self._advance_decline(returns_wide), index=ref_idx
        )
        feat["avg_pairwise_corr"] = self._avg_pairwise_corr(returns_wide)
        feat["pca_pc1_var"] = self._pca_pc1_variance(returns_wide)
        feat["btc_dom_change"] = self._btc_dominance_change(df).reindex(ref_idx)

        # equal-weight universe index return vs BTC (alt outperformance)
        eq_ret = returns_wide.mean(axis=1)
        if self.btc_symbol in returns_wide.columns:
            btc_ret = returns_wide[self.btc_symbol]
            feat["alt_vs_btc"] = eq_ret - btc_ret
        else:
            feat["alt_vs_btc"] = np.nan

        feat["eq_weight_return"] = eq_ret

        # cross-sectional dispersion (std of cross-section returns)
        feat["cs_dispersion"] = returns_wide.std(axis=1)

        # --- percentile features ---
        feat["frac_above_ma_pct"] = rolling_percentile(feat["frac_above_ma"], self.pct_window)
        feat["adv_decl_pct"] = rolling_percentile(feat["advance_decline"], self.pct_window)
        feat["corr_pct"] = rolling_percentile(feat["avg_pairwise_corr"], self.pct_window)
        feat["pca_pc1_pct"] = rolling_percentile(feat["pca_pc1_var"], self.pct_window)
        feat["alt_vs_btc_pct"] = rolling_percentile(feat["alt_vs_btc"], self.pct_window)
        feat["dispersion_pct"] = rolling_percentile(feat["cs_dispersion"], self.pct_window)

        # --- labels ---
        labels = pd.DataFrame(index=ref_idx)

        broad_risk_on = feat["frac_above_ma"] >= self.risk_on_thresh
        risk_off = feat["frac_above_ma"] <= self.risk_off_thresh
        alt_season = (
            feat["alt_vs_btc"].rolling(7, min_periods=3).mean() >= self.alt_season_thresh
        ) & (~risk_off)
        btc_led = (feat["btc_dom_change"] > 0) & (~risk_off) & (~broad_risk_on)
        panic = feat["avg_pairwise_corr"] >= self.panic_corr_thresh

        # priority: panic > risk_off > alt_season > btc_led > broad_risk_on > neutral
        breadth_label = pd.Series("Neutral", index=ref_idx)
        breadth_label[broad_risk_on] = "Broad Risk-On"
        breadth_label[btc_led] = "BTC-led Market"
        breadth_label[alt_season] = "Alt Season"
        breadth_label[risk_off] = "Risk-Off"
        breadth_label[panic] = "High Correlation Panic"

        labels["breadth_regime"] = breadth_label

        stats = regime_stats(labels["breadth_regime"])

        return feat, labels, stats
