"""
Funding / Leverage Regime
=========================
Inputs  : funding_rate DataFrame (8h or daily, long format, 'symbol' column),
          open_interest DataFrame (daily, long format),
          optionally OHLCV for price-vs-funding divergence.
Outputs : features and labels {High Positive Funding, Neutral Funding,
          Negative Funding, Crowded Long, Crowded Short}.

All rolling stats use only past data.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .base import BaseRegime, rolling_percentile, regime_stats


class FundingRegime(BaseRegime):
    """
    Rule-based funding / leverage-crowding regime labeling.

    Parameters
    ----------
    pct_window          : int    Rolling window for percentile rank (default 252, in daily bars)
    funding_resample    : str    Resample rule to collapse 8h funding to daily (default 'D')
    oi_growth_window    : int    Window for OI growth rate (default 7)
    crowded_long_pct    : float  Funding pct threshold above which Crowded Long fires (default 0.80)
    crowded_short_pct   : float  Funding pct threshold below which Crowded Short fires (default 0.20)
    high_funding_pct    : float  Funding pct threshold for High Positive Funding (default 0.70)
    neg_funding_pct     : float  Funding pct threshold for Negative Funding (default 0.30)
    divergence_window   : int    Window for funding×price divergence (default 14)
    """

    def __init__(
        self,
        pct_window: int = 252,
        funding_resample: str = "D",
        oi_growth_window: int = 7,
        crowded_long_pct: float = 0.80,
        crowded_short_pct: float = 0.20,
        high_funding_pct: float = 0.70,
        neg_funding_pct: float = 0.30,
        divergence_window: int = 14,
    ):
        self.pct_window = pct_window
        self.funding_resample = funding_resample
        self.oi_growth_window = oi_growth_window
        self.crowded_long_pct = crowded_long_pct
        self.crowded_short_pct = crowded_short_pct
        self.high_funding_pct = high_funding_pct
        self.neg_funding_pct = neg_funding_pct
        self.divergence_window = divergence_window

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _resample_funding(self, funding: pd.DataFrame) -> pd.DataFrame:
        """Aggregate 8h funding rates to daily: sum per symbol."""
        funding = funding.copy()
        funding.index = pd.to_datetime(funding.index)
        if "symbol" in funding.columns:
            return (
                funding.groupby("symbol")
                .apply(lambda g: g["funding_rate"].resample(self.funding_resample).sum())
                .T
            )
        funding.index = funding.index.normalize()
        return funding.resample(self.funding_resample).sum()

    def _align_series(self, df: pd.DataFrame, ref_index: pd.Index) -> pd.DataFrame:
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        ref_index = pd.to_datetime(ref_index)
        return df.reindex(ref_index, method="ffill")

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def compute(
        self,
        funding: pd.DataFrame,
        open_interest: pd.DataFrame | None = None,
        ohlcv: pd.DataFrame | None = None,
        symbols: list[str] | None = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Parameters
        ----------
        funding      : DataFrame with [funding_rate, symbol], timestamp index.
                       Accepts 8h or daily granularity.
        open_interest: optional DataFrame with [open_interest, symbol], daily.
        ohlcv        : optional OHLCV for price-vs-funding divergence signal.
        symbols      : optional list of symbols to include in universe average.

        Returns
        -------
        features, labels, stats
        """
        fr = funding.copy()
        fr.index = pd.to_datetime(fr.index)

        # --- build daily funding per symbol ---
        if "symbol" in fr.columns:
            # pivot to wide, one column per symbol
            daily_wide = (
                fr.groupby("symbol")["funding_rate"]
                .resample(self.funding_resample)
                .sum()
                .unstack(level=0)
            )
        else:
            daily_wide = fr[["funding_rate"]].resample(self.funding_resample).sum()
            daily_wide.columns = ["funding_rate"]

        if symbols:
            available = [s for s in symbols if s in daily_wide.columns]
            if available:
                daily_wide = daily_wide[available]

        # universe average funding
        feat = pd.DataFrame(index=daily_wide.index)
        feat["avg_funding"] = daily_wide.mean(axis=1)
        feat["funding_dispersion"] = daily_wide.std(axis=1)

        # per-symbol stats (first available as primary)
        primary_sym = daily_wide.columns[0]
        feat["primary_funding"] = daily_wide[primary_sym]

        # --- open interest ---
        if open_interest is not None and not open_interest.empty:
            oi = open_interest.copy()
            oi.index = pd.to_datetime(oi.index)
            if "symbol" in oi.columns:
                oi_wide = oi.pivot_table(index=oi.index, columns="symbol", values="open_interest")
            else:
                oi_wide = oi[["open_interest"]]

            if symbols:
                oi_cols = [s for s in symbols if s in oi_wide.columns]
                if oi_cols:
                    oi_wide = oi_wide[oi_cols]

            oi_total = oi_wide.sum(axis=1).reindex(feat.index, method="ffill")
            feat["total_oi"] = oi_total
            feat["oi_growth"] = oi_total.pct_change(self.oi_growth_window)
        else:
            feat["total_oi"] = np.nan
            feat["oi_growth"] = np.nan

        # --- price-vs-funding divergence ---
        if ohlcv is not None and not ohlcv.empty:
            price_df = ohlcv.copy()
            price_df.index = pd.to_datetime(price_df.index)
            if "symbol" in price_df.columns and primary_sym in price_df["symbol"].unique():
                px = price_df[price_df["symbol"] == primary_sym]["close"].astype(float)
            else:
                px = price_df["close"].astype(float)
            px_daily = px.resample("D").last().reindex(feat.index, method="ffill")
            px_ret = px_daily.pct_change(self.divergence_window)
            fund_cum = feat["avg_funding"].rolling(self.divergence_window, min_periods=1).sum()
            feat["funding_price_divergence"] = fund_cum - px_ret
        else:
            feat["funding_price_divergence"] = np.nan

        # --- percentile features ---
        feat["avg_funding_pct"] = rolling_percentile(feat["avg_funding"], self.pct_window)
        feat["primary_funding_pct"] = rolling_percentile(feat["primary_funding"], self.pct_window)
        if feat["oi_growth"].notna().sum() > 10:
            feat["oi_growth_pct"] = rolling_percentile(feat["oi_growth"], self.pct_window)
        else:
            feat["oi_growth_pct"] = np.nan
        if feat["funding_price_divergence"].notna().sum() > 10:
            feat["divergence_pct"] = rolling_percentile(feat["funding_price_divergence"], self.pct_window)
        else:
            feat["divergence_pct"] = np.nan

        # --- labels ---
        labels = pd.DataFrame(index=feat.index)

        # funding level
        funding_label = pd.Series("Neutral Funding", index=feat.index)
        funding_label[feat["avg_funding_pct"] >= self.high_funding_pct] = "High Positive Funding"
        funding_label[feat["avg_funding_pct"] <= self.neg_funding_pct] = "Negative Funding"
        labels["funding_level"] = funding_label

        # leverage crowding
        crowd_label = pd.Series("Neutral", index=feat.index)
        crowd_long_cond = feat["avg_funding_pct"] >= self.crowded_long_pct
        crowd_short_cond = feat["avg_funding_pct"] <= self.crowded_short_pct
        # amplify with OI growth if available
        if feat["oi_growth_pct"].notna().sum() > 10:
            crowd_long_cond = crowd_long_cond & (feat["oi_growth_pct"] >= 0.5)
            crowd_short_cond = crowd_short_cond & (feat["oi_growth_pct"] >= 0.5)
        crowd_label[crowd_long_cond] = "Crowded Long"
        crowd_label[crowd_short_cond] = "Crowded Short"
        labels["leverage_crowding"] = crowd_label

        stats = {
            "funding_level": regime_stats(labels["funding_level"]),
            "leverage_crowding": regime_stats(labels["leverage_crowding"]),
        }

        return feat, labels, stats
