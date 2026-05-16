"""
RegimeEngine — top-level orchestrator for Phase 1 rule-based regime labeling.

Usage
-----
    from Regime_detect import RegimeEngine

    engine = RegimeEngine(reference_symbol="BTC")
    result = engine.compute(
        ohlcv=ohlcv_df,
        funding=funding_df,
        open_interest=oi_df,
        orderbook=orderbook_df,
    )

    result.features       # pd.DataFrame — all raw + percentile features
    result.labels         # pd.DataFrame — one column per regime axis
    result.stats          # dict — coverage / duration / switching per label
    result.dashboard()    # prints a summary table to console
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .trend import TrendRegime
from .volatility import VolatilityRegime
from .liquidity import LiquidityRegime
from .funding import FundingRegime
from .breadth import BreadthRegime


@dataclass
class RegimeResult:
    """Container returned by RegimeEngine.compute()."""

    features: pd.DataFrame
    labels: pd.DataFrame
    stats: Dict[str, dict]
    _module_features: Dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    _module_labels: Dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------
    # convenience accessors
    # ------------------------------------------------------------------

    def module_features(self, name: str) -> pd.DataFrame:
        """Raw features from a specific sub-module: 'trend','volatility','liquidity','funding','breadth'."""
        return self._module_features.get(name, pd.DataFrame())

    def module_labels(self, name: str) -> pd.DataFrame:
        """Labels from a specific sub-module."""
        return self._module_labels.get(name, pd.DataFrame())

    def filter_by_regime(self, column: str, label: str) -> pd.DataFrame:
        """Return the label DataFrame filtered to rows where column == label."""
        if column not in self.labels.columns:
            raise KeyError(f"'{column}' not in regime labels. Available: {self.labels.columns.tolist()}")
        return self.labels[self.labels[column] == label]

    def time_series(self, label_column: str) -> pd.Series:
        """Return the label time series for a given column."""
        return self.labels[label_column]

    def dashboard(self, label_columns: list[str] | None = None) -> None:
        """Print a formatted summary of coverage, duration, and switch frequency."""
        print("\n" + "=" * 70)
        print("  REGIME DASHBOARD — Phase 1 Rule-Based Labels")
        print("=" * 70)

        cols = label_columns or self.labels.columns.tolist()
        for col in cols:
            if col not in self.labels.columns:
                continue
            col_stats = self.stats.get(col, {})
            print(f"\n  [{col}]")
            print(f"  {'Label':<30} {'Coverage':>9} {'Avg Dur':>9} {'Episodes':>9} {'Switch/Bar':>11}")
            print("  " + "-" * 70)
            for label, s in sorted(col_stats.items()):
                print(
                    f"  {label:<30} "
                    f"{s['coverage_ratio']:>8.1%} "
                    f"{s['avg_duration_bars']:>8.1f}d "
                    f"{s['n_episodes']:>8} "
                    f"{s['switch_freq_per_bar']:>10.4f}"
                )
        print("\n" + "=" * 70 + "\n")


class RegimeEngine:
    """
    Orchestrates all five regime sub-modules and returns a unified RegimeResult.

    Parameters
    ----------
    reference_symbol : str   Symbol used as the trend/vol/liquidity anchor (default 'BTC').
                             Falls back to the first available symbol if not found.
    trend_kwargs     : dict  Forwarded to TrendRegime.__init__
    vol_kwargs       : dict  Forwarded to VolatilityRegime.__init__
    liq_kwargs       : dict  Forwarded to LiquidityRegime.__init__
    funding_kwargs   : dict  Forwarded to FundingRegime.__init__
    breadth_kwargs   : dict  Forwarded to BreadthRegime.__init__
    """

    def __init__(
        self,
        reference_symbol: str = "BTC",
        trend_kwargs: dict | None = None,
        vol_kwargs: dict | None = None,
        liq_kwargs: dict | None = None,
        funding_kwargs: dict | None = None,
        breadth_kwargs: dict | None = None,
    ):
        self.reference_symbol = reference_symbol

        self._trend = TrendRegime(**(trend_kwargs or {}))
        self._vol = VolatilityRegime(**(vol_kwargs or {}))
        self._liq = LiquidityRegime(
            reference_symbol=reference_symbol,
            **(liq_kwargs or {}),
        )
        self._funding = FundingRegime(**(funding_kwargs or {}))
        self._breadth = BreadthRegime(
            btc_symbol=reference_symbol,
            **(breadth_kwargs or {}),
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _pick_reference(self, ohlcv: pd.DataFrame) -> str:
        symbols = ohlcv["symbol"].unique().tolist() if "symbol" in ohlcv.columns else []
        if self.reference_symbol in symbols:
            return self.reference_symbol
        if symbols:
            warnings.warn(
                f"reference_symbol='{self.reference_symbol}' not found in ohlcv; "
                f"falling back to '{symbols[0]}'.",
                UserWarning,
                stacklevel=3,
            )
            return symbols[0]
        return self.reference_symbol

    def _safe_run(self, name: str, fn, *args, **kwargs) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            warnings.warn(f"RegimeEngine: {name} failed — {e}", UserWarning, stacklevel=2)
            empty = pd.DataFrame()
            return empty, empty, {}

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def compute(
        self,
        ohlcv: pd.DataFrame,
        funding: Optional[pd.DataFrame] = None,
        open_interest: Optional[pd.DataFrame] = None,
        orderbook: Optional[pd.DataFrame] = None,
    ) -> RegimeResult:
        """
        Compute all regime features and labels.

        Parameters
        ----------
        ohlcv          : Required. Long-format DataFrame with columns
                         [timestamp, open, high, low, close, volume, symbol].
                         The timestamp can be the index or a column (will be set as index).
        funding        : Optional. Long-format DataFrame with [timestamp, funding_rate, symbol].
        open_interest  : Optional. Long-format DataFrame with [timestamp, open_interest, symbol].
        orderbook      : Optional. Snapshot DataFrame with [price, amount, side, timestamp, symbol].

        Returns
        -------
        RegimeResult with .features, .labels, .stats attributes.
        """
        # normalise index
        df = self._normalise_index(ohlcv)
        ref_sym = self._pick_reference(df)

        funding_df = self._normalise_index(funding) if funding is not None else None
        oi_df = self._normalise_index(open_interest) if open_interest is not None else None

        # --- run sub-modules ---
        t_feat, t_lab, t_stats = self._safe_run(
            "trend", self._trend.compute, df, symbol=ref_sym
        )
        v_feat, v_lab, v_stats = self._safe_run(
            "volatility", self._vol.compute, df, symbol=ref_sym
        )
        l_feat, l_lab, l_stats = self._safe_run(
            "liquidity", self._liq.compute, df, orderbook=orderbook
        )
        if funding_df is not None:
            symbols_available = df["symbol"].unique().tolist() if "symbol" in df.columns else None
            f_feat, f_lab, f_stats = self._safe_run(
                "funding", self._funding.compute,
                funding_df,
                open_interest=oi_df,
                ohlcv=df,
                symbols=symbols_available,
            )
        else:
            f_feat, f_lab, f_stats = pd.DataFrame(), pd.DataFrame(), {}

        b_feat, b_lab, b_stats = self._safe_run(
            "breadth", self._breadth.compute, df
        )

        # --- build a common daily index (union of all sub-module indices) ---
        all_indices = [
            x.index for x in [t_feat, v_feat, l_feat, f_feat, b_feat]
            if x is not None and not x.empty
        ]
        if not all_indices:
            raise ValueError("All regime sub-modules returned empty results.")

        combined_idx = all_indices[0]
        for idx in all_indices[1:]:
            combined_idx = combined_idx.union(idx)
        combined_idx = combined_idx.sort_values()

        def _reindex(df: pd.DataFrame) -> pd.DataFrame:
            if df is None or df.empty:
                return pd.DataFrame(index=combined_idx)
            return df.reindex(combined_idx)

        # --- merge features ---
        module_feats = {
            "trend": _reindex(t_feat),
            "volatility": _reindex(v_feat),
            "liquidity": _reindex(l_feat),
            "funding": _reindex(f_feat),
            "breadth": _reindex(b_feat),
        }

        features = pd.concat(
            [df.add_prefix(f"{k}_") for k, df in module_feats.items() if not df.empty],
            axis=1,
        )

        # --- merge labels ---
        module_labs = {
            "trend": _reindex(t_lab),
            "volatility": _reindex(v_lab),
            "liquidity": _reindex(l_lab),
            "funding": _reindex(f_lab),
            "breadth": _reindex(b_lab),
        }

        labels = pd.concat(
            [df for df in module_labs.values() if not df.empty],
            axis=1,
        )

        # --- merge stats ---
        all_stats: dict = {}
        for col in labels.columns:
            s = labels[col].dropna()
            if s.empty:
                continue
            from .base import regime_stats
            all_stats[col] = regime_stats(s)

        return RegimeResult(
            features=features,
            labels=labels,
            stats=all_stats,
            _module_features=module_feats,
            _module_labels=module_labs,
        )

    @staticmethod
    def _normalise_index(df: pd.DataFrame) -> pd.DataFrame:
        """Ensure DatetimeIndex; move 'timestamp' column to index if needed."""
        if df is None:
            return df
        df = df.copy()
        if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp")
        elif not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        return df.sort_index()
