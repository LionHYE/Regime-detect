"""
Base class and shared utilities for all regime sub-modules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np
import pandas as pd


def rolling_percentile(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """
    Expanding-then-rolling percentile rank (0–1), no lookahead.

    Uses .expanding() until `window` observations are available, then switches
    to a fixed rolling window — matching the behaviour most quants expect.
    """
    if min_periods is None:
        min_periods = max(1, window // 4)

    def _pct_rank(x: np.ndarray) -> float:
        v = x[-1]
        finite = x[np.isfinite(x)]
        if len(finite) < 2:
            return np.nan
        return float(np.sum(finite < v) / (len(finite) - 1))

    return series.rolling(window, min_periods=min_periods).apply(_pct_rank, raw=True)


def regime_stats(label_series: pd.Series) -> dict:
    """
    Compute coverage ratio, average duration, and switching frequency for a label series.
    Each unique label gets its own stats dict inside the returned mapping.
    """
    stats: dict[str, dict] = {}
    n_total = len(label_series.dropna())

    for label in label_series.dropna().unique():
        mask = label_series == label
        coverage = mask.sum() / n_total if n_total > 0 else 0.0

        # runs of consecutive True → duration of each episode
        runs = []
        run = 0
        for v in mask:
            if v:
                run += 1
            elif run > 0:
                runs.append(run)
                run = 0
        if run > 0:
            runs.append(run)

        avg_duration = float(np.mean(runs)) if runs else 0.0

        # switching frequency: number of label changes per bar
        changes = (label_series != label_series.shift(1)) & mask
        switch_freq = changes.sum() / n_total if n_total > 0 else 0.0

        stats[str(label)] = {
            "coverage_ratio": round(coverage, 4),
            "avg_duration_bars": round(avg_duration, 2),
            "switch_freq_per_bar": round(float(switch_freq), 4),
            "n_episodes": len(runs),
            "durations": runs,  # raw episode lengths (bars) for distribution chart
        }
    return stats


class BaseRegime(ABC):
    """
    All regime sub-modules implement this interface.

    compute() returns:
        features : pd.DataFrame  — raw + percentile features, indexed by timestamp
        labels   : pd.DataFrame  — one column per regime axis, indexed by timestamp
        stats    : dict          — coverage / duration / switching stats per label
    """

    @abstractmethod
    def compute(self, **kwargs) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        ...
