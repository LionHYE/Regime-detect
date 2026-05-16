"""
Regime_detect — Phase 1 rule-based market regime labeling for crypto universes.

Public API:
    RegimeEngine   — top-level orchestrator; call .compute() to get features + labels
    TrendRegime    — trend direction and strength
    VolatilityRegime — realized-vol and range percentile regimes
    LiquidityRegime  — volume / spread / depth regimes
    FundingRegime    — funding-rate and leverage-crowding regimes
    BreadthRegime    — cross-sectional market-structure regimes
"""

from .engine import RegimeEngine
from .trend import TrendRegime
from .volatility import VolatilityRegime
from .liquidity import LiquidityRegime
from .funding import FundingRegime
from .breadth import BreadthRegime
from .export import to_csv, plot_regime_chart

__all__ = [
    "RegimeEngine",
    "TrendRegime",
    "VolatilityRegime",
    "LiquidityRegime",
    "FundingRegime",
    "BreadthRegime",
    "to_csv",
    "plot_regime_chart",
]
