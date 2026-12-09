"""Pair selection with the Engle-Granger cointegration test.

Two price series are cointegrated if some linear combination of them is
stationary, i.e. the spread y - beta*x - alpha tends to revert to a mean.
We test log prices on a formation (in-sample) window only.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


def half_life(spread: pd.Series) -> float:
    """Mean-reversion half-life in days from an AR(1) fit on the spread:
    d(spread_t) = lambda * spread_{t-1} + e  ->  half-life = -ln(2) / lambda."""
    s = spread.dropna()
    lagged = s.shift(1).dropna()
    delta = s.diff().dropna()
    lagged, delta = lagged.align(delta, join="inner")
    lam = sm.OLS(delta, sm.add_constant(lagged)).fit().params.iloc[1]
    return float(-np.log(2) / lam) if lam < 0 else float("inf")


def hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """OLS: y = alpha + beta * x."""
    model = sm.OLS(y, sm.add_constant(x)).fit()
    return float(model.params.iloc[1]), float(model.params.iloc[0])


def find_pairs(log_prices: pd.DataFrame, pvalue_max: float = 0.05,
               min_corr: float = 0.7, max_half_life: float = 60) -> pd.DataFrame:
    """Test every pair; keep cointegrated, correlated, fast-reverting ones."""
    rows = []
    for a, b in combinations(log_prices.columns, 2):
        df = log_prices[[a, b]].dropna()
        if len(df) < 250:
            continue
        corr = df[a].corr(df[b])
        if corr < min_corr:
            continue
        # Engle-Granger in both directions; keep the stronger one
        p_ab = coint(df[a], df[b])[1]
        p_ba = coint(df[b], df[a])[1]
        y, x, p = (a, b, p_ab) if p_ab <= p_ba else (b, a, p_ba)
        if p > pvalue_max:
            continue
        beta, alpha = hedge_ratio(df[y], df[x])
        spread = df[y] - beta * df[x] - alpha
        hl = half_life(spread)
        adf_p = adfuller(spread, autolag="AIC")[1]
        if hl > max_half_life:
            continue
        rows.append({"y": y, "x": x, "coint_pvalue": p, "adf_pvalue": adf_p,
                     "corr": corr, "beta": beta, "half_life_days": hl})
    cols = ["y", "x", "coint_pvalue", "adf_pvalue", "corr", "beta", "half_life_days"]
    return pd.DataFrame(rows, columns=cols).sort_values("coint_pvalue").reset_index(drop=True)
