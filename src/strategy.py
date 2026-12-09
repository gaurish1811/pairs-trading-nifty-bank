"""Z-score pairs trading with a rolling hedge ratio and risk controls.

Spread_t = log(Y_t) - beta_t * log(X_t), where beta_t is re-estimated each
day by OLS on the previous `window` days only (no look-ahead).
z_t = (spread_t - rolling_mean) / rolling_std.

Rules:
  z < -entry -> long spread  (buy Y, sell beta*X)
  z > +entry -> short spread (sell Y, buy beta*X)
  |z| < exit -> close
  |z| > stop, or held longer than max_hold days -> stop out (pair may have broken)
Positions are decided at close of day t and earn returns from t to t+1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Params:
    window: int = 60          # days for rolling beta and z-score
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    max_hold: int = 40        # days; roughly 2x a typical half-life
    cost_bps: float = 10.0    # per leg, per trade


def rolling_beta(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    cov = y.rolling(window).cov(x)
    var = x.rolling(window).var()
    return (cov / var).shift(1)   # use only data up to yesterday


def zscore(spread: pd.Series, window: int) -> pd.Series:
    mu = spread.rolling(window).mean().shift(1)
    sd = spread.rolling(window).std().shift(1)
    return (spread - mu) / sd


def generate_positions(z: pd.Series, p: Params) -> tuple[pd.Series, list[dict]]:
    """Stateful loop: +1 long spread, -1 short spread, 0 flat."""
    pos = np.zeros(len(z))
    trades, state, held, entry_i = [], 0, 0, None
    for i, zi in enumerate(z.values):
        if np.isnan(zi):
            pos[i] = state
            continue
        if state == 0:
            if zi < -p.entry_z:
                state, held, entry_i = 1, 0, i
            elif zi > p.entry_z:
                state, held, entry_i = -1, 0, i
        else:
            held += 1
            reason = None
            if abs(zi) < p.exit_z:
                reason = "mean_reversion"
            elif abs(zi) > p.stop_z:
                reason = "stop_loss"
            elif held >= p.max_hold:
                reason = "time_stop"
            if reason:
                trades.append({"entry": z.index[entry_i], "exit": z.index[i],
                               "side": "long" if state == 1 else "short",
                               "days": held, "reason": reason})
                state = 0
        pos[i] = state
    return pd.Series(pos, index=z.index, name="position"), trades


def backtest_pair(prices: pd.DataFrame, y: str, x: str, p: Params) -> dict:
    """Daily P&L for one pair, as a return on gross capital (|1| + |beta|)."""
    ly, lx = np.log(prices[y]), np.log(prices[x])
    beta = rolling_beta(ly, lx, p.window)
    spread = ly - beta * lx
    z = zscore(spread, p.window)
    position, trades = generate_positions(z, p)

    ry, rx = prices[y].pct_change(), prices[x].pct_change()
    held = position.shift(1).fillna(0)          # trade at close t, earn t -> t+1
    b = beta.shift(1).fillna(0)
    gross_capital = 1 + b.abs()
    pnl = held * (ry - b * rx) / gross_capital

    trades_today = position.diff().abs().fillna(position.abs())
    costs = trades_today * 2 * p.cost_bps / 10_000   # two legs
    net = (pnl - costs).fillna(0)

    trade_df = pd.DataFrame(trades)
    if not trade_df.empty:
        trade_df["return"] = [net.loc[t["entry"]:t["exit"]].sum() for t in trades]
    return {"returns": net, "z": z, "beta": beta, "position": position, "trades": trade_df}
