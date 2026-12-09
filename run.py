"""Pairs trading on Nifty Bank stocks: select on formation window, trade out of sample.

Usage:
    python run.py --formation-start 2018-01-01 --split 2022-01-01
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

from src.pairs import find_pairs
from src.strategy import Params, backtest_pair

# Nifty Bank constituents (check niftyindices.com for the current list)
BANKS = ["HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "SBIN", "INDUSINDBK",
         "BANKBARODA", "PNB", "FEDERALBNK", "IDFCFIRSTB", "AUBANK", "CANBK"]
OUT = Path("results")


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    ann = 252
    curve = (1 + r).cumprod()
    sharpe = r.mean() / r.std() * np.sqrt(ann) if r.std() > 0 else np.nan
    return {"Total return": curve.iloc[-1] - 1 if len(curve) else np.nan,
            "Ann. return": r.mean() * ann, "Ann. vol": r.std() * np.sqrt(ann),
            "Sharpe": sharpe, "Max drawdown": (curve / curve.cummax() - 1).min()}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--formation-start", default="2018-01-01")
    a.add_argument("--split", default="2022-01-01", help="end of formation / start of trading")
    a.add_argument("--end", default=None)
    a.add_argument("--top-k", type=int, default=5)
    args = a.parse_args()
    OUT.mkdir(exist_ok=True)

    raw = yf.download([f"{s}.NS" for s in BANKS], start=args.formation_start, end=args.end,
                      auto_adjust=True, progress=False)["Close"]
    raw.columns = [c.replace(".NS", "") for c in raw.columns]
    prices = raw.dropna(axis=1, thresh=int(0.9 * len(raw))).ffill().dropna()

    formation = prices.loc[: args.split]
    pairs = find_pairs(np.log(formation)).head(args.top_k)
    print("Selected pairs (formation window only):\n", pairs.round(4).to_string())
    pairs.to_csv(OUT / "selected_pairs.csv", index=False)
    if pairs.empty:
        print("No cointegrated pairs found; try a longer formation window.")
        return

    p = Params()
    # Include `window` days before the split so rolling stats are warm at the start
    warm_start = prices.index[max(0, prices.index.get_indexer([pd.Timestamp(args.split)], method="bfill")[0] - p.window)]
    trading = prices.loc[warm_start:]

    rets, all_trades = {}, []
    for _, row in pairs.iterrows():
        name = f"{row.y}/{row.x}"
        res = backtest_pair(trading, row.y, row.x, p)
        rets[name] = res["returns"].loc[args.split:]
        if not res["trades"].empty:
            t = res["trades"].assign(pair=name)
            all_trades.append(t)
        print(f"{name}: {len(res['trades'])} trades")

    returns = pd.DataFrame(rets)
    portfolio = returns.mean(axis=1)          # equal capital per pair
    table = pd.DataFrame({k: stats(v) for k, v in returns.items()} | {"Portfolio": stats(portfolio)})
    print("\nOut-of-sample performance:\n", table.round(3).to_string())
    table.to_csv(OUT / "performance.csv")

    if all_trades:
        trades = pd.concat(all_trades)
        trades.to_csv(OUT / "trades.csv", index=False)
        print("\nExit reasons:\n", trades["reason"].value_counts().to_string())
        print("Avg holding days:", round(trades["days"].mean(), 1),
              "| Win rate:", round((trades["return"] > 0).mean(), 3))

    best = pairs.iloc[0]
    res = backtest_pair(trading, best.y, best.x, p)
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    res["z"].loc[args.split:].plot(ax=ax[0], lw=0.8)
    for lvl in (p.entry_z, -p.entry_z):
        ax[0].axhline(lvl, ls="--", c="r", lw=0.7)
    for lvl in (p.exit_z, -p.exit_z):
        ax[0].axhline(lvl, ls=":", c="g", lw=0.7)
    ax[0].set_title(f"Spread z-score: {best.y}/{best.x}")
    (1 + portfolio).cumprod().plot(ax=ax[1], title="Portfolio equity (out-of-sample, net of costs)")
    fig.tight_layout(); fig.savefig(OUT / "pairs.png", dpi=150)
    print(f"\nSaved results to {OUT.resolve()}")


if __name__ == "__main__":
    main()
