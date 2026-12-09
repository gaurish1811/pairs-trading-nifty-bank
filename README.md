# Statistical Arbitrage: Pairs Trading on Nifty Bank Stocks

Market-neutral pairs trading on Indian bank stocks. Pairs are selected with the **Engle–Granger cointegration test** on a formation window, then traded **out of sample** with a rolling hedge ratio, z-score signals and stop-loss rules.

## Method

1. **Data:** daily adjusted closes for Nifty Bank constituents (yfinance, `.NS` tickers).
2. **Formation window (2018–2021):** for every pair of banks
   - correlation of log prices ≥ 0.7
   - Engle–Granger cointegration p-value ≤ 0.05 (both directions tested, stronger kept)
   - ADF test on the residual spread
   - mean-reversion **half-life** ≤ 60 days from an AR(1) fit
3. **Trading window (2022 onward, unseen):**
   - hedge ratio β re-estimated daily by rolling OLS on the last 60 days (using only past data)
   - spread = log(Y) − β·log(X); z-score with rolling mean and std
   - enter when |z| > 2, exit when |z| < 0.5
   - **stop-loss** at |z| > 4 and a **time stop** after 40 days, because cointegration can break (mergers, regulatory shocks, bad-loan cycles)
   - 10 bps cost per leg per trade; signals at close *t*, returns from *t* to *t+1*

```
spread_t = log(Y_t) − β_t · log(X_t)
z_t      = (spread_t − μ_t) / σ_t
half-life = −ln(2) / λ,   where Δspread_t = λ · spread_{t−1} + ε
```

## Outputs

- `results/selected_pairs.csv`: p-values, β, half-life
- `results/performance.csv`: return, volatility, Sharpe and max drawdown per pair and portfolio
- `results/trades.csv`: every trade with exit reason (mean reversion, stop-loss, time stop)
- `results/pairs.png`: z-score with bands, portfolio equity curve

## Run

```bash
pip install -r requirements.txt
python run.py --formation-start 2018-01-01 --split 2022-01-01
```

## Results

_Run it and paste the selected pairs, out-of-sample table and chart here._

## Limitations and next steps

- Constituent list is today's; a few banks may not have existed in the index for the whole period.
- Short selling single stocks in India for longer than a day needs the F&O market or SLB; a live version would trade stock futures.
- Next: Kalman-filter hedge ratio, Johansen test for baskets of 3+ banks, regime filter on Bank Nifty volatility.
