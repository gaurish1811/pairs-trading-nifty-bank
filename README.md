# pairs-trading-nifty-bank

Pairs trading on Indian bank stocks using cointegration.

Banks are exposed to the same things (interest rates, credit cycle, RBI policy), so some pairs move together for long periods. The idea: when the gap (spread) between two such stocks gets unusually wide, bet that it closes again.

## How it works

**1. Finding pairs (2018 to 2021 data)**

For every pair of Nifty Bank stocks:
- log prices must have correlation ≥ 0.7
- Engle–Granger cointegration test, p-value ≤ 0.05 (I test both directions and keep the better one)
- ADF test on the spread
- half-life of mean reversion ≤ 60 days (from an AR(1) fit on the spread). If it takes too long to revert, it's not worth trading.

**2. Trading (2022 onwards, data not used for selection)**

- hedge ratio (beta) is re-estimated every day with a rolling 60-day regression, using only past data
- spread = log(Y) − beta × log(X), turned into a z-score
- enter when z goes beyond ±2, exit when it comes back inside ±0.5
- stop-loss if z goes past ±4, and a time stop after 40 days. Cointegration can just break (mergers, a bank getting into trouble, etc.) and I didn't want trades sitting open forever.
- 10 bps cost per leg

## Running it

```
pip install -r requirements.txt
python run.py --formation-start 2018-01-01 --split 2022-01-01
```

Outputs in `results/`: the selected pairs with p-values and half-life, performance per pair, every trade with why it closed, and a plot of the z-score and the equity curve.

## Results

(to be added)

## Notes / limitations

- the stock list is the current Nifty Bank list, a couple of them weren't in the index for the whole period
- in practice you can't short stocks overnight in the cash market in India, so a real version would use stock futures
- things I want to try: Kalman filter for the hedge ratio, Johansen test for groups of 3+ banks
