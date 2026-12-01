# Quant Trading Strategy: SMA Crossover Backtest + Portfolio Optimiser

Two small research scripts on Indian equities (NSE, Jan 2022 – Jan 2024):

1. **`strategy.py`**: backtests a 50/200-day moving-average crossover on RELIANCE.NS against buy-and-hold.
2. **`portfolio.py`**: Monte Carlo portfolio optimisation across RELIANCE, TCS, INFY and HDFCBANK.

## 1. SMA crossover backtest (`strategy.py`)

**Rule:** hold the stock while SMA50 > SMA200, stay in cash otherwise. The signal is lagged one day (`shift(1)`) so there is no look-ahead bias.

**Measures:**
- Equity curve from ₹1,00,000 starting capital, strategy vs buy-and-hold
- Final value and profit for both
- Annualised Sharpe ratio (√252 scaling, risk-free rate = 0)
- Buy/sell signals plotted on the price chart

**Finding:** over this window the crossover **underperformed buy-and-hold**. A slow trend filter gives back a lot of the move in a choppy, range-bound market, so you enter late and exit late.

## 2. Portfolio optimisation (`portfolio.py`)

- Annualised return and volatility for each stock
- 1,000 random long-only weightings, using the full covariance matrix for portfolio risk
- Picks the **max-Sharpe portfolio** and plots the risk-return cloud (efficient-frontier shape)

## Run it

```bash
pip install pandas numpy matplotlib yfinance
python strategy.py
python portfolio.py
```

## Limitations / next steps

- No transaction costs, slippage or taxes yet
- Single in-sample period: next step is walk-forward / out-of-sample testing
- Add max drawdown, CAGR and win rate; test RSI / MACD filters
- Replace random sampling with a proper mean-variance optimiser (`scipy.optimize`)
