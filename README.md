# ES Basis Quant: S&P 500 E-mini Futures Fair-Value, Implied Financing & Arbitrage Engine

An end-to-end quantitative finance research and backtesting toolkit analyzing **CME E-mini S&P 500 Futures (`ES=F`)** pricing efficiency, **implied equity repo rates**, **transaction-cost-adjusted no-arbitrage bounds**, and **basis trading strategies** across shifting interest rate regimes (2022–2026).

## Key Features (Roadmap)

1. **Automated Market Data Pipeline (`src/data_loader.py`)**
   - Fetches and aligns daily S&P 500 spot (`^GSPC` / `SPY`), E-mini futures (`ES=F`), 3-Month Treasury yields (`DGS3MO`), and overnight financing benchmarks (`SOFR`).
   - Computes exact CME quarterly expiration schedules (3rd Friday of Mar/Jun/Sep/Dec) and flags contract roll dates to eliminate roll-jump distortion and look-ahead bias.
2. **Cost-of-Carry & Implied Financing Engine (`src/pricing.py`)**
   - Computes theoretical fair value $F_{t,T}^* = S_t e^{(r_t - \delta_t)(T - t)}$.
   - Extracts the market **Implied Repo Rate** $r_{\text{implied}}$ and **Implied Financing Spread** over `SOFR` / T-Bills.
   - Constructs dynamic **No-Arbitrage Bounds** $[F_t^-, F_t^+]$ incorporating bid-ask spreads, execution costs, and borrowing/lending spreads.
3. **Realistic Basis & Arbitrage Backtester (`src/backtest.py`)**
   - Evaluates cash-and-carry arbitrage breaches and basis mean-reversion signals net of transaction costs, slippage, and financing spreads.
   - Reports annualized return, volatility, Sharpe/Sortino ratios, maximum drawdown, and cost sensitivity.
4. **Interactive Analytics Dashboard (`app.py`)**
   - Streamlit + Plotly interactive web dashboard for exploring fair-value deviations, financing regime shifts, and live parameter sensitivity.

## Repository Structure

```text
es-basis-quant/
├── app.py                  # Streamlit interactive dashboard
├── data/
│   ├── raw/                # Raw downloaded market & rate series
│   └── processed/          # Cleaned, roll-adjusted aligned datasets
├── docs/                   # Quant Research Memo & methodology notes
├── src/
│   ├── data_loader.py      # Yahoo Finance & FRED data ingestion + CME calendar
│   ├── pricing.py          # Cost-of-carry, implied repo & no-arbitrage bounds
│   └── backtest.py         # Signal generation, cost modeling & performance metrics
├── tests/                  # Unit tests for pricing & calendar logic
└── requirements.txt        # Python dependencies
```
