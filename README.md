# ES Basis Quant: S&P 500 E-mini Fair-Value, Implied Financing & Basis Arbitrage Research

[![Offline Regression Tests](https://github.com/ericshin351/es-basis-quant/actions/workflows/test.yml/badge.svg)](https://github.com/ericshin351/es-basis-quant/actions/workflows/test.yml)

How much of an apparent S&P 500 E-mini futures (`ES=F`) cost-of-carry pricing discrepancy survives **next-session execution latency**, **tradable ETF cash-leg substitution (`SPY`)**, **discrete contract rounding**, and **realistic financing and transaction costs**?

This repository provides an end-to-end quantitative research, simulation, and interactive analytics framework studying CME E-mini S&P 500 basis dynamics across **1,250 NYSE sessions (2022-01-03 through 2026-12-24)** using daily Yahoo Finance market snapshots and FRED reference rates.

**Live Interactive Dashboard:** [es-basis-quant.streamlit.app](https://es-basis-quant-nhqsbgojbtnnaqwbzi7web.streamlit.app/) · **Full Research Note:** [docs/quant_research_memo.md](docs/quant_research_memo.md) · **Summary Tables:** [Pricing](results/pricing.csv) · [Robustness Checks](results/checks.csv) · [Latency-Cost Grid](results/grid.csv) · [Walk-Forward](results/walk.csv)

---

## Key Engineering & Quantitative Highlights

1. **Exchange-Calendar & Settlement Timestamp Hygiene (`src/data_loader.py`)**
   - Uses the official NYSE session calendar (`exchange_calendars` `XNYS`) to resolve holiday-shifted CME quarterly expirations (e.g., **Juneteenth 2026-06-19 → Thursday 2026-06-18**) without mistaking missing vendor quotes for holidays.
   - Masks all **20 quarterly 9:30 a.m. ET Special Opening Quotation (`SOQ`)** settlement sessions and **11 NYSE 1:00 p.m. early-close half-days** from pricing signals to avoid mixing asynchronous intraday settlement prints with 4:00 p.m. cash closes.
2. **Publication-Lagged Rates & Trailing Dividend Proxy (`src/data_loader.py`, `src/pricing.py`)**
   - Enforces a next-business-day publication lag (`T+1` NY Fed convention) on `SOFR` and `DGS3MO` so signals never read same-day unpublished reference rates, and supports external tenor-matched OIS zero curves (`attach_ois`).
   - Estimates continuous dividend yield $q_t$ from trailing 365-day realized `SPY` cash distributions plus `SPY`'s `9.45 bps` annual expense ratio. *(Note: Within daily vendor data, unverified intraday quote timestamps and historical series revisions remain inherent limitations.)*
3. **Tradable `SPY` Whole-Contract Simulation & Three Rebalancing Policies (`src/backtest.py`)**
   - Compares a fractional theoretical S&P 500 index leg against a tradable **`SPY` cash leg** incorporating ex-date distributions and **whole `ES` contract ($50 multiplier) + whole-share rounding** on `$10M` reference capital.
   - Implements **McDonald's Tailed Futures Hedge** ($h_t = S_t / F_t^*$) and three configurable position-rebalancing policies: **`fixed`** (default: locks units at entry until exit), **`threshold`** (rebalances on $\ge 2\%$ notional drift), and **`daily`** (resizes every session).
4. **Autocorrelation-Robust Inference & Reproducible CI (`src/research.py`, `.github/workflows/test.yml`)**
   - Computes 2,000-draw circular block-bootstrap (20-session blocks) 95% Sharpe confidence intervals, Newey-West HAC (10 lags) mean $t$-statistics and market beta regressions, within-contract AR(1) / Ljung-Box / ADF diagnostics, parameter-grid PSR/DSR approximations, and annual walk-forward checks.
5. **Interactive Streamlit Analytics Dashboard (`app.py`)**
   - Four-tab Plotly web application for exploring no-arbitrage channels, implied financing regimes, strategy equity/drawdown tear-sheets, and latency-cost decay surfaces.

---

## Headline Empirical Results (2022–2026)

### 1. Annual Cost-of-Carry & Implied Financing Regimes (`results/pricing.csv`)

Evaluated across `1,219` eligible sessions (`1,250` total `XNYS` sessions minus `20` SOQ settlements and `11` early closes):

| Year | Eligible Days | Mean Spot | Mean Basis (pts) | SOFR (%) | 3M T-Bill (%) | Div. Yield (%) | Implied Repo (%) | **Spread vs. SOFR (bps)** | Days Inside No-Arb Band* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2022** | 246 | 4,100.97 | +1.51 | 1.64% | 2.06% | 1.55% | 1.77% | **+13.66** | 82.93% |
| **2023** | 244 | 4,280.42 | +19.85 | 5.07% | 5.24% | 1.60% | 5.39% | **+32.00** | 83.61% |
| **2024** | 245 | 5,420.78 | +29.98 | 5.23% | 5.15% | 1.34% | 5.90% | **+66.58** | 62.45% |
| **2025** | 243 | 6,209.97 | +26.11 | 4.31% | 4.19% | 1.25% | 4.70% | **+38.31** | 89.71% |
| **2026** | 241 | 7,297.24 | +28.39 | 3.77% | 3.89% | 1.11% | 4.30% | **+53.13** | 70.54% |

*\*Baseline no-arbitrage band assumes `SOFR + 40 bps` borrowing rate, `SOFR - 20 bps` short-proceeds rate, and `4.0 bps` round-trip execution buffer. Spreads over overnight `SOFR` reflect term-structure expectations, dividend-forecast differences, and market intermediation frictions jointly; daily price data alone do not isolate dealer balance-sheet demand.*

### 2. Next-Session Delayed Execution Backtest (`results/checks.csv`)

Signals are observed after session $t$'s close and filled at session $t+1$'s close (`execution_lag_days = 1`), with `1.0 bp` one-way pair transaction cost, `fixed` entry sizing on `$10M` reference notional, and mandatory flattening at least 2 sessions prior to quarterly settlement:

| Cash Leg & Sizing | Strategy Rule | Trades | Net Annual Return | Net Sharpe | **95% Block-Bootstrap CI** | Max Drawdown | Cost Drag (bps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPY, whole contracts** | Z-Score Mean-Reversion | 61 | −0.190% | **−0.228** | `[−0.764, +0.046]` | −1.329% | 121.9 |
| **SPY, whole contracts** | No-Arbitrage Band | 52 | −0.239% | **−0.338** | `[−0.753, +0.178]` | −1.589% | 104.6 |
| **Index, fractional** | Z-Score Mean-Reversion | 61 | −0.014% | **−0.033** | `[−0.486, +0.424]` | −0.768% | 121.9 |
| **Index, fractional** | No-Arbitrage Band | 52 | +0.185% | **+0.382** | `[+0.005, +0.756]` | −0.324% | 104.4 |

- **Practical Takeaway:** Both tradable `SPY` simulations lost money after a 1-session execution delay and `1.0 bp` one-way pair cost, and their 95% block-bootstrap intervals comfortably span zero. Switching from `fixed` entry sizing to `threshold` (`2%`) or `daily` dynamic resizing adds only `2.6%–4.0%` (`~3–4 bps`) in cumulative 5-year cost drag and leaves all qualitative conclusions unchanged.

### 3. Execution Latency & Cost Sensitivity (`results/grid.csv`, Z-Score Rule)

| Cash Leg | Execution Mode | One-Way Cost (bps) | Net Annual Return | Ann. Vol | **Net Sharpe** | Max Drawdown |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Index (Theoretical)** | `Lag = 0D` *(Look-ahead diagnostic)* | `0.0` | +0.847% | 0.393% | **+2.149** | −0.193% |
| **Index (Theoretical)** | `Lag = 0D` *(Look-ahead diagnostic)* | `1.0` | +0.591% | 0.382% | **+1.544** | −0.203% |
| **Index (Theoretical)** | `Lag = 1D` *(Next-session close)* | `0.0` | +0.232% | 0.391% | **+0.594** | −0.367% |
| **Index (Theoretical)** | `Lag = 1D` *(Next-session close)* | `1.0` | −0.014% | 0.402% | **−0.033** | −0.768% |
| **SPY (Whole Contracts)** | `Lag = 0D` *(Look-ahead diagnostic)* | `1.0` | +0.082% | 0.649% | **+0.129** | −0.507% |
| **SPY (Whole Contracts)** | `Lag = 1D` *(Next-session close)* | `1.0` | −0.190% | 0.822% | **−0.228** | −1.329% |

*Daily vendor closes cannot establish synchronized intraday fills; `Lag = 0D` conditions on the closing observation at the assumed fill timestamp and is reported strictly as a diagnostic upper bound.*

---

## Quickstart (Offline Reproducible with Bundled Snapshot)

Requires **Python 3.12** (pinned in `.python-version`). Run from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. Run all 19 offline unit, regression, and headless dashboard tests
python -m pytest -q

# 2. Run CLI pricing & backtest summary (defaults to theoretical index leg)
python -m src.backtest

# 3. Reproduce all statistical inference tables & local daily ledgers under results/
python -m src.research

# 4. Launch interactive Streamlit dashboard (defaults to tradable SPY leg)
streamlit run app.py
```

*(Optional)* Refreshing the dataset via `python -m src.data_loader` requires live network access to Yahoo Finance and FRED and updates `data/processed/es_basis_daily.csv` through the previous New York date, which may alter historical summary figures.

---

## Cloud Deployment (Streamlit Community Cloud)

1. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
2. Click **Create app** → select repository `ericshin351/es-basis-quant`, branch `main`, and main file path `app.py` (Python `3.12` is automatically detected via `.python-version`).
3. Click **Deploy** to publish a live interactive dashboard URL.

---

## Repository Structure

```text
es-basis-quant/
├── .github/workflows/test.yml          # Offline CI test suite & downloadable daily ledger artifacts
├── .python-version                     # Pins Python 3.12 for local tools & Streamlit Cloud
├── LICENSE                             # MIT open-source license
├── app.py                              # Interactive 4-tab Streamlit + Plotly analytics dashboard
├── data/
│   ├── raw/                            # Local cache for raw Yahoo Finance & FRED downloads
│   └── processed/es_basis_daily.csv    # Validated 1,250-session dataset (2022-01-03 to 2026-12-24)
├── docs/
│   └── quant_research_memo.md          # Detailed methodology, inference & limitations research note
├── results/                            # Concise reproducible summary CSVs (daily ledgers built locally/CI)
│   ├── pricing.csv                     # Annual carry & implied financing summary
│   ├── checks.csv                      # Specification, rebalancing & bootstrap CI robustness table
│   ├── grid.csv                        # Latency x transaction-cost sensitivity grid
│   ├── ar.csv                          # Within-contract AR(1) persistence & Ljung-Box diagnostics
│   ├── adf.csv                         # Contract-level ADF stationarity checks
│   ├── parameters.csv                  # Z-score window x entry grid with IID PSR/DSR
│   └── walk.csv                        # Annual fixed vs. expanding walk-forward results
├── src/
│   ├── data_loader.py                  # XNYS calendar, SOQ/early-close flags & lagged FRED/SPY loaders
│   ├── pricing.py                      # Cost-of-carry, implied financing, OIS & no-arbitrage bounds
│   ├── backtest.py                     # Index/SPY simulator with fixed, threshold & daily rebalancing
│   └── research.py                     # Block bootstrap, Newey-West HAC, AR/ADF & walk-forward runner
├── tests/
│   ├── test_app_smoke.py               # Headless Streamlit AppTest rendering & widget checks
│   ├── test_data_loader.py             # Calendar, Juneteenth shift & contract-schedule tests
│   ├── test_pricing_and_backtest.py    # Pricing inversion, SOQ masking & synthetic P&L tests
│   └── test_regressions.py             # Rate lags, rebalancing modes, early closes & OIS curve tests
└── requirements.txt                    # Python 3.12 package dependencies
```
