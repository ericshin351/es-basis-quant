# ES Basis Quant: S&P 500 E-mini Fair-Value, Implied Repo & Arbitrage Engine

An institutional-style quantitative finance research and backtesting engine analyzing **CME E-mini S&P 500 Futures (`ES=F`)** cost-of-carry efficiency, **implied equity repo spreads**, **transaction-cost-adjusted no-arbitrage channels**, and **tailed basis trading strategies** across shifting interest-rate regimes (**2022–2026**, $N = 1,250$ trading days).

📄 **Full Research Note:** [docs/quant_research_memo.md](docs/quant_research_memo.md)

---

## Key Quantitative & Microstructure Highlights

- **Asynchronous 9:30 a.m. SOQ Trap & Holiday Roll Filtering (`src/data_loader.py`):**  
  Identifies and isolates all 20 quarterly CME final settlement days where `ES=F` records the **9:30 a.m. ET Special Opening Quotation (`SOQ`)** (sub-0.25-tick print) while `^GSPC` records the **4:00 p.m. ET** cash close—preventing fake $\pm 90$-point intraday look-ahead "arbitrage" spikes. Automatically resolves US exchange holiday settlement shifts (e.g., **Juneteenth 2026-06-19 → Thursday 2026-06-18**).
- **Strictly Causal Inputs (Zero Look-Ahead Bias):**  
  Constructs S&P 500 continuous dividend yield $\delta_t$ causally from trailing 365-day realized `SPY` cash distributions plus `SPY`'s `9.45 bps` expense ratio, paired with causally forward-filled FRED `SOFR` and `DGS3MO` continuous rates across SIFMA bond holidays.
- **Implied Equity Financing Spread & No-Arbitrage Channel (`src/pricing.py`):**  
  Inverts synchronous market prices to extract the **Implied Equity Repo Rate** $r_{\text{implied},t} = \delta_t + \frac{1}{\tau_t}\ln(F_t/S_t)$ and models dynamic no-arbitrage bounds $[F_t^-, F_t^+]$ under asymmetric dealer borrowing/lending spreads and round-trip execution costs.
- **Tailed Hedge & Latency-Aware Backtester (`src/backtest.py`):**  
  Implements **McDonald's Tailed Futures Hedge Ratio** ($h_t = S_t / F_t^* = e^{-(r_t-\delta_t)\tau_t}$) to eliminate daily mark-to-market equity-beta leakage, pre-expiration risk flattening, and a full **Execution-Latency × Transaction-Cost Sensitivity Matrix**.
- **Interactive Streamlit Web Dashboard (`app.py`):**  
  4-tab Plotly analytics dashboard with live parameter sliders for funding spreads, execution latency (`0D MOC` vs. `1D Next Close`), transaction costs, Z-score thresholds, and notional leverage scaling.

---

## Headline Empirical Results (2022–2026)

### 1. The Implied Equity Financing Cycle (`Implied Repo − SOFR`)

| Year | Mean Spot | Mean Basis (pts) | SOFR (%) | Implied Repo (%) | **Spread vs. SOFR (bps)** | Days Inside No-Arb Band* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2022** | 4,100.7 | +1.53 | 1.67% | 1.78% | **+12.6 bps** | 83.4% |
| **2023** | 4,282.3 | +19.87 | 5.08% | 5.39% | **+31.2 bps** | 84.2% |
| **2024** | 5,426.2 | +30.14 | 5.22% | 5.90% | **+67.3 bps** | 61.7% |
| **2025** | 6,215.8 | +26.22 | 4.30% | 4.69% | **+38.1 bps** | 89.4% |
| **2026** | 7,297.8 | +28.46 | 3.78% | 4.30% | **+52.7 bps** | 70.0% |

*\*Baseline frictions: borrow spread `SOFR + 40 bps`, short-proceeds haircut `SOFR - 20 bps`, round-trip execution cost `4.0 bps`.*

### 2. Execution Latency & Transaction-Cost Decay (40D Z-Score Basis Mean-Reversion)

| Execution Mode | One-Way Cost (bps) | Unlevered Ann. Return | Unlevered Ann. Vol | **Net Sharpe** | Unlevered Max DD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0-Day Lag (4:00 p.m. MOC)** | `0.0 bps` | +0.93% | 0.40% | **2.33** | -0.19% |
| **0-Day Lag (4:00 p.m. MOC)** | `0.5 bps` | +0.81% | 0.39% | **2.05** | -0.19% |
| **0-Day Lag (4:00 p.m. MOC)** | `1.0 bps` | +0.68% | 0.39% | **1.75** | -0.20% |
| **0-Day Lag (4:00 p.m. MOC)** | `5.0 bps` | -0.32% | 0.40% | **-0.80** | -1.62% |
| **1-Day Lag (Next-Day Close)** | `0.0 bps` | +0.26% | 0.39% | **0.66** | -0.34% |
| **1-Day Lag (Next-Day Close)** | `1.0 bps` | +0.01% | 0.41% | **0.02** | -0.87% |

---

## Quickstart

```bash
# 1. Clone and create virtual environment
git clone git@github.com:ericshin351/es-basis-quant.git
cd es-basis-quant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run unit test suite
pytest -v

# 3. Refresh market & FRED rate data (optional — pre-built 2022-2026 dataset included)
python -m src.data_loader

# 4. Run CLI pricing summary, backtest & sensitivity grid
python -m src.backtest

# 5. Launch interactive Streamlit dashboard
streamlit run app.py
```

## Free Cloud Deployment (Streamlit Community Cloud)

1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** → select repository `ericshin351/es-basis-quant`, branch `main`, and main file path `app.py`.
3. Click **Deploy** to get a permanent public Live Demo URL for your CV / LinkedIn.

---

## Repository Architecture

```text
es-basis-quant/
├── app.py                              # Interactive 4-tab Streamlit + Plotly dashboard
├── data/
│   ├── raw/                            # Local cache for raw Yahoo Finance & FRED downloads
│   └── processed/es_basis_daily.csv    # Cleaned 2022–2026 daily aligned dataset
├── docs/
│   └── quant_research_memo.md          # Institutional Quant Research Note
├── src/
│   ├── data_loader.py                  # Data ingestion, CME holiday calendar & SOQ filtering
│   ├── pricing.py                      # Cost-of-carry, implied repo & no-arbitrage bounds
│   └── backtest.py                     # Tailed basis backtester & latency/cost sensitivity
├── tests/
│   ├── test_data_loader.py             # Calendar, Juneteenth holiday & roll-flag tests
│   └── test_pricing_and_backtest.py    # Pricing inversion, SOQ masking & P&L tests
└── requirements.txt                    # Python dependencies
```
