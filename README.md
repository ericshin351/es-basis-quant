# ES Basis Quant

[![Tests and research](https://github.com/ericshin351/es-basis-quant/actions/workflows/test.yml/badge.svg)](https://github.com/ericshin351/es-basis-quant/actions/workflows/test.yml)
[Live dashboard](https://es-basis-quant-nhqsbgojbtnnaqwbzi7web.streamlit.app/) · [Research note](docs/quant_research_memo.md) · [Dashboard setup](#run-the-dashboard) · [Rebalancing results](results/rebalancing.csv) · [Daily ledger downloads](https://github.com/ericshin351/es-basis-quant/actions/workflows/test.yml)

**Does a gap between the S&P 500 and E-mini futures survive execution costs?** This project estimates the financing rate implied by ES futures, then tests two trading rules against a theoretical index hedge and an SPY hedge with whole futures contracts.

Across 1,250 sessions from January 3, 2022 to December 24, 2026, the band strategy earned **+0.185% annualized** with the index model and **−0.239%** with SPY. Both SPY rules lost money under all three rebalancing policies. The index comparison changes both the cash instrument and the rounding convention. These simulations cannot isolate a single cause for the gap.

![Net Sharpe estimates with 95% confidence intervals for the two strategies and two cash legs](docs/sharpe.svg)

## How the experiment works

- **Align the data.** Use XNYS sessions to distinguish holidays from missing quotes. Filter 20 settlement dates and 11 early closes. Retain the value dates of lagged funding inputs for inspection.
- **Estimate fair value.** Infer financing from the observed futures premium, time to expiry and trailing SPY distributions. Compare the premium with asymmetric borrowing and lending bounds.
- **Simulate execution.** Form signals at the close and trade the following session. Apply integer ES contracts, SPY ex-date distributions, calendar-day financing and separate turnover for each leg. Close positions by two sessions before expiry.
- **Measure uncertainty.** Compare 2,000 circular block resamples, HAC estimates, within-contract AR(1) and ADF diagnostics, plus retrospective annual walk-forward tests. [Methods and limitations](docs/quant_research_memo.md)

## The implied financing cycle

The mean spread over SOFR rose from 13.66 bp in 2022 to 66.58 bp in 2024. It narrowed in 2025 and widened again in 2026. Maturity and dividend assumptions affect the estimates.

| Year | Eligible days | Mean basis, points | SOFR | Implied rate | Spread over SOFR | Inside band |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 246 | 1.51 | 1.64% | 1.77% | 13.66 bp | 82.93% |
| 2023 | 244 | 19.85 | 5.07% | 5.39% | 32.00 bp | 83.61% |
| 2024 | 245 | 29.98 | 5.23% | 5.90% | 66.58 bp | 62.45% |
| 2025 | 243 | 26.11 | 4.31% | 4.70% | 38.31 bp | 89.71% |
| 2026 | 241 | 28.39 | 3.77% | 4.30% | 53.13 bp | 70.54% |

[Annual estimates](results/pricing.csv) use all eligible days for basis and SOFR. Implied rates and spreads require at least seven calendar days to expiry. The spread averages matched daily differences, so subtracting the displayed annual means can give a different result.

## What changes when positions stay fixed?

The default locks both quantities at entry. The daily policy recalculates them each session. The 5% threshold policy resets both only when the ES reference notional drifts more than 5% from the target. The following SPY simulations share a $10 million reference notional, next-session execution and a 1 bp one-way pair cost.

| Rule | Sizing | Resize days | Total costs, bp | Net annual return | Net Sharpe | Max drawdown |
|---|---|---:|---:|---:|---:|---:|
| Z-score | Fixed | 0 | 121.87 | −0.190% | −0.228 | −1.329% |
| Z-score | Daily | 419 | 125.08 | −0.202% | −0.239 | −1.383% |
| Z-score | Threshold | 6 | 122.26 | −0.188% | −0.224 | −1.332% |
| Band | Fixed | 0 | 104.58 | −0.239% | −0.338 | −1.589% |
| Band | Daily | 584 | 108.74 | −0.275% | −0.389 | −1.747% |
| Band | Threshold | 10 | 105.13 | −0.256% | −0.361 | −1.669% |

Resize days exclude entry and exit. Total costs cover the whole sample. Both rules kept the same trade counts across policies (61 Z-score and 52 band). Changes in exposure affect gross returns as well as costs. [Full comparison](results/rebalancing.csv) · [Cost and execution lag](results/grid.csv) · [Robustness checks](results/checks.csv)

## Run the dashboard

Use Python 3.12 for the tested environment. From the repository root on macOS or Linux, run the following commands. The included snapshot supports offline analysis after installation.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.research
streamlit run app.py
```

Open the local Streamlit URL. Choose **Rebalancing** in the sidebar and **Rebalancing, Latency & Costs** to compare all three policies at 1×. The selected policy controls the performance panel and cost grid. The dashboard starts with SPY. The optional `python -m src.backtest` CLI defaults to the index.

### Deploy on Streamlit Community Cloud

1. Sign in to [Community Cloud](https://share.streamlit.io/) and create an app from the GitHub repository.
2. Select the branch containing this version and set the entry point to `app.py`.
3. In **Advanced settings**, select Python **3.12**, then deploy. [Official deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

### Reproduce the research

`python -m src.research` rebuilds the summaries and four fixed-policy ledgers in `results/daily/`. Git ignores the ledgers. To download them, open a successful [Actions run](https://github.com/ericshin351/es-basis-quant/actions/workflows/test.yml) for this version and select **daily-ledgers** under **Artifacts**. Retention is 30 days. The workflow reads [.python-version](.python-version) through [setup-python](https://github.com/actions/setup-python).

The optional `python -m src.data_loader` refresh requires internet access and replaces the local snapshot through yesterday in New York. The tables and figure above describe the committed snapshot.

## Project structure

```text
app.py                       Streamlit controls and Plotly charts
src/
  data_loader.py             Market data, publication lag and expiry calendar
  pricing.py                 Fair value, financing inversion and bands
  backtest.py                Signals, quantities, execution and costs
  research.py                Scenario grids, inference and annual folds
data/processed/              Daily market snapshot
results/                     Compact research summaries
docs/                        Methods, limitations and Sharpe figure
tests/                       Calendar, execution and dashboard regression tests
.github/workflows/test.yml   Python tests, research run and ledger upload
```

[MIT License](LICENSE)
