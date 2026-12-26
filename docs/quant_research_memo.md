# Quantitative Research Note: S&P 500 E-mini Futures Basis, Funding Proxies & the Cost of Delayed Execution

**Sample:** January 3, 2022 – December 24, 2026 ($N = 1,250$ `XNYS` equity sessions across 20 CME quarterly contract cycles; $1,219$ eligible signal sessions after excluding $20$ SOQ settlements and $11$ early closes)  
**Instruments:** CME E-mini S&P 500 Futures (`ES=F`), S&P 500 Index (`^GSPC`), SPDR S&P 500 ETF (`SPY`), Overnight `SOFR`, and 3-Month US Treasury Yield (`DGS3MO`)

---

## 1. Executive Summary: What the Observations Support

1. **Delayed Execution & Cash-Leg Substitution Eliminate Apparent Daily Arbitrage:** Under a one-session execution delay (`execution_lag_days = 1`), `1.0 bp` one-way pair transaction cost, and `fixed` entry sizing on `$10M` reference notional, the theoretical fractional-index no-arbitrage band rule earned **`+0.185%`** annualized (`Net Sharpe +0.382`, 95% block-bootstrap CI `[+0.005, +0.756]`), whereas the Z-score rule earned **`−0.014%`** (`Net Sharpe −0.033`, CI `[−0.486, +0.424]`). Replacing the untradable cash index with tradable **`SPY` shares and whole `ES` contracts** produced **`−0.239%`** (`Net Sharpe −0.338`, CI `[−0.753, +0.178]`) for the band rule and **`−0.190%`** (`Net Sharpe −0.228`, CI `[−0.764, +0.046]`) for the Z-score rule. See full estimates in [results/checks.csv](../results/checks.csv) (daily ledgers are generated locally via `python -m src.research` or downloadable from CI artifacts). No daily vendor observation establishes a riskless arbitrage trade.
2. **Tail Event & Quote-Convention Sensitivity on Cash-ETF Substitution:** The `SPY` band simulation lost **`1.088%`** on **April 10, 2025** alone. On April 9, `SPY` closed at `548.62` while `^GSPC` closed at `5,456.90`, and their subsequent daily percentage changes diverged sharply during extreme market volatility. Those observations are retained without ex-post filtering. Daily snapshots alone cannot disentangle ETF closing-auction vs. index-constituent aggregation timing, late-session liquidity shocks, quote conventions, and genuine ETF tracking differences. Notably, all 20 observed `SPY` quarterly ex-dividend dates in this sample coincide with excluded quarterly settlement Fridays, so baseline runs accrue zero live `SPY` distributions during active windows (ex-date dividend accounting is verified separately via regression tests).
3. **Invariance Across Rebalancing Policies:** Switching from entry-locked sizing (`fixed`) to `2%`-drift `threshold` rebalancing or `daily` dynamic resizing increases 5-year cumulative transaction costs by only **`2.6%–4.0%`** (`~3.2–4.2 bps` total) and shifts annualized Sharpe ratios by at most `0.05` across all specifications.

---

## 2. Information Timing, Calendar Hygiene & Pricing Model

### 2.1 Data Timing & Limitations

- **Market & Reference Series:** Inputs are unadjusted Yahoo Finance daily closes for `ES=F`, `^GSPC`, and `SPY`, `SPY` corporate-action cash distributions, and FRED [SOFR](https://fred.stlouisfed.org/series/SOFR) and [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) rate series (`^VIX` is loaded solely for regime visualization).
- **Publication-Lagged Funding Rates:** Following the [New York Fed reference-rate publication convention](https://www.newyorkfed.org/markets/reference-rates/additional-information-about-reference-rates) (where overnight `SOFR` is published the next business morning around 8:00 a.m. ET), `add_rates` aligns each equity session strictly with the observation *preceding* the latest non-missing rate date on or before that session (`age` validated within `[1, 7]` calendar days). This mitigates identifiable publication look-ahead within daily data, though exact intraday timestamps and historical FRED/vendor vintage revisions remain unverified.
- **Exchange Calendar & Asynchronous Session Exclusions:** Official `XNYS` sessions (`exchange_calendars`) govern holiday-adjusted CME final settlement dates (3rd Friday of Mar/Jun/Sep/Dec, or preceding session such as **Juneteenth 2026-06-18**), ensuring missing vendor quotes are never misclassified as holidays. Continuous `ES=F` is assumed to switch front contracts after quarterly settlement; live trading requires contract-specific exchange feeds. Because `ES=F` records the **9:30 a.m. ET Special Opening Quotation (`SOQ`)** on settlement Fridays and liquidity/close timing differs on **1:00 p.m. ET early-close sessions**, the baseline masks all `20` settlement dates and `11` early closes from pricing signals and exits positions ahead of both.

### 2.2 Cost-of-Carry, Implied Financing & Asymmetric No-Arbitrage Channel

With annualized time-to-maturity $\tau_t = (T - t)/365$, continuously compounded funding proxy $r_t$, and trailing dividend yield estimate $q_t = \ln(1 + D_{\text{SPY}, 365, t} / P_{\text{SPY}, t} + 0.000945)$, frictionless fair value and implied financing ($\tau_t \ge 7/365$) are:

$$F_{t,T}^* = S_t e^{(r_t - q_t)\tau_t}, \qquad r_{\text{implied}, t} = q_t + \frac{1}{\tau_t}\ln\!\left(\frac{F_t}{S_t}\right)$$

| Year | Eligible Days | Mean Spot | Mean Basis (pts) | SOFR (%) | 3M T-Bill (%) | Div. Yield (%) | Implied Repo (%) | Spread vs. SOFR (bps) | Inside Band (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2022** | 246 | 4,100.97 | +1.51 | 1.64% | 2.06% | 1.55% | 1.77% | +13.66 | 82.93% |
| **2023** | 244 | 4,280.42 | +19.85 | 5.07% | 5.24% | 1.60% | 5.39% | +32.00 | 83.61% |
| **2024** | 245 | 5,420.78 | +29.98 | 5.23% | 5.15% | 1.34% | 5.90% | +66.58 | 62.45% |
| **2025** | 243 | 6,209.97 | +26.11 | 4.31% | 4.19% | 1.25% | 4.70% | +38.31 | 89.71% |
| **2026** | 241 | 7,297.24 | +28.39 | 3.77% | 3.89% | 1.11% | 4.30% | +53.13 | 70.54% |

- **Interpretation of Implied Financing Spreads:** Observed spreads of $r_{\text{implied}, t}$ over overnight `SOFR` averaged `+40.7 bps` across eligible sessions (`+13.7 bps` in 2022 to `+66.6 bps` in 2024). While consistent with industry commentary on synthetic equity financing costs, a spread over overnight `SOFR` simultaneously reflects **term-rate expectations over $\tau_t$**, **differences between trailing and forward dividend expectations**, and **market intermediation frictions**. Flat `SOFR` is used as the baseline proxy; `term_proxy` linearly blends `SOFR` and `DGS3MO` over 91 days (mixing overnight secured and Treasury instruments), while `attach_ois` supports genuine tenor-matched OIS zero curves via `data/ois.csv` when available.

With fixed signal buffer $c = 4\text{ bps}$, cash borrowing spread $s_{\text{borrow}} = +40\text{ bps}$, and short-proceeds haircut $s_{\text{lend}} = -20\text{ bps}$, the structural no-arbitrage bounds are:

$$F_t^+ = S_t (1 + c) e^{(r_t + 0.0040 - q_t)\tau_t}, \qquad F_t^- = S_t (1 - c) e^{(r_t - 0.0020 - q_t)\tau_t}$$

---

## 3. Execution Mechanics, Sizing & P&L Attribution

- **Signal Rules:** The Z-score strategy computes a 40-eligible-session rolling mean and standard deviation of $(F_t - F_t^*)/S_t$ (requiring a full 40-observation window), entering short basis above `+1.5` (exiting at $\le +0.25$, including overshoots) and long basis below `−1.5` (exiting at $\ge -0.25$). The structural band rule enters outside $[F_t^-, F_t^+]$ and exits upon crossing $F_t^*$. Execution cost assumptions are varied independently of the `4 bp` band buffer to isolate transaction-cost sensitivity.
- **Causal Order Sizing & Rebalancing Policies:** Orders are sized strictly from signal-time prices (`shift(lag)`) against `$10M` fixed reference notional $C$. Using **tailed hedge price** $H_{t-\text{lag}} = F_{t-\text{lag}}^*$ (or $S_{t-\text{lag}}$ in the `untailed` scenario), ideal contract count is $N_t^* = \text{round}(C / (50 H_{t-\text{lag}}))$ for whole-contract `SPY` runs (fractional for `index`), paired with $M_t^* = -N_t^* \cdot 50 H_{t-\text{lag}} / P_{t-\text{lag}}$ shares (rounded for whole-contract `SPY`). Three rebalancing modes are evaluated in [results/checks.csv](../results/checks.csv):
  - **`fixed` (Baseline):** Locks $(N, M)$ at trade entry until flat or directional reversal.
  - **`threshold`:** Rebalances active holdings only when relative drift in contracts or shares reaches `2.0%`.
  - **`daily`:** Updates $(N, M)$ every active session to maintain constant `$10M` tailed notional.
- **Roll, Early-Close & Return Accounting:** All positions flatten at least `2` trading sessions prior to quarterly SOQ settlement, ahead of excluded early closes, whenever a lagged signal would cross into a new contract code, and on the final sample date (no roll return is earned). Daily gross excess return divides dollar P&L—futures variation $50 N_{t-1}\Delta F_t$, cash price change $M_{t-1}\Delta P_t$, ex-date `SPY` distributions (or continuous index accrual), minus calendar-day financing $M_{t-1} P_{t-1}(e^{(r_{t-1} + s)\Delta t} - 1)$—by fixed reference capital $C$. Transaction costs apply `one_way_cost_bps` to half the sum of absolute share and contract notional turnover at execution closes. Equity curves compound normalized daily returns from `1.0` (`running_peak` clipped at $\ge 1.0$), and Sortino uses a zero target across all sample days. Borrow availability, dividend payment delays, margin collateral haircuts, market impact, and intraday spread dynamics lie outside the simulation.

---

## 4. Statistical Diagnostics & Limitations

- **Time-Series Persistence ([results/ar.csv](../results/ar.csv), [results/adf.csv](../results/adf.csv)):** Within-contract adjacent eligible mispricing pairs yield a pooled AR(1) coefficient of **`0.763`** (naive AR(1) half-life `2.56` sessions), but strong residual autocorrelation (`Ljung-Box(10)` $p < 0.001$) indicates multi-scale regime persistence rather than simple first-order decay. Contract-level ADF regressions serve only as short-sample exploratory diagnostics.
- **Autocorrelation-Robust Performance Inference ([results/checks.csv](../results/checks.csv)):** Annualized Sharpe (`252` days) confidence intervals use `2,000` circular `20`-session block resamples (`seed = 351`). Mean excess-return $t$-statistics and ex-post S&P 500 beta regressions (including flat days) use Newey-West HAC covariance (`10` lags). Across all four baseline `Lag = 1D` strategies, HAC $|t| \le 1.65$.
- **Hyperparameter Grid & Retrospective Walk-Forward ([results/parameters.csv](../results/parameters.csv), [results/walk.csv](../results/walk.csv)):** Crossing lookback windows `{20, 40, 60}` with Z-score entries `{1.25, 1.50, 1.75}` provides `9` correlated trials; reported PSR and 9-trial Deflated Sharpe Ratio (`dsr_iid_9`) values are illustrative IID approximations. Annual expanding-window walk-forward selection (choosing the prior full-year grid leader starting from 2022 with indicator warm-up and flat year-start holdings) yielded out-of-year `SPY` Z-score Sharpes of **`+0.25`** (2024), **`−1.14`** (2025), and **`−0.59`** (2026). Because model specification choices were designed with awareness of the 2022–2026 sample, genuine prospective validation requires future out-of-sample data.
