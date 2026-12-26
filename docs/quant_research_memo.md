# ES basis, funding proxies and the cost of delayed execution

## What the observations support

We estimated equity financing from daily S&P 500 futures prices, then traded the same signal dates under different hedge policies. The default fixes entry quantities, executes one session after the signal and charges 1 bp per one-way pair. The sample spans 1,250 sessions from 2022-01-03 to 2026-12-24.

| Cash leg | Signal | Net annual excess return | Net Sharpe | 95% block interval | HAC t for mean |
|---|---|---:|---:|---:|---:|
| Index | Z-score | −0.014% | −0.033 | [−0.486, 0.424] | −0.13 |
| Index | Band | +0.185% | +0.382 | [0.005, 0.756] | +1.70 |
| SPY | Z-score | −0.190% | −0.228 | [−0.764, 0.046] | −1.48 |
| SPY | Band | −0.239% | −0.338 | [−0.753, 0.178] | −1.05 |

Only the fixed index band has a bootstrap interval entirely above zero, with a lower endpoint of 0.005. Its HAC mean t-statistic is below the conventional two-sided 5% normal cutoff of 1.96. The daily and threshold index band intervals both include zero. These unadjusted comparisons across related specifications provide limited evidence of a persistent edge. Both SPY intervals include zero under every sizing policy. [Results by policy](../results/rebalancing.csv)

The mean implied financing spread peaked at 66.58 bp in 2024. That year, 62.45% of eligible observations were inside the pricing band. The [annual table](../README.md#the-implied-financing-cycle) uses matched observations for the spread and a broader sample for the SOFR column.

### A large loss on April 10, 2025

The fixed SPY band lost 1.088% on April 10, 2025 alone. On April 9 SPY closed at 548.62 and the index at 5,456.90. Their next daily changes diverged substantially. We retained those observations. Daily data alone cannot distinguish tracking differences, quote timing and execution effects. All 20 observed SPY ex-dates coincide with excluded settlement days, so the baseline earns no SPY distributions. The distribution accounting is tested separately with a synthetic cash flow.

## Information and pricing

- Inputs are unadjusted Yahoo Finance closes for ES=F, ^GSPC and SPY, SPY actions, and the [SOFR](https://fred.stlouisfed.org/series/SOFR) and [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) series. VIX is for display. Revisions can enter historical downloads.
- The loader uses the observation before the latest nonmissing rate date on or before each equity session. This approximates next-business-day availability and can be conservative at the feed boundary. See the [New York Fed publication convention](https://www.newyorkfed.org/markets/reference-rates/additional-information-about-reference-rates). The value dates are stored and stale inputs rejected. Actual intraday publication timestamps and vintage data remain unverified.
- Assume the Yahoo front contract changes after quarterly settlement. XNYS sessions proxy the settlement calendar. Expiry is the third Friday or preceding session. Check the vendor mapping against contract-specific data before trading. The snapshot excludes 20 settlement days and 11 early closes from pricing signals. The strategy exits before early closes. The include_early comparison relaxes that rule.
- With maturity T in years, fair value is S exp((r−q)T). The dividend estimate q is log(1 + trailing 365-day SPY distributions / SPY close + 0.000945). Implied financing is q + log(F/S)/T for at least seven calendar days remaining. A spread over overnight rates can reflect the yield curve, dividend forecasting and market frictions. These data do not establish dealer constraints as the cause.
- Default r is a flat SOFR proxy. The term_proxy scenario linearly blends overnight SOFR and three-month Treasury rates over 91 days. This mixes instruments. To evaluate genuine OIS inputs, supply data/ois.csv with availability dates in the first column, integer tenor days as headers spanning 1 to 100 or more, and continuously compounded annual decimal zero rates. The research command interpolates prior available curves and rejects stale or incomplete coverage. No historical OIS curve is bundled. The default cash funding input is SOFR plus 40 bp for borrowing or less 20 bp for lending. It can be selected independently.

## Execution and attribution

With spot index $S$, observed ES futures price $F$, continuous rate $r$, dividend estimate $q$ and years to expiry $T$, the model computes

$$F^*=S e^{(r-q)T}, \qquad r_{implied}=q+\log(F/S)/T, \qquad m=10^4(F-F^*)/S.$$

The Z-score standardizes $m$ against its rolling mean and sample standard deviation. The band uses the two bounds below, with $c=0.0004$.

$$F^+=S(1+c)e^{(r+0.004-q)T}, \qquad F^-=S(1-c)e^{(r-0.002-q)T}.$$


Z uses 40 eligible observations including the signal close. Enter short basis above 1.5 and exit at or below 0.25. Enter long basis below −1.5 and exit at or above −0.25. Overshoots count. The band rule enters above S(1+c) exp((r+0.004−q)T) or below S(1−c) exp((r−0.002−q)T), with c = 4 bp as a fixed round-trip signal buffer. Exit on crossing fair value. Execution costs are varied independently to isolate cost sensitivity.

Orders use signal-time prices. Flatten at least two trading sessions before expiry and liquidate at the sample end. No roll return is earned. The SPY simulation sizes whole [ES contracts](https://www.cmegroup.com/markets/equities/sp/e-mini-sandp500/specs.html) using $10 million divided by 50 times fair value, rounded to the nearest contract. Match shares to the resulting hedge notional. The index case uses fractional units. The untailed comparison substitutes the spot index for fair value in sizing.

### How sizing affects the result

At the signal close, let $C$ be target dollars, $H=F^*$ the hedge reference, $P$ the cash price and $p$ the signed futures direction. Entry quantities before rounding are

$$N=p C/(50H), \qquad Q=-50 N H/P.$$

For whole contracts, round $N$ first and then compute and round SPY shares $Q$. The three policies hold signal dates, exits and information timing constant.

- **Fixed** retains $N$ and $Q$ until the position closes. Exposure drifts with prices.
- **Daily** updates both targets at each eligible close. Only executed quantity changes incur costs.
- **Threshold** updates both targets when $\left|50\, |N_{\mathrm{held}}| H-C\right|/C > 0.05$. Exactly 5% leaves quantities unchanged. The test uses the latest available signal close and the last executed contract count. The threshold controls reference notional drift, not hedge error.

Mandatory exits override sizing. For the SPY band, fixed quantities reduced cumulative cost by 4.16 bp compared with daily resizing. Gross annual excess return also changed from −0.056% to −0.029%. Even before execution fees, this band specification lost money. The corresponding fixed Z-score earned +0.055% before fees. See the [cost grid](../results/grid.csv). Same-close results use information unavailable when an order would have to be submitted and serve only as a timing diagnostic.

Daily P&L includes futures variation, cash price change, ex-date SPY distributions or modeled index accrual, and financing over calendar days. Costs apply to absolute changes in shares and contracts at execution prices, including resizing and liquidation. Daily returns divide by fixed reference notional and are compounded into a normalized performance index. Drawdown starts at one. Sortino uses zero as the target and all days in the denominator. Actual borrow availability, payment delays, collateral, market impact, margin calls and intraday spread data remain outside the model.

## Diagnostics and limitations

- [AR estimates](../results/ar.csv) use adjacent eligible observations within the same contract. The pooled coefficient is 0.763, implying a model half-life of 2.56 sessions. Strong residual autocorrelation weakens that interpretation. The pooled Ljung–Box check concatenates eligible residuals. [ADF tests](../results/adf.csv) are exploratory short-sample diagnostics by contract.
- Sharpe uses 252 days. Percentile intervals use 2,000 circular 20-session block resamples with seed 351. HAC mean tests and daily market beta regressions use ten lags. The beta comparison includes flat days. No fixed neutrality bound is assumed.
- [Parameter tests](../results/parameters.csv) cross windows of 20, 40 and 60 sessions with entries of 1.25, 1.5 and 1.75. PSR and nine-trial deflation are illustrative IID approximations. Correlated trials and serial dependence limit their interpretation.
- [Walk-forward results](../results/walk.csv) start each year flat with historical indicator warm-up. The expanding rule selects the best net training Sharpe using only complete preceding years starting in 2022. The selected SPY Z-score Sharpes for 2024, 2025 and 2026 were 0.25, −1.14 and −0.59. The research design had already seen the sample. Independent prospective validation requires new observations.

## Reproduction

See the [environment and dashboard instructions](../README.md#run-the-dashboard). Run `python -m src.research` to build all summaries and the four fixed-quantity ledgers. In `results/daily/spy_no_arbitrage_band.csv`, inspect the April 9 and 10 rows together. The first row gives the quantities earning the next price move. Costs apply on the date the quantities change. GitHub Actions also uploads the four ledgers as **daily-ledgers**.

In [walk.csv](../results/walk.csv), `fixed_parameters` refers to unchanged signal settings. Both the fixed-parameter and expanding runs use fixed entry quantities. In [checks.csv](../results/checks.csv), `baseline` uses the same fixed sizing while `daily` and `threshold` change only the sizing rule.
