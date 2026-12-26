# ES basis research

How much of an S&P 500 futures pricing discrepancy survives delayed execution, ETF tracking differences and trading costs? This project uses daily Yahoo Finance prices and FRED rates to compare an index model with a simulated SPY hedge.

## Results

The snapshot covers 1,250 sessions from 2022-01-03 through 2026-12-24. Signals are calculated after the close and filled at the next session close. The one-way pair cost is 1 bp, split equally between legs. Results are annualized excess returns on reference notional.

| Cash leg | Rule | Trades | Net annual return | Sharpe | 95% block interval for Sharpe | Max drawdown |
|---|---|---:|---:|---:|---:|---:|
| SPY, whole contracts | Z-score | 61 | −0.202% | −0.239 | [−0.785, 0.034] | −1.383% |
| SPY, whole contracts | Band | 52 | −0.275% | −0.389 | [−0.804, 0.126] | −1.747% |
| Index, fractional | Z-score | 61 | −0.018% | −0.042 | [−0.496, 0.413] | −0.764% |
| Index, fractional | Band | 52 | +0.164% | 0.341 | [−0.049, 0.710] | −0.337% |

Both SPY simulations lost money. All four intervals include zero. Daily quotes cannot establish synchronized fills. A zero-lag run uses the closing observation at the assumed fill and is included only as a look-ahead diagnostic.

[Research note](docs/quant_research_memo.md) · [Cost grid](results/grid.csv) · [Robustness](results/checks.csv) · [Retrospective walk-forward](results/walk.csv)

## Run offline with the bundled data

Use Python 3.12. Run these commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.backtest
python -m src.research
streamlit run app.py
```

The CLI backtest defaults to the theoretical index. The dashboard defaults to SPY. The research command runs both legs and writes CSV files under results. Refreshing with `python -m src.data_loader` requires network access and replaces the local snapshot through yesterday in New York. Refreshing can change the estimates. The tables above refer to the committed sample.
