"""Reproduce scenario grids and retrospective diagnostics without downloading data."""

from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, skew, kurtosis
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from src.data_loader import load_processed_dataset
from src.pricing import (
    PricingConfig,
    compute_pricing_metrics,
    attach_ois,
    summarize_pricing_by_year,
)
from src.backtest import BacktestConfig, run_backtest, compute_performance_summary


def inference(b):
    x = b.net_return.to_numpy()
    rng = np.random.default_rng(351)
    n = len(x)
    idx = (rng.integers(n, size=(2000, (n + 19) // 20, 1)) + np.arange(20)) % n
    samples = x[idx.reshape(2000, -1)[:, :n]]
    sigma = samples.std(axis=1, ddof=1)
    sims = np.divide(
        samples.mean(axis=1) * np.sqrt(252),
        sigma,
        out=np.full_like(sigma, np.nan),
        where=sigma > 0,
    )
    lo, hi = np.nanquantile(sims, [0.025, 0.975])
    market = b.spot_close.pct_change().fillna(0)
    reg = sm.OLS(x, sm.add_constant(market)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 10}
    )
    mean = sm.OLS(x, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    sr = x.mean() / x.std(ddof=1)
    se = np.sqrt(
        (1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) * sr**2 / 4) / (n - 1)
    )
    return dict(
        sharpe_low=lo,
        sharpe_high=hi,
        hac_t=mean.tvalues[0],
        beta=reg.params.iloc[1],
        beta_low=reg.conf_int().iloc[1, 0],
        beta_high=reg.conf_int().iloc[1, 1],
        psr_iid=norm.cdf(sr / se),
        se_daily=se,
    )


def dynamics(p):
    x = p.mispricing_bps
    pairs = (
        pd.concat([x, x.shift()], axis=1)
        .loc[p.contract_code.eq(p.contract_code.shift())]
        .dropna()
    )
    reg = sm.OLS(pairs.iloc[:, 0], sm.add_constant(pairs.iloc[:, 1])).fit()
    phi = reg.params.iloc[1]
    return dict(
        pairs=len(pairs),
        phi=phi,
        half_life=np.log(0.5) / np.log(phi) if 0 < phi < 1 else np.nan,
        lb10_p=acorr_ljungbox(reg.resid, lags=[10]).lb_pvalue.iloc[0],
    )


def main():
    out = Path("results")
    out.mkdir(exist_ok=True)
    d = load_processed_dataset(False)
    p = compute_pricing_metrics(d)
    summarize_pricing_by_year(p).to_csv(out / "pricing.csv")
    pd.DataFrame(
        [dict(year=y, **dynamics(g)) for y, g in [("all", p), *p.groupby(p.index.year)]]
    ).to_csv(out / "ar.csv", index=False)
    # Separate ADF regressions avoid crossing contract boundaries.
    pd.DataFrame(
        [
            dict(
                contract=k,
                adf_p=adfuller(
                    g.mispricing_bps.dropna(), maxlag=3, result_object=False
                )[1],
            )
            for k, g in p.groupby("contract_code")
            if g.mispricing_bps.count() > 30
        ]
    ).to_csv(out / "adf.csv", index=False)
    grid = []
    checks = []
    walk = []
    params = []
    scenarios = {
        "baseline": p,
        "include_early": compute_pricing_metrics(d, PricingConfig(exclude_early=False)),
        "term_proxy": compute_pricing_metrics(
            d, PricingConfig(rate_benchmark="term_proxy")
        ),
    }
    curve = Path("data/ois.csv")
    if curve.exists():
        scenarios["ois"] = compute_pricing_metrics(
            attach_ois(d, pd.read_csv(curve, index_col=0, parse_dates=True)),
            PricingConfig(rate_benchmark="ois"),
        )
    for leg in ["index", "spy"]:
        for mode in ["zscore_mean_reversion", "no_arbitrage_band"]:
            cfg = BacktestConfig(
                strategy_mode=mode, spot_leg=leg, integer_contracts=leg == "spy"
            )
            tag = dict(leg=leg, mode=mode)
            for lag in [1, 0]:
                for cost in [0, 0.5, 1, 2, 3, 5]:
                    bt = run_backtest(
                        p, replace(cfg, execution_lag_days=lag, one_way_cost_bps=cost)
                    )
                    grid.append(
                        dict(
                            **tag, lag=lag, cost=cost, **compute_performance_summary(bt)
                        )
                    )
            for name, frame in {**scenarios, "untailed": p, "fractional": p}.items():
                b = run_backtest(
                    frame,
                    replace(
                        cfg,
                        tailed=name != "untailed",
                        integer_contracts=cfg.integer_contracts
                        and name != "fractional",
                    ),
                )
                checks.append(
                    dict(
                        **tag,
                        scenario=name,
                        **compute_performance_summary(b),
                        **inference(b),
                    )
                )
                if name == "baseline":
                    b[
                        [
                            "target_position",
                            "executed_position_close",
                            "contracts",
                            "shares",
                            "gross_return",
                            "cost_drag",
                            "net_return",
                            "net_equity",
                            "drawdown",
                        ]
                    ].to_csv(out / f"{leg}_{mode}.csv")
            for year in [2024, 2025, 2026]:
                test = p.loc[str(year)]
                walk.append(
                    dict(
                        **tag,
                        year=year,
                        rule="fixed",
                        **compute_performance_summary(run_backtest(test, cfg)),
                    )
                )
            if mode.startswith("z"):
                candidates = []
                for window in (20, 40, 60):
                    frame = compute_pricing_metrics(
                        d, PricingConfig(zscore_window=window)
                    )
                    for entry in (1.25, 1.5, 1.75):
                        c = replace(cfg, z_entry=entry)
                        candidates.append((window, frame, c))
                        b = run_backtest(frame, c)
                        params.append(
                            dict(
                                **tag,
                                window=window,
                                entry=entry,
                                **compute_performance_summary(b),
                                **inference(b),
                            )
                        )
                for year in [2024, 2025, 2026]:

                    def score(item):
                        _, frame, c = item
                        return compute_performance_summary(
                            run_backtest(frame[frame.index.year < year], c)
                        )["net_sharpe"]

                    w, f, c = max(candidates, key=score)
                    walk.append(
                        dict(
                            **tag,
                            year=year,
                            rule="expanding",
                            window=w,
                            entry=c.z_entry,
                            **compute_performance_summary(
                                run_backtest(f.loc[str(year)], c)
                            ),
                        )
                    )
    par = pd.DataFrame(params)
    # Exploratory independent-trial approximation, not a correction for serial dependence.
    n = 9
    hurdle = (
        par.groupby("leg").net_sharpe.transform("std")
        / np.sqrt(252)
        * (0.422784 * norm.ppf(1 - 1 / n) + 0.577216 * norm.ppf(1 - 1 / (n * np.e)))
    )
    par["dsr_iid_9"] = norm.cdf((par.net_sharpe / np.sqrt(252) - hurdle) / par.se_daily)
    for name, rows in [
        ("grid", grid),
        ("checks", checks),
        ("walk", walk),
        ("parameters", par),
    ]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    print(
        pd.DataFrame(checks)
        .query("scenario=='baseline'")[
            [
                "leg",
                "mode",
                "num_trades",
                "net_ann_return_pct",
                "net_sharpe",
                "max_drawdown_pct",
                "sharpe_low",
                "sharpe_high",
            ]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
