"""Reproduce the report from the committed snapshot without network access.

Run the same entry and exit rules under three sizing policies. Each inference
row uses the same bootstrap seed so differences are independent of resample
selection. Parameter searches and annual folds use the default fixed quantities.
Daily ledgers are regenerated separately from version-controlled summary tables.
"""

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
from src.backtest import (
    REBALANCE_MODES,
    BacktestConfig,
    run_backtest,
    compute_performance_summary,
)


def inference(backtest):
    """Circular 20-session bootstrap plus HAC estimates of mean and beta.

    Wrap blocks at the sample boundary. Preserve daily dependence inside
    each block and annualize the simulated Sharpe ratios by sqrt(252).
    """
    returns = backtest.net_return.to_numpy()
    rng = np.random.default_rng(351)
    days = len(returns)
    block_indices = (
        rng.integers(days, size=(2000, (days + 19) // 20, 1)) + np.arange(20)
    ) % days
    samples = returns[block_indices.reshape(2000, -1)[:, :days]]
    sample_volatility = samples.std(axis=1, ddof=1)
    sharpe_draws = np.divide(
        samples.mean(axis=1) * np.sqrt(252),
        sample_volatility,
        out=np.full_like(sample_volatility, np.nan),
        where=sample_volatility > 0,
    )
    lower, upper = np.nanquantile(sharpe_draws, [0.025, 0.975])
    market = backtest.spot_close.pct_change().fillna(0)
    market_model = sm.OLS(returns, sm.add_constant(market)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 10}
    )
    mean = sm.OLS(returns, np.ones(days)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    daily_sharpe = returns.mean() / returns.std(ddof=1)
    sharpe_error = np.sqrt(
        (
            1
            - skew(returns) * daily_sharpe
            + (kurtosis(returns, fisher=False) - 1) * daily_sharpe**2 / 4
        )
        / (days - 1)
    )
    return dict(
        sharpe_low=lower,
        sharpe_high=upper,
        hac_t=mean.tvalues[0],
        beta=market_model.params.iloc[1],
        beta_low=market_model.conf_int().iloc[1, 0],
        beta_high=market_model.conf_int().iloc[1, 1],
        psr_iid=norm.cdf(daily_sharpe / sharpe_error),
        se_daily=sharpe_error,
    )


def dynamics(priced):
    """Fit AR(1) on adjacent valid closes within one contract.

    A shock decays to half its magnitude after log(0.5)/log(phi) sessions
    for a positive stationary coefficient phi.
    """
    mispricing = priced.mispricing_bps
    pairs = (
        pd.concat([mispricing, mispricing.shift()], axis=1)
        .loc[priced.contract_code.eq(priced.contract_code.shift())]
        .dropna()
    )
    model = sm.OLS(pairs.iloc[:, 0], sm.add_constant(pairs.iloc[:, 1])).fit()
    phi = model.params.iloc[1]
    return dict(
        pairs=len(pairs),
        phi=phi,
        half_life=np.log(0.5) / np.log(phi) if 0 < phi < 1 else np.nan,
        lb10_p=acorr_ljungbox(model.resid, lags=[10]).lb_pvalue.iloc[0],
    )


def annual_folds(priced, config, years):
    """Start each evaluation year flat with indicators warmed on prior data."""
    for year in years:
        simulation = run_backtest(priced.loc[str(year)], config)
        yield dict(
            year=year,
            rule="fixed_parameters",
            **compute_performance_summary(simulation),
        )


def parameter_search(market_data, config, years):
    """Choose the entry threshold and window using only prior calendar years."""
    candidates = []
    parameters = []
    folds = []
    for window in (20, 40, 60):
        priced = compute_pricing_metrics(
            market_data, PricingConfig(zscore_window=window)
        )
        for entry in (1.25, 1.5, 1.75):
            candidate = replace(config, z_entry=entry)
            candidates.append((window, priced, candidate))
            simulation = run_backtest(priced, candidate)
            parameters.append(
                dict(
                    window=window,
                    entry=entry,
                    **compute_performance_summary(simulation),
                    **inference(simulation),
                )
            )
    for year in years:

        def training_sharpe(item):
            _, history, candidate = item
            training = history[history.index.year < year]
            return compute_performance_summary(run_backtest(training, candidate))[
                "net_sharpe"
            ]

        best_window, best_history, best_config = max(candidates, key=training_sharpe)
        evaluation = run_backtest(best_history.loc[str(year)], best_config)
        folds.append(
            dict(
                year=year,
                rule="expanding",
                window=best_window,
                entry=best_config.z_entry,
                **compute_performance_summary(evaluation),
            )
        )
    return parameters, folds


def write_ledger(simulation, path):
    """Expose executed quantities, changes and daily P&L for local audit."""
    columns = [
        "target_position",
        "executed_position_close",
        "held_position",
        "contracts",
        "shares",
        "resized",
        "spot_turnover",
        "es_turnover",
        "gross_return",
        "cost_drag",
        "net_return",
        "net_equity",
        "drawdown",
    ]
    simulation[columns].to_csv(path)


def main():
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    market_data = load_processed_dataset(False)
    priced = compute_pricing_metrics(market_data)
    summarize_pricing_by_year(priced).to_csv(output_dir / "pricing.csv")
    pd.DataFrame(
        [
            dict(year=year, **dynamics(group))
            for year, group in [("all", priced), *priced.groupby(priced.index.year)]
        ]
    ).to_csv(output_dir / "ar.csv", index=False)
    # Separate ADF regressions avoid crossing contract boundaries.
    pd.DataFrame(
        [
            dict(
                contract=contract,
                adf_p=adfuller(
                    group.mispricing_bps.dropna(), maxlag=3, result_object=False
                )[1],
            )
            for contract, group in priced.groupby("contract_code")
            if group.mispricing_bps.count() > 30
        ]
    ).to_csv(output_dir / "adf.csv", index=False)
    daily_dir = output_dir / "daily"
    daily_dir.mkdir(exist_ok=True)
    years = [year for year in priced.index.year.unique() if year >= 2024]
    grid = []
    checks = []
    walk = []
    parameters = []
    scenarios = {
        "baseline": priced,
        "include_early": compute_pricing_metrics(
            market_data, PricingConfig(exclude_early=False)
        ),
        "term_proxy": compute_pricing_metrics(
            market_data, PricingConfig(rate_benchmark="term_proxy")
        ),
    }
    curve = Path("data/ois.csv")
    if curve.exists():
        scenarios["ois"] = compute_pricing_metrics(
            attach_ois(market_data, pd.read_csv(curve, index_col=0, parse_dates=True)),
            PricingConfig(rate_benchmark="ois"),
        )
    for leg in ["index", "spy"]:
        for strategy in ["zscore_mean_reversion", "no_arbitrage_band"]:
            config = BacktestConfig(
                strategy_mode=strategy, spot_leg=leg, integer_contracts=leg == "spy"
            )
            tag = dict(leg=leg, mode=strategy, rebalance_mode=config.rebalance_mode)
            for lag in [1, 0]:
                for cost in [0, 0.5, 1, 2, 3, 5]:
                    simulation = run_backtest(
                        priced,
                        replace(config, execution_lag_days=lag, one_way_cost_bps=cost),
                    )
                    grid.append(
                        dict(
                            **tag,
                            lag=lag,
                            cost=cost,
                            **compute_performance_summary(simulation),
                        )
                    )

            experiments = {
                **scenarios,
                "untailed": priced,
                "fractional": priced,
                "daily": priced,
                "threshold": priced,
            }
            for scenario, inputs in experiments.items():
                policy = (
                    scenario if scenario in REBALANCE_MODES else config.rebalance_mode
                )
                settings = replace(
                    config,
                    tailed=scenario != "untailed",
                    integer_contracts=config.integer_contracts
                    and scenario != "fractional",
                    rebalance_mode=policy,
                )
                simulation = run_backtest(inputs, settings)
                checks.append(
                    dict(
                        leg=leg,
                        mode=strategy,
                        rebalance_mode=policy,
                        scenario=scenario,
                        **compute_performance_summary(simulation),
                        **inference(simulation),
                    )
                )
                if scenario == "baseline":
                    write_ledger(simulation, daily_dir / f"{leg}_{strategy}.csv")

            walk.extend({**tag, **row} for row in annual_folds(priced, config, years))
            if strategy == "zscore_mean_reversion":
                trials, folds = parameter_search(market_data, config, years)
                parameters.extend({**tag, **row} for row in trials)
                walk.extend({**tag, **row} for row in folds)
    trial_summary = pd.DataFrame(parameters)
    # Exploratory independent-trial approximation, not a correction for serial dependence.
    trial_count = 9
    hurdle = (
        trial_summary.groupby("leg").net_sharpe.transform("std")
        / np.sqrt(252)
        * (
            0.422784 * norm.ppf(1 - 1 / trial_count)
            + 0.577216 * norm.ppf(1 - 1 / (trial_count * np.e))
        )
    )
    trial_summary["dsr_iid_9"] = norm.cdf(
        (trial_summary.net_sharpe / np.sqrt(252) - hurdle) / trial_summary.se_daily
    )
    for name, rows in [
        ("grid", grid),
        ("checks", checks),
        ("walk", walk),
        ("parameters", trial_summary),
    ]:
        pd.DataFrame(rows).to_csv(output_dir / f"{name}.csv", index=False)
    comparison = pd.DataFrame(checks).query(
        "scenario in ['baseline','daily','threshold']"
    )
    comparison.to_csv(output_dir / "rebalancing.csv", index=False)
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
