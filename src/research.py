"""
Offline Statistical Inference, Time-Series Diagnostics & Robustness Grid Generator.

Generates reproducible research artifacts under `results/` from the bundled processed
snapshot (`data/processed/es_basis_daily.csv`) without requiring live network downloads:
- `pricing.csv`: Annual cost-of-carry and implied financing summary (2022–2026).
- `ar.csv`: Within-contract AR(1) persistence, implied half-life, and Ljung-Box p-values.
- `adf.csv`: Contract-by-contract Augmented Dickey-Fuller stationarity diagnostics.
- `grid.csv`: Execution-latency (0D diagnostic vs. 1D delayed) x transaction-cost grid.
- `checks.csv`: Robustness checks across index vs. SPY legs, rebalancing policies
  (`baseline` fixed sizing, `rebalance_daily`, `rebalance_threshold`), early-close inclusion,
  interpolated term proxy, untailed sizing, and fractional contracts, complete with
  2,000-draw circular block-bootstrap Sharpe CIs and Newey-West HAC t-statistics.
- `parameters.csv`: Z-score window x entry threshold sensitivity with IID PSR / 9-trial DSR.
- `walk.csv`: Annual fixed vs. expanding-window walk-forward evaluation (2024–2026).
- `{leg}_{mode}.csv`: Full daily position and P&L ledgers (generated locally / CI artifacts;
  excluded from Git tracking to keep the repository lightweight).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kurtosis, norm, skew
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

from src.backtest import BacktestConfig, compute_performance_summary, run_backtest
from src.data_loader import load_processed_dataset
from src.pricing import (
    PricingConfig,
    attach_ois,
    compute_pricing_metrics,
    summarize_pricing_by_year,
)


def compute_statistical_inference(
    bt_df: pd.DataFrame,
    block_length: int = 20,
    n_bootstraps: int = 2000,
    hac_lags: int = 10,
    seed: int = 351,
) -> Dict[str, float]:
    """
    Compute autocorrelation-robust performance inference on daily net excess returns:
    1. Circular Block Bootstrap (2,000 resamples of 20-session blocks) for the 95%
       annualized Sharpe ratio confidence interval `[sharpe_low, sharpe_high]`.
    2. Newey-West HAC (10 lags) t-statistic for mean daily excess return (`hac_t`) and
       ex-post market beta against S&P 500 daily percentage changes (`beta`, 95% CI).
    3. Exploratory IID Probabilistic Sharpe Ratio (`psr_iid`) accounting for sample
       skewness and kurtosis (Bailey & Lopez de Prado, 2012).
    """
    net_returns = bt_df["net_return"].to_numpy(dtype=float)
    n_obs = len(net_returns)
    if n_obs < 2 or np.allclose(net_returns, 0.0) or net_returns.std(ddof=1) <= 1e-15:
        return {
            "sharpe_low": 0.0,
            "sharpe_high": 0.0,
            "hac_t": 0.0,
            "beta": 0.0,
            "beta_low": 0.0,
            "beta_high": 0.0,
            "psr_iid": 0.5,
            "se_daily": 0.0,
        }

    rng = np.random.default_rng(seed)

    n_blocks = (n_obs + block_length - 1) // block_length
    block_starts = rng.integers(n_obs, size=(n_bootstraps, n_blocks, 1))
    circular_indices = (block_starts + np.arange(block_length)) % n_obs
    boot_samples = net_returns[circular_indices.reshape(n_bootstraps, -1)[:, :n_obs]]

    boot_std = boot_samples.std(axis=1, ddof=1)
    boot_sharpes = np.divide(
        boot_samples.mean(axis=1) * np.sqrt(252.0),
        boot_std,
        out=np.full_like(boot_std, np.nan),
        where=boot_std > 0,
    )
    sharpe_low, sharpe_high = np.nanquantile(boot_sharpes, [0.025, 0.975])

    market_ret = bt_df["spot_close"].pct_change().fillna(0.0)
    beta_reg = sm.OLS(net_returns, sm.add_constant(market_ret)).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags}
    )
    mean_reg = sm.OLS(net_returns, np.ones(n_obs)).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags}
    )

    daily_sr = net_returns.mean() / net_returns.std(ddof=1)
    sr_std_err = np.sqrt(
        (
            1.0
            - skew(net_returns) * daily_sr
            + (kurtosis(net_returns, fisher=False) - 1.0) * (daily_sr**2) / 4.0
        )
        / (n_obs - 1)
    )

    return {
        "sharpe_low": float(sharpe_low),
        "sharpe_high": float(sharpe_high),
        "hac_t": float(mean_reg.tvalues[0]),
        "beta": float(beta_reg.params.iloc[1]),
        "beta_low": float(beta_reg.conf_int().iloc[1, 0]),
        "beta_high": float(beta_reg.conf_int().iloc[1, 1]),
        "psr_iid": float(norm.cdf(daily_sr / sr_std_err)),
        "se_daily": float(sr_std_err),
    }


def estimate_ar1_dynamics(priced_df: pd.DataFrame) -> Dict[str, float]:
    """
    Estimate pooled within-contract AR(1) persistence `phi` on adjacent eligible
    mispricing observations (`m_t = c + phi * m_{t-1} + e_t`), implied half-life
    `ln(0.5) / ln(phi)`, and Ljung-Box(10) residual autocorrelation p-value.
    """
    mispricing = priced_df["mispricing_bps"]
    same_contract = priced_df["contract_code"].eq(priced_df["contract_code"].shift(1))
    adjacent_pairs = pd.concat([mispricing, mispricing.shift(1)], axis=1).loc[same_contract].dropna()

    ar_reg = sm.OLS(adjacent_pairs.iloc[:, 0], sm.add_constant(adjacent_pairs.iloc[:, 1])).fit()
    phi = float(ar_reg.params.iloc[1])
    half_life = float(np.log(0.5) / np.log(phi)) if 0.0 < phi < 1.0 else np.nan
    lb10_pval = float(acorr_ljungbox(ar_reg.resid, lags=[10])["lb_pvalue"].iloc[0])

    return {
        "pairs": int(len(adjacent_pairs)),
        "phi": phi,
        "half_life": half_life,
        "lb10_p": lb10_pval,
    }


# Backward-compatible aliases
inference = compute_statistical_inference
dynamics = estimate_ar1_dynamics


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    raw_df = load_processed_dataset(auto_build=False)
    baseline_priced = compute_pricing_metrics(raw_df)

    # 1. Annual pricing & implied repo summary
    summarize_pricing_by_year(baseline_priced).to_csv(out_dir / "pricing.csv")

    # 2. Within-contract AR(1) persistence & contract-level ADF diagnostics
    ar_rows = [
        {"year": yr_label, **estimate_ar1_dynamics(sub_df)}
        for yr_label, sub_df in [("all", baseline_priced), *baseline_priced.groupby(baseline_priced.index.year)]
    ]
    pd.DataFrame(ar_rows).to_csv(out_dir / "ar.csv", index=False)

    adf_rows = [
        {
            "contract": contract_code,
            "adf_p": float(
                adfuller(contract_df["mispricing_bps"].dropna(), maxlag=3, result_object=False)[1]
            ),
        }
        for contract_code, contract_df in baseline_priced.groupby("contract_code")
        if contract_df["mispricing_bps"].count() > 30
    ]
    pd.DataFrame(adf_rows).to_csv(out_dir / "adf.csv", index=False)

    # 3. Scenario grids, rebalancing comparisons, parameter grid & walk-forward checks
    pricing_scenarios = {
        "baseline": baseline_priced,
        "include_early": compute_pricing_metrics(raw_df, PricingConfig(exclude_early=False)),
        "term_proxy": compute_pricing_metrics(raw_df, PricingConfig(rate_benchmark="term_proxy")),
    }
    ois_path = Path("data/ois.csv")
    if ois_path.exists():
        ois_df = pd.read_csv(ois_path, index_col=0, parse_dates=True)
        pricing_scenarios["ois"] = compute_pricing_metrics(
            attach_ois(raw_df, ois_df), PricingConfig(rate_benchmark="ois")
        )

    grid_rows = []
    check_rows = []
    walk_rows = []
    param_rows = []

    for spot_leg in ["index", "spy"]:
        for strat_mode in ["zscore_mean_reversion", "no_arbitrage_band"]:
            base_cfg = BacktestConfig(
                strategy_mode=strat_mode,
                spot_leg=spot_leg,
                integer_contracts=(spot_leg == "spy"),
                rebalance_mode="fixed",
            )
            tag = {"leg": spot_leg, "mode": strat_mode}

            # Latency x transaction-cost sensitivity grid
            for lag_days in [1, 0]:
                for cost_bps in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]:
                    bt_grid = run_backtest(
                        baseline_priced,
                        replace(base_cfg, execution_lag_days=lag_days, one_way_cost_bps=cost_bps),
                    )
                    grid_rows.append(
                        {
                            **tag,
                            "lag": lag_days,
                            "cost": cost_bps,
                            **compute_performance_summary(bt_grid),
                        }
                    )

            # Specification & rebalancing robustness checks
            scenario_specs = [
                ("baseline", pricing_scenarios["baseline"], base_cfg),
                (
                    "rebalance_daily",
                    pricing_scenarios["baseline"],
                    replace(base_cfg, rebalance_mode="daily"),
                ),
                (
                    "rebalance_threshold",
                    pricing_scenarios["baseline"],
                    replace(base_cfg, rebalance_mode="threshold", rebalance_threshold_pct=0.02),
                ),
                ("include_early", pricing_scenarios["include_early"], base_cfg),
                ("term_proxy", pricing_scenarios["term_proxy"], base_cfg),
                ("untailed", baseline_priced, replace(base_cfg, tailed=False)),
                (
                    "fractional",
                    baseline_priced,
                    replace(base_cfg, integer_contracts=False),
                ),
            ]
            if "ois" in pricing_scenarios:
                scenario_specs.append(("ois", pricing_scenarios["ois"], base_cfg))

            for scen_name, scen_frame, scen_cfg in scenario_specs:
                bt_scen = run_backtest(scen_frame, scen_cfg)
                check_rows.append(
                    {
                        **tag,
                        "scenario": scen_name,
                        **compute_performance_summary(bt_scen),
                        **compute_statistical_inference(bt_scen),
                    }
                )
                if scen_name == "baseline":
                    ledger_cols = [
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
                    bt_scen[ledger_cols].to_csv(out_dir / f"{spot_leg}_{strat_mode}.csv")

            # Annual fixed-parameter out-of-year slices (2024-2026)
            for eval_year in [2024, 2025, 2026]:
                year_slice = baseline_priced.loc[str(eval_year)]
                walk_rows.append(
                    {
                        **tag,
                        "year": eval_year,
                        "rule": "fixed",
                        **compute_performance_summary(run_backtest(year_slice, base_cfg)),
                    }
                )

            # Z-score hyperparameter grid & retrospective expanding-window walk-forward
            if strat_mode == "zscore_mean_reversion":
                candidates = []
                for win_len in (20, 40, 60):
                    win_frame = compute_pricing_metrics(
                        raw_df, PricingConfig(zscore_window=win_len)
                    )
                    for z_ent in (1.25, 1.5, 1.75):
                        cand_cfg = replace(base_cfg, z_entry=z_ent)
                        candidates.append((win_len, win_frame, cand_cfg))
                        bt_cand = run_backtest(win_frame, cand_cfg)
                        param_rows.append(
                            {
                                **tag,
                                "window": win_len,
                                "entry": z_ent,
                                **compute_performance_summary(bt_cand),
                                **compute_statistical_inference(bt_cand),
                            }
                        )

                for eval_year in [2024, 2025, 2026]:

                    def _train_sharpe(candidate_tuple):
                        _, cand_frame, cand_cfg = candidate_tuple
                        train_slice = cand_frame[cand_frame.index.year < eval_year]
                        return compute_performance_summary(run_backtest(train_slice, cand_cfg))[
                            "net_sharpe"
                        ]

                    best_win, best_frame, best_cfg = max(candidates, key=_train_sharpe)
                    walk_rows.append(
                        {
                            **tag,
                            "year": eval_year,
                            "rule": "expanding",
                            "window": best_win,
                            "entry": best_cfg.z_entry,
                            **compute_performance_summary(
                                run_backtest(best_frame.loc[str(eval_year)], best_cfg)
                            ),
                        }
                    )

    param_df = pd.DataFrame(param_rows)
    # Exploratory 9-trial IID Deflated Sharpe Ratio approximation (Bailey & Lopez de Prado, 2014)
    n_trials = 9
    euler_gamma = 0.5772156649
    expected_max_z = (1.0 - euler_gamma) * norm.ppf(1.0 - 1.0 / n_trials) + euler_gamma * norm.ppf(
        1.0 - 1.0 / (n_trials * np.e)
    )
    sr_hurdle = (
        param_df.groupby("leg")["net_sharpe"].transform("std") / np.sqrt(252.0) * expected_max_z
    )
    param_df["dsr_iid_9"] = norm.cdf(
        (param_df["net_sharpe"] / np.sqrt(252.0) - sr_hurdle) / param_df["se_daily"]
    )

    for filename, table_rows in [
        ("grid", grid_rows),
        ("checks", check_rows),
        ("walk", walk_rows),
        ("parameters", param_df),
    ]:
        pd.DataFrame(table_rows).to_csv(out_dir / f"{filename}.csv", index=False)

    baseline_summary = pd.DataFrame(check_rows).query("scenario == 'baseline'")[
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
    print(baseline_summary.to_string(index=False))


if __name__ == "__main__":
    main()
