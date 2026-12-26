"""Unit tests for cost-of-carry pricing, implied repo, and basis backtesting."""

import numpy as np
import pandas as pd

from src.backtest import BacktestConfig, compute_performance_summary, run_backtest
from src.pricing import PricingConfig, compute_pricing_metrics


def _make_synthetic_dataset(n_days: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range("2024-04-01", periods=n_days)
    expiry = pd.Timestamp("2024-09-20")
    spot = pd.Series(5200.0 + np.linspace(0, 100, n_days), index=dates)
    r_sofr = pd.Series(0.052, index=dates)
    r_tbill = pd.Series(0.051, index=dates)
    div_y = pd.Series(0.013, index=dates)

    days_to_exp = (expiry - dates).days
    tau = days_to_exp / 365.0

    # Fair value + fast mean-reverting mispricing oscillation (period ~8 days vs 20-day window)
    fair = spot * np.exp((r_sofr - div_y) * tau)
    wave_bps = 25.0 * np.sin(np.linspace(0, 20 * np.pi, n_days))
    futures = fair + spot * (wave_bps * 1e-4)

    df = pd.DataFrame(
        {
            "spot_open": spot,
            "spot_close": spot,
            "futures_close": futures,
            "r_sofr_cont": r_sofr,
            "r_tbill_cont": r_tbill,
            "div_yield_cont": div_y,
            "active_expiry": expiry,
            "contract_code": "ESU24",
            "days_to_expiry": days_to_exp,
            "time_to_maturity": tau,
            "trading_days_to_expiry": np.arange(n_days, 0, -1),
            "is_soq_settlement": False,
            "is_roll_date": False,
            "in_roll_window": False,
            "basis_points_raw": futures - spot,
            "basis_points": futures - spot,
        },
        index=dates,
    )
    return df


def test_exact_cost_of_carry_and_implied_repo_inversion():
    df = _make_synthetic_dataset(40)
    # Force exact frictionless pricing (zero mispricing)
    df["futures_close"] = df["spot_close"] * np.exp(
        (df["r_sofr_cont"] - df["div_yield_cont"]) * df["time_to_maturity"]
    )
    priced = compute_pricing_metrics(df, PricingConfig(rate_benchmark="sofr"))

    assert np.allclose(priced["mispricing_bps"], 0.0, atol=1e-8)
    assert np.allclose(priced["implied_repo_cont"], priced["r_sofr_cont"], atol=1e-8)
    assert np.allclose(priced["financing_spread_sofr_bps"], 0.0, atol=1e-6)
    assert (priced["arb_breach_signal"] == 0).all()

    # Tailed hedge check: holding Cash-and-Carry when mispricing == 0 and spreads == 0
    # yields virtually zero residual beta leakage even as Spot rises +100 pts
    priced["mispricing_zscore"] = 2.5
    bt_neutral = run_backtest(
        priced,
        BacktestConfig(
            one_way_cost_bps=0.0, borrow_spread_bps=0.0, lend_spread_bps=0.0
        ),
    )
    assert abs(compute_performance_summary(bt_neutral)["net_total_return_pct"]) < 0.005


def test_soq_day_is_masked_from_mispricing_and_never_held_in_backtest():
    df = _make_synthetic_dataset(60)
    # Corrupt last day as an asynchronous 9:30am SOQ settlement day with huge fake -90pt gap
    df.iloc[-1, df.columns.get_loc("is_soq_settlement")] = True
    df.iloc[-1, df.columns.get_loc("trading_days_to_expiry")] = 0
    df.iloc[-1, df.columns.get_loc("futures_close")] = df["spot_close"].iloc[-1] - 90.0

    priced = compute_pricing_metrics(df)
    assert np.isnan(priced["mispricing_bps"].iloc[-1])
    assert priced["arb_breach_signal"].iloc[-1] == 0

    bt = run_backtest(
        priced, BacktestConfig(execution_lag_days=1, flatten_days_before_expiry=2)
    )
    assert bt["held_position"].iloc[-1] == 0
    assert bt["gross_return"].iloc[-1] == 0.0


def test_mean_reverting_basis_wave_is_profitable_before_excessive_costs():
    df = _make_synthetic_dataset(80)
    priced = compute_pricing_metrics(df, PricingConfig(zscore_window=20))

    bt_zero_cost = run_backtest(
        priced,
        BacktestConfig(
            strategy_mode="zscore_mean_reversion",
            z_entry=1.0,
            z_exit=0.1,
            one_way_cost_bps=0.0,
            borrow_spread_bps=0.0,
            lend_spread_bps=0.0,
            execution_lag_days=1,
        ),
    )
    bt_high_cost = run_backtest(
        priced,
        BacktestConfig(
            strategy_mode="zscore_mean_reversion",
            z_entry=1.0,
            z_exit=0.1,
            one_way_cost_bps=15.0,
            borrow_spread_bps=0.0,
            lend_spread_bps=0.0,
            execution_lag_days=1,
        ),
    )

    stats_zero = compute_performance_summary(bt_zero_cost)
    stats_high = compute_performance_summary(bt_high_cost)

    assert stats_zero["num_trades"] >= 1
    assert stats_zero["net_total_return_pct"] > 0.0
    assert stats_high["net_total_return_pct"] < stats_zero["net_total_return_pct"]
