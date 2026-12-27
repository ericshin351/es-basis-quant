"""Regression tests covering calendar integrity, rate lags, rebalancing modes, and execution boundaries."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import BacktestConfig, compute_performance_summary, run_backtest
from src.data_loader import (
    add_rates,
    assign_cme_contract_schedule,
    load_processed_dataset,
    validate,
)
from src.pricing import attach_ois, compute_pricing_metrics
from src.research import compute_statistical_inference


@pytest.fixture
def priced_snapshot() -> pd.DataFrame:
    return compute_pricing_metrics(load_processed_dataset(auto_build=False))


def test_truncated_calendar_preserves_remaining_sessions(priced_snapshot: pd.DataFrame):
    truncated = assign_cme_contract_schedule(priced_snapshot.loc[:"2024-11-11"])
    assert truncated["trading_days_to_expiry"].equals(
        priced_snapshot.loc[truncated.index, "trading_days_to_expiry"]
    )
    assert priced_snapshot.loc["2026-12-24", "trading_days_to_expiry"] == 57


def test_missing_quote_never_misclassified_as_exchange_holiday(priced_snapshot: pd.DataFrame):
    missing_dec_soq = priced_snapshot.drop("2024-12-20")
    reassigned = assign_cme_contract_schedule(missing_dec_soq)
    assert not reassigned.loc["2024-12-19", "is_soq_settlement"]
    with pytest.raises(ValueError):
        validate(missing_dec_soq, priced_snapshot.index.min(), priced_snapshot.index.max())


def test_bond_holiday_and_publication_lag_alignment():
    rate_obs = pd.Series(
        [0.03, 0.04, 0.05],
        index=pd.to_datetime(["2024-10-10", "2024-10-11", "2024-10-15"]),
    )
    equity_days = pd.DataFrame(index=pd.to_datetime(["2024-10-14", "2024-10-15"]))
    add_rates(equity_days, rate_obs, "sofr")
    assert list(equity_days["r_sofr_raw"]) == [0.03, 0.04]
    with pytest.raises(ValueError):
        add_rates(equity_days, rate_obs.iloc[-1:], "sofr")


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_live_position_flattens_ahead_of_expiry_across_lags(priced_snapshot: pd.DataFrame, lag: int):
    window_df = priced_snapshot.loc["2024-12-02":"2024-12-24"].copy()
    window_df["mispricing_zscore"] = 3.0
    bt_res = run_backtest(window_df, BacktestConfig(execution_lag_days=lag))
    assert bt_res.loc["2024-12-17", "executed_position_close"] == -1
    assert bt_res.loc["2024-12-18":"2024-12-20", "executed_position_close"].eq(0).all()
    assert bt_res.loc[bt_res["is_soq_settlement"] | bt_res["is_roll_date"], "held_position"].eq(0).all()


def test_signal_crossing_exit_threshold_flattens_cleanly(priced_snapshot: pd.DataFrame):
    short_slice = priced_snapshot.head(6).copy()
    short_slice["mispricing_zscore"] = [2.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    bt_res = run_backtest(short_slice)
    assert bt_res["executed_position_close"].tolist() == [0, -1, 0, 0, 0, 0]


def test_spy_dividends_rebalance_modes_and_funding(priced_snapshot: pd.DataFrame):
    sample_df = priced_snapshot.head(10).copy()
    sample_df["mispricing_zscore"] = 2.0

    # 1. Default `fixed` rebalancing: locks integer contracts & shares at entry (zero mid-hold resizing cost)
    fixed_cfg = BacktestConfig(spot_leg="spy", integer_contracts=True, rebalance_mode="fixed")
    bt_fixed = run_backtest(sample_df, fixed_cfg)
    assert bt_fixed["contracts"].mod(1).eq(0).all()
    assert bt_fixed["cost_drag"].iloc[2:-1].sum() == 0.0

    # 2. `daily` dynamic rebalancing: incurs mid-hold resizing turnover when market moves
    daily_cfg = BacktestConfig(spot_leg="spy", integer_contracts=True, rebalance_mode="daily")
    bt_daily = run_backtest(sample_df, daily_cfg)
    assert bt_daily["cost_drag"].iloc[2:-1].sum() > 0.0

    # 3. `threshold` rebalancing: zero resizing under tiny drift, rebalances when drift >= threshold
    thresh_cfg = BacktestConfig(
        spot_leg="spy",
        integer_contracts=True,
        rebalance_mode="threshold",
        rebalance_threshold_pct=0.001,
    )
    bt_thresh = run_backtest(sample_df, thresh_cfg)
    assert bt_thresh["contracts"].mod(1).eq(0).all()

    # 4. Ex-date cash distribution passes directly into cash-leg return
    bumped_div_df = sample_df.copy()
    bumped_div_df.loc[bumped_div_df.index[4], "spy_dividend"] += 1.0
    bt_after_div = run_backtest(bumped_div_df, fixed_cfg)
    assert bt_after_div["net_return"].iloc[4] - bt_fixed["net_return"].iloc[4] == pytest.approx(
        bt_fixed["shares"].iloc[3] / fixed_cfg.capital
    )

    # 5. Distinct funding benchmark produces distinct gross carry return
    bt_tbill = run_backtest(
        sample_df,
        BacktestConfig(spot_leg="spy", integer_contracts=True, funding="tbill"),
    )
    assert not bt_fixed["gross_return"].equals(bt_tbill["gross_return"])


def test_early_close_exclusion_and_no_future_price_in_sizing(priced_snapshot: pd.DataFrame):
    full_df = priced_snapshot.copy()
    full_df["mispricing_zscore"] = 3.0
    bt_base = run_backtest(full_df)
    assert (
        bt_base.loc[full_df["early_close"], ["held_position", "executed_position_close"]]
        .eq(0)
        .all()
        .all()
    )

    shocked_df = full_df.copy()
    shocked_df.loc[shocked_df.index[5], "spot_close"] *= 1.2
    assert run_backtest(shocked_df)["shares"].iloc[5] == bt_base["shares"].iloc[5]


def test_drawdown_and_sortino_conventions(priced_snapshot: pd.DataFrame):
    sample_df = priced_snapshot.head(10).copy()
    sample_df["mispricing_zscore"] = 2.0
    bt_lag0 = run_backtest(sample_df, BacktestConfig(execution_lag_days=0))
    assert bt_lag0["drawdown"].iloc[0] == pytest.approx(-bt_lag0["cost_drag"].iloc[0])
    net_ret = bt_lag0["net_return"]
    expected_sortino = net_ret.mean() * np.sqrt(252.0 / (net_ret.clip(upper=0.0) ** 2).mean())
    assert compute_performance_summary(bt_lag0)["sortino_ratio"] == pytest.approx(expected_sortino)


def test_external_ois_curve_interpolation(priced_snapshot: pd.DataFrame):
    synthetic_curve = pd.DataFrame(
        {1: [0.01, 0.03], 101: [0.02, 0.04]},
        index=pd.to_datetime(["2021-12-31", "2022-01-03"]),
    )
    enriched = attach_ois(priced_snapshot.head(2), synthetic_curve)
    assert enriched["ois_cont"].iloc[0] == pytest.approx(0.0173)
    assert enriched["ois_cont"].iloc[1] > 0.03


def test_zero_trade_statistical_inference_is_finite(priced_snapshot: pd.DataFrame):
    flat_df = priced_snapshot.head(50).copy()
    flat_df["mispricing_zscore"] = 0.0
    bt_flat = run_backtest(flat_df)
    stats = compute_statistical_inference(bt_flat)
    assert all(np.isfinite(val) for val in stats.values())
    assert stats["sharpe_low"] == 0.0 and stats["sharpe_high"] == 0.0



@pytest.mark.parametrize("policy", ["fixed", "daily", "threshold"])
def test_sizing_and_exit(priced_snapshot, policy):
    """Use a 5% move followed by a 6% move, with one full session of latency."""
    sample = priced_snapshot.head(8).copy()
    sample["mispricing_zscore"] = [2, 2, 2, 2, 0, 2, 2, 2]
    sample["fair_futures"] = [5000, 5250, 5300, 5300, 5300, 5500, 5500, 5500]
    sample["spy_close"] = 500.0
    config = BacktestConfig(
        spot_leg="spy", integer_contracts=True, rebalance_mode=policy
    )
    result = run_backtest(sample, config)
    assert result.contracts.iloc[1] == -40
    assert result.contracts.iloc[2] == (-38 if policy == "daily" else -40)
    assert result.contracts.iloc[3] == (-40 if policy == "fixed" else -38)
    assert result.shares.iloc[3] == (20000 if policy == "fixed" else 20140)
    assert result.contracts.iloc[5] == 0
    assert result.contracts.iloc[6] == -36
    assert result.contracts.iloc[-1] == 0
    assert result.cost_drag.iloc[[1, 5, 6, 7]].gt(0).all()
    assert result.resized.sum() == {"fixed": 0, "threshold": 1, "daily": 2}[policy]
    if policy == "fixed":
        assert result.cost_drag.iloc[2:5].eq(0).all()


@pytest.mark.parametrize("strategy", ["no_arbitrage_band", "zscore_mean_reversion"])
def test_policy_invariance(priced_snapshot, strategy):
    assert BacktestConfig().rebalance_mode == "fixed"
    baseline = run_backtest(priced_snapshot, BacktestConfig(strategy_mode=strategy))
    for policy in ["daily", "threshold"]:
        result = run_backtest(
            priced_snapshot, BacktestConfig(strategy_mode=strategy, rebalance_mode=policy)
        )
        assert result.executed_position_close.equals(baseline.executed_position_close)
        assert result.contracts[result.trading_days_to_expiry <= 2].eq(0).all()


@pytest.mark.parametrize(
    "settings",
    [
        {"rebalance_mode": "typo"},
        {"rebalance_threshold": 0},
        {"rebalance_threshold": np.nan},
    ],
)
def test_policy_rejects_invalid_settings(priced_snapshot, settings):
    with pytest.raises(ValueError):
        run_backtest(priced_snapshot, BacktestConfig(**settings))
