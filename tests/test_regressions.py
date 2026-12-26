"""Regression checks for signal availability, execution, and cash accounting."""

import numpy as np
import pandas as pd
import pytest
from src.data_loader import (
    load_processed_dataset,
    assign_cme_contract_schedule,
    add_rates,
    validate,
)
from src.pricing import compute_pricing_metrics, attach_ois
from src.backtest import BacktestConfig, run_backtest, compute_performance_summary


@pytest.fixture
def priced():
    return compute_pricing_metrics(load_processed_dataset(False))


def test_truncated_calendar(priced):
    truncated = assign_cme_contract_schedule(priced.loc[:"2024-11-11"])
    assert truncated.trading_days_to_expiry.equals(
        priced.loc[truncated.index, "trading_days_to_expiry"]
    )
    assert priced.loc["2026-12-24", "trading_days_to_expiry"] == 57


def test_missing_quote_not_holiday(priced):
    missing = priced.drop("2024-12-20")
    assert not assign_cme_contract_schedule(missing).loc[
        "2024-12-19", "is_soq_settlement"
    ]
    with pytest.raises(ValueError):
        validate(missing, priced.index.min(), priced.index.max())


def test_bond_holiday():
    observations = pd.Series(
        [0.03, 0.04, 0.05],
        index=pd.to_datetime(["2024-10-10", "2024-10-11", "2024-10-15"]),
    )
    sample = pd.DataFrame(index=pd.to_datetime(["2024-10-14", "2024-10-15"]))
    add_rates(sample, observations, "sofr")
    assert list(sample.r_sofr_raw) == [0.03, 0.04]
    with pytest.raises(ValueError):
        add_rates(sample, observations.iloc[-1:], "sofr")


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_live_position_before_expiry(priced, lag):
    sample = priced.loc["2024-12-02":"2024-12-24"].copy()
    sample["mispricing_zscore"] = 3.0
    backtest = run_backtest(sample, BacktestConfig(execution_lag_days=lag))
    assert backtest.loc["2024-12-17", "executed_position_close"] == -1
    assert (
        backtest.loc["2024-12-18":"2024-12-20", "executed_position_close"].eq(0).all()
    )
    assert (
        backtest.loc[
            backtest.is_soq_settlement | backtest.is_roll_date, "held_position"
        ]
        .eq(0)
        .all()
    )


def test_signal_crosses_exit(priced):
    sample = priced.head(6).copy()
    sample["mispricing_zscore"] = [2.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    backtest = run_backtest(sample)
    assert backtest.executed_position_close.tolist() == [0, -1, 0, 0, 0, 0]


def test_spy_dividends_costs_and_funding(priced):
    sample = priced.head(10).copy()
    sample["mispricing_zscore"] = 2.0
    config = BacktestConfig(
        rebalance_mode="daily", spot_leg="spy", integer_contracts=True
    )
    backtest = run_backtest(sample, config)
    sample.loc[sample.index[4], "spy_dividend"] += 1
    after = run_backtest(sample, config)
    assert after.net_return.iloc[4] - backtest.net_return.iloc[4] == pytest.approx(
        backtest.shares.iloc[3] / config.capital
    )
    assert backtest.contracts.mod(1).eq(0).all()
    assert backtest.cost_drag.iloc[2:-1].sum() > 0
    assert not backtest.gross_return.equals(
        run_backtest(
            sample,
            BacktestConfig(
                rebalance_mode="daily",
                spot_leg="spy",
                integer_contracts=True,
                funding="tbill",
            ),
        ).gross_return
    )


def test_early_close_and_no_future_price(priced):
    sample = priced.copy()
    sample["mispricing_zscore"] = 3.0
    backtest = run_backtest(sample)
    assert (
        backtest.loc[sample.early_close, ["held_position", "executed_position_close"]]
        .eq(0)
        .all()
        .all()
    )
    sample.loc[sample.index[5], "spot_close"] *= 1.2
    assert run_backtest(sample).shares.iloc[5] == backtest.shares.iloc[5]


def test_performance(priced):
    sample = priced.head(10).copy()
    sample["mispricing_zscore"] = 2.0
    backtest = run_backtest(sample, BacktestConfig(execution_lag_days=0))
    assert backtest.drawdown.iloc[0] == pytest.approx(-backtest.cost_drag.iloc[0])
    returns = backtest.net_return
    assert compute_performance_summary(backtest)["sortino_ratio"] == pytest.approx(
        returns.mean() * np.sqrt(252 / (returns.clip(upper=0) ** 2).mean())
    )


def test_curve(priced):
    curve = pd.DataFrame(
        {1: [0.01, 0.03], 101: [0.02, 0.04]},
        index=pd.to_datetime(["2021-12-31", "2022-01-03"]),
    )
    sample = attach_ois(priced.head(2), curve)
    assert sample.ois_cont.iloc[0] == pytest.approx(0.0173)
    assert sample.ois_cont.iloc[1] > 0.03


@pytest.mark.parametrize("policy", ["fixed", "daily", "threshold"])
def test_sizing_and_exit(priced, policy):
    """Use a 5% move followed by a 6% move, with one full session of latency."""
    sample = priced.head(8).copy()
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
def test_policy_invariance(priced, strategy):
    assert BacktestConfig().rebalance_mode == "fixed"
    baseline = run_backtest(priced, BacktestConfig(strategy_mode=strategy))
    for policy in ["daily", "threshold"]:
        result = run_backtest(
            priced, BacktestConfig(strategy_mode=strategy, rebalance_mode=policy)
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
def test_policy_rejects_invalid_settings(priced, settings):
    with pytest.raises(ValueError):
        run_backtest(priced, BacktestConfig(**settings))
