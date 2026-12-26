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
def p():
    return compute_pricing_metrics(load_processed_dataset(False))


def test_truncated_calendar(p):
    t = assign_cme_contract_schedule(p.loc[:"2024-11-11"])
    assert t.trading_days_to_expiry.equals(p.loc[t.index, "trading_days_to_expiry"])
    assert p.loc["2026-12-24", "trading_days_to_expiry"] == 57


def test_missing_quote_not_holiday(p):
    missing = p.drop("2024-12-20")
    assert not assign_cme_contract_schedule(missing).loc[
        "2024-12-19", "is_soq_settlement"
    ]
    with pytest.raises(ValueError):
        validate(missing, p.index.min(), p.index.max())


def test_bond_holiday():
    obs = pd.Series(
        [0.03, 0.04, 0.05],
        index=pd.to_datetime(["2024-10-10", "2024-10-11", "2024-10-15"]),
    )
    d = pd.DataFrame(index=pd.to_datetime(["2024-10-14", "2024-10-15"]))
    add_rates(d, obs, "sofr")
    assert list(d.r_sofr_raw) == [0.03, 0.04]
    with pytest.raises(ValueError):
        add_rates(d, obs.iloc[-1:], "sofr")


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_live_position_before_expiry(p, lag):
    d = p.loc["2024-12-02":"2024-12-24"].copy()
    d["mispricing_zscore"] = 3.0
    b = run_backtest(d, BacktestConfig(execution_lag_days=lag))
    assert b.loc["2024-12-17", "executed_position_close"] == -1
    assert b.loc["2024-12-18":"2024-12-20", "executed_position_close"].eq(0).all()
    assert b.loc[b.is_soq_settlement | b.is_roll_date, "held_position"].eq(0).all()


def test_signal_crosses_exit(p):
    d = p.head(6).copy()
    d["mispricing_zscore"] = [2.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    b = run_backtest(d)
    assert b.executed_position_close.tolist() == [0, -1, 0, 0, 0, 0]


def test_spy_dividends_costs_and_funding(p):
    d = p.head(10).copy()
    d["mispricing_zscore"] = 2.0
    cfg = BacktestConfig(spot_leg="spy", integer_contracts=True)
    b = run_backtest(d, cfg)
    d.loc[d.index[4], "spy_dividend"] += 1
    after = run_backtest(d, cfg)
    assert after.net_return.iloc[4] - b.net_return.iloc[4] == pytest.approx(
        b.shares.iloc[3] / cfg.capital
    )
    assert b.contracts.mod(1).eq(0).all()
    assert b.cost_drag.iloc[2:-1].sum() > 0
    assert not b.gross_return.equals(
        run_backtest(
            d, BacktestConfig(spot_leg="spy", integer_contracts=True, funding="tbill")
        ).gross_return
    )


def test_early_close_and_no_future_price(p):
    d = p.copy()
    d["mispricing_zscore"] = 3.0
    b = run_backtest(d)
    assert (
        b.loc[d.early_close, ["held_position", "executed_position_close"]]
        .eq(0)
        .all()
        .all()
    )
    d.loc[d.index[5], "spot_close"] *= 1.2
    assert run_backtest(d).shares.iloc[5] == b.shares.iloc[5]


def test_performance(p):
    d = p.head(10).copy()
    d["mispricing_zscore"] = 2.0
    b = run_backtest(d, BacktestConfig(execution_lag_days=0))
    assert b.drawdown.iloc[0] == pytest.approx(-b.cost_drag.iloc[0])
    r = b.net_return
    assert compute_performance_summary(b)["sortino_ratio"] == pytest.approx(
        r.mean() * np.sqrt(252 / (r.clip(upper=0) ** 2).mean())
    )


def test_curve(p):
    c = pd.DataFrame(
        {1: [0.01, 0.03], 101: [0.02, 0.04]},
        index=pd.to_datetime(["2021-12-31", "2022-01-03"]),
    )
    d = attach_ois(p.head(2), c)
    assert d.ois_cont.iloc[0] == pytest.approx(0.0173)
    assert d.ois_cont.iloc[1] > 0.03
