"""Simulate a cash leg hedged with E-mini S&P 500 futures.

First set direction from eligible closes. Then apply latency and mandatory exits
before sizing orders. A fill at close t earns price changes from t to t+1.
Each leg pays half the configured pair cost on its own change in notional.
Lag zero deliberately reuses the signal close and is a diagnostic only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Literal, Tuple

import numpy as np
import pandas as pd

from src.pricing import PricingConfig, compute_pricing_metrics

REBALANCE_MODES = ("fixed", "daily", "threshold")
ES_MULTIPLIER = 50.0


@dataclass(frozen=True)
class BacktestConfig:
    """Parameters controlling signal generation, execution delay, financing, and trading costs."""

    spot_leg: Literal["index", "spy"] = "index"
    funding: Literal["sofr", "tbill", "pricing"] = "sofr"
    capital: float = 10_000_000
    integer_contracts: bool = False
    tailed: bool = True
    strategy_mode: Literal["zscore_mean_reversion", "no_arbitrage_band"] = (
        "zscore_mean_reversion"
    )
    z_entry: float = 1.5
    z_exit: float = 0.25
    one_way_cost_bps: float = (
        1.0  # One-way execution + half-spread cost per unit turn (bps)
    )
    borrow_spread_bps: float = (
        40.0  # Financing spread over SOFR on Cash-and-Carry (bps p.a.)
    )
    lend_spread_bps: float = (
        20.0  # Short-rebate haircut below SOFR on Reverse C&C (bps p.a.)
    )
    allow_reverse_cash_and_carry: bool = True
    execution_lag_days: int = (
        1  # 1 = next-day close execution; 0 = same-day MOC execution
    )
    rebalance_mode: Literal["fixed", "daily", "threshold"] = "fixed"
    rebalance_threshold: float = 0.05
    # Support callers using the previous main branch's keyword.
    rebalance_threshold_pct: float | None = None
    flatten_days_before_expiry: int = (
        2  # Force flat N trading days prior to SOQ settlement
    )


def _generate_target_positions(
    priced_df: pd.DataFrame, config: BacktestConfig
) -> pd.Series:
    """
    Stateful causal target position generator at each trading day's close:
      -1 = Short Basis (Short Futures, Long Spot — Cash-and-Carry)
      +1 = Long Basis  (Long Futures, Short Spot — Reverse Cash-and-Carry)
       0 = Flat
    """
    n = len(priced_df)
    targets = np.zeros(n, dtype=int)

    z_vals = priced_df["mispricing_zscore"].to_numpy()
    m_bps = priced_df["mispricing_bps"].to_numpy()
    breach = priced_df["arb_breach_signal"].to_numpy()
    soq = priced_df["is_soq_settlement"].to_numpy(dtype=bool)
    tdays_left = priced_df["trading_days_to_expiry"].to_numpy()

    min_tdays = max(1, config.flatten_days_before_expiry)
    pos = 0

    for i in range(n):
        # Mandatory risk flatten window ahead of quarterly SOQ settlement / contract switch
        if soq[i] or tdays_left[i] <= min_tdays + config.execution_lag_days:
            pos = 0
            targets[i] = 0
            continue

        if config.strategy_mode == "zscore_mean_reversion":
            z = z_vals[i]
            if np.isnan(z):
                targets[i] = pos
                continue

            if pos == 0:
                if z > config.z_entry:
                    pos = -1
                elif z < -config.z_entry and config.allow_reverse_cash_and_carry:
                    pos = 1
            elif pos == -1:
                if z <= config.z_exit:
                    pos = 0
            elif pos == 1:
                if z >= -config.z_exit:
                    pos = 0

        elif config.strategy_mode == "no_arbitrage_band":
            sig = breach[i]
            m = m_bps[i]
            if np.isnan(m):
                targets[i] = pos
                continue

            if pos == 0:
                if sig == -1:
                    pos = -1
                elif sig == 1 and config.allow_reverse_cash_and_carry:
                    pos = 1
            elif pos == -1:
                # Exit once futures mispricing converges back to/below equilibrium borrow spread
                if m <= 0.0:
                    pos = 0
            elif pos == 1:
                if m >= 0.0:
                    pos = 0
        else:
            raise ValueError(f"Unknown strategy_mode: {config.strategy_mode}")

        targets[i] = pos

    return pd.Series(targets, index=priced_df.index, name="target_position")


def _size_hedge(priced, position, spot, config):
    """Choose both legs at entry, then decide when to replace the pair.

    With signal-time fair value H, multiplier M and capital C, target contracts
    are N = position * C / (M * H). Offset them with -N*M*H / cash_price
    shares. Integer rounding is applied to contracts before computing shares.
    Drift compares the last executed quantity with C at the signal-time price.
    """
    if config.rebalance_mode not in REBALANCE_MODES:
        raise ValueError("Unknown rebalance mode")
    threshold = (config.rebalance_threshold if config.rebalance_threshold_pct is None
                 else config.rebalance_threshold_pct)
    if not 0 < threshold < 1:
        raise ValueError("Rebalance threshold must lie between zero and one")
    reference = priced.fair_futures if config.tailed else priced.spot_close
    unit_value = ES_MULTIPLIER * reference.shift(config.execution_lag_days)
    cash_price = spot.shift(config.execution_lag_days)
    active = position.ne(0)
    if (
        active
        & (
            ~np.isfinite(unit_value)
            | (unit_value <= 0)
            | ~np.isfinite(cash_price)
            | (cash_price <= 0)
        )
    ).any():
        raise ValueError("Missing or invalid signal price")
    target = position * config.capital / unit_value
    if config.integer_contracts:
        target = target.round()
    contracts = target.where(active, 0.0)
    shares = (-contracts * unit_value / cash_price).where(active, 0.0)
    if config.integer_contracts and config.spot_leg == "spy":
        shares = shares.round()

    if config.rebalance_mode != "daily":
        # Always honour exits and new entries. Carry quantities between updates.
        update = position.ne(position.shift(fill_value=0)).to_numpy(copy=True)
        update[0] = True
        if config.rebalance_mode == "threshold":
            previous = 0.0
            for row, (direction, value, desired) in enumerate(
                zip(position, unit_value, contracts)
            ):
                if direction and not update[row]:
                    drift = abs(abs(previous) * value - config.capital) / config.capital
                    update[row] = drift > threshold
                if update[row]:
                    previous = desired
        contracts = contracts.where(update).ffill()
        shares = shares.where(update).ffill()
    if contracts[active].eq(0).any():
        raise ValueError("Insufficient capital for ES")
    return contracts, shares


def run_backtest(
    priced_df: pd.DataFrame,
    config: BacktestConfig = BacktestConfig(),
) -> pd.DataFrame:
    """
    Execute the basis strategy backtest and return a daily DataFrame with positions,
    turnover, gross/net daily excess returns, and cumulative equity curves.
    """
    if (
        config.execution_lag_days < 0
        or config.flatten_days_before_expiry < 1
        or config.one_way_cost_bps < 0
        or config.capital <= 0
        or not 0 <= config.z_exit < config.z_entry
    ):
        raise ValueError("Invalid trading parameters")
    bt = priced_df.copy()
    if bt.empty or not bt.index.is_monotonic_increasing or bt.index.has_duplicates:
        raise ValueError("Invalid timeline")
    lag = config.execution_lag_days
    bt["target_position"] = _generate_target_positions(bt, config)
    delayed = bt.target_position.shift(lag, fill_value=0)
    early = bt.get("excluded_early", pd.Series(False, index=bt.index))
    blocked = (
        (bt.trading_days_to_expiry <= config.flatten_days_before_expiry)
        | bt.is_soq_settlement
        | early
        | early.shift(-1, fill_value=False)
    )
    # A signal from the expired contract cannot be filled on the next contract.
    blocked |= bt.contract_code.ne(bt.contract_code.shift(lag))
    pos = delayed.mask(blocked, 0)
    pos.iloc[-1] = 0
    held = pos.shift(fill_value=0)
    if (
        held.ne(0)
        & (
            bt.is_soq_settlement
            | bt.is_roll_date
            | bt.contract_code.ne(bt.contract_code.shift())
        )
    ).any():
        raise ValueError("Unsafe settlement or roll interval")
    bt["held_position"] = held
    bt["executed_position_close"] = pos
    if config.spot_leg == "spy":
        spot = bt.spy_close
        div = bt.spy_dividend
    elif config.spot_leg == "index":
        spot = bt.spot_close
        div = None
    else:
        raise ValueError("Unknown spot leg")
    rate = bt[
        {
            "sofr": "r_sofr_cont",
            "tbill": "r_tbill_cont",
            "pricing": "benchmark_rate_cont",
        }[config.funding]
    ]
    fut = bt.futures_close
    cap = config.capital
    contracts, shares = _size_hedge(bt, pos, spot, config)
    continuing = pos.ne(0) & pos.eq(held)
    bt["resized"] = continuing & (
        contracts.ne(contracts.shift()) | shares.ne(shares.shift())
    )
    bt["contracts"] = contracts
    bt["shares"] = shares
    dt = bt.index.to_series().diff().dt.days.fillna(0) / 365
    if div is None:
        div = spot.shift() * bt.div_yield_cont.shift() * dt
    spread = (
        np.where(held < 0, config.borrow_spread_bps, -config.lend_spread_bps) * 1e-4
    )
    carry = spot.shift() * np.expm1((rate.shift() + spread) * dt)
    gross = (
        shares.shift() * (spot.diff() + div - carry)
        + contracts.shift() * ES_MULTIPLIER * fut.diff()
    ) / cap
    bt["gross_return"] = gross.where(held != 0, 0.0)
    bt["spot_turnover"] = (shares - shares.shift(fill_value=0)).abs() * spot / cap
    bt["es_turnover"] = (
        (contracts - contracts.shift(fill_value=0)).abs() * ES_MULTIPLIER * fut / cap
    )
    bt["turnover_units"] = (bt.spot_turnover + bt.es_turnover) / 2
    bt["cost_drag"] = bt.turnover_units * config.one_way_cost_bps * 1e-4
    bt["net_return"] = bt.gross_return - bt.cost_drag
    if not np.isfinite(bt.net_return).all():
        raise ValueError("Missing P&L inputs")
    return equity(bt)


def equity(bt):
    for leg in ("gross", "net"):
        bt[leg + "_equity"] = (1 + bt[leg + "_return"]).cumprod()
    bt["running_peak"] = bt.net_equity.cummax().clip(lower=1.0)
    bt["drawdown"] = bt.net_equity / bt.running_peak - 1
    return bt


def compute_performance_summary(bt_df: pd.DataFrame) -> Dict[str, float]:
    """Compute institutional tear-sheet metrics for a completed backtest DataFrame."""
    gross_r = bt_df["gross_return"]
    net_r = bt_df["net_return"]
    n_days = len(bt_df)
    ann_factor = 252.0

    gross_total = float(bt_df["gross_equity"].iloc[-1] - 1.0)
    net_total = float(bt_df["net_equity"].iloc[-1] - 1.0)

    gross_ann_ret = float((1.0 + gross_total) ** (ann_factor / max(n_days, 1)) - 1.0)
    net_ann_ret = float((1.0 + net_total) ** (ann_factor / max(n_days, 1)) - 1.0)

    net_vol = float(net_r.std() * np.sqrt(ann_factor))
    gross_vol = float(gross_r.std() * np.sqrt(ann_factor))

    gross_sharpe = (
        float((gross_r.mean() * ann_factor) / gross_vol) if gross_vol > 1e-12 else 0.0
    )
    net_sharpe = (
        float((net_r.mean() * ann_factor) / net_vol) if net_vol > 1e-12 else 0.0
    )

    downside = net_r.clip(upper=0)
    downside_vol = (
        float(np.sqrt((downside**2).mean() * ann_factor)) if len(downside) > 0 else 0.0
    )
    sortino = (
        float((net_r.mean() * ann_factor) / downside_vol)
        if downside_vol > 1e-12
        else 0.0
    )

    max_dd = float(bt_df["drawdown"].min())
    calmar = float(net_ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    active_mask = bt_df["held_position"] != 0
    time_in_market_pct = float(active_mask.mean() * 100.0)

    # Identify discrete trade episodes (contiguous non-zero held_position blocks)
    pos = bt_df["held_position"]
    active = pos.ne(0)
    starts = active & ~active.shift(fill_value=False)
    ids = starts.cumsum()
    per_day = (
        bt_df.gross_return
        - bt_df.cost_drag
        - bt_df.cost_drag.shift(fill_value=0).where(starts, 0)
    )
    net_trade_pnls = per_day[active].groupby(ids[active]).sum().tolist()
    holding_lengths = ids[active].value_counts().tolist()
    n_trades = len(net_trade_pnls)
    total_cost_bps = float(bt_df.cost_drag.sum() * 1e4)
    win_rate_pct = (
        float(sum(1 for p in net_trade_pnls if p > 0.0) / n_trades * 100.0)
        if n_trades > 0
        else 0.0
    )
    avg_hold_days = float(np.mean(holding_lengths)) if n_trades > 0 else 0.0

    return {
        "trading_days": float(n_days),
        "num_trades": float(n_trades),
        "resize_days": int(bt_df.resized.sum()),
        "resize_cost_bps": float(bt_df.loc[bt_df.resized, "cost_drag"].sum() * 1e4),
        "time_in_market_pct": time_in_market_pct,
        "avg_holding_days": avg_hold_days,
        "win_rate_pct": win_rate_pct,
        "gross_total_return_pct": gross_total * 100.0,
        "net_total_return_pct": net_total * 100.0,
        "gross_ann_return_pct": gross_ann_ret * 100.0,
        "net_ann_return_pct": net_ann_ret * 100.0,
        "ann_volatility_pct": net_vol * 100.0,
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": max_dd * 100.0,
        "calmar_ratio": calmar,
        "total_cost_drag_bps": total_cost_bps,
    }


def run_cost_and_lag_sensitivity(
    priced_df: pd.DataFrame,
    base_config: BacktestConfig = BacktestConfig(),
    cost_bps_grid: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0),
    lags: Tuple[int, ...] = (0, 1),
) -> pd.DataFrame:
    """
    Evaluate strategy robustness across transaction cost assumptions and execution lags
    (0 = look-ahead diagnostic, 1 = next session close).
    """
    rows = []
    for lag in lags:
        for c_bps in cost_bps_grid:
            cfg = replace(base_config, one_way_cost_bps=c_bps, execution_lag_days=lag)
            bt = run_backtest(priced_df, cfg)
            stats = compute_performance_summary(bt)
            rows.append(
                {
                    "execution_lag_days": lag,
                    "one_way_cost_bps": c_bps,
                    "num_trades": int(stats["num_trades"]),
                    "net_ann_return_pct": stats["net_ann_return_pct"],
                    "ann_volatility_pct": stats["ann_volatility_pct"],
                    "net_sharpe": stats["net_sharpe"],
                    "max_drawdown_pct": stats["max_drawdown_pct"],
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.data_loader import load_processed_dataset
    from src.pricing import summarize_pricing_by_year

    raw_df = load_processed_dataset(auto_build=True)
    priced = compute_pricing_metrics(raw_df, PricingConfig())

    print("=== ANNUAL PRICING & IMPLIED REPO SUMMARY (2022-2026) ===")
    print(summarize_pricing_by_year(priced).round(2).to_string())

    for mode in ("zscore_mean_reversion", "no_arbitrage_band"):
        cfg = BacktestConfig(
            strategy_mode=mode, one_way_cost_bps=1.0, execution_lag_days=1
        )
        bt_res = run_backtest(priced, cfg)
        summary = compute_performance_summary(bt_res)
        print(f"\n=== BACKTEST SUMMARY ({mode}, lag=1d, one_way_cost=1.0 bps) ===")
        for k, v in summary.items():
            print(f"  {k:26s}: {v:8.2f}")

    print("\n=== COST & EXECUTION LAG SENSITIVITY (Z-Score Strategy) ===")
    sens = run_cost_and_lag_sensitivity(priced)
    print(sens.round(2).to_string(index=False))
