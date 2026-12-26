"""
Transaction-Cost-Aware Spot-Futures Basis Backtesting Engine.

Simulates dollar-neutral basis strategies pairing CME E-mini S&P 500 futures (`ES=F`,
$50 multiplier) against either the theoretical S&P 500 cash index (`spot_leg="index"`)
or tradable SPDR S&P 500 ETF shares (`spot_leg="spy"` with actual ex-date distributions
and optional whole-contract / whole-share rounding on $10M reference capital).

Execution, sizing, and risk controls:
1. Delayed execution (`execution_lag_days=1` default): Signals computed after day t's close
   are filled at day t+1's close and earn holding returns from t+1 -> t+2. Setting
   `execution_lag_days=0` assumes synchronized same-close fills and serves strictly as a
   look-ahead diagnostic upper bound.
2. Position sizing & rebalancing modes (`rebalance_mode`):
   - `"fixed"` (default): Locks contract and share counts at trade entry using signal-time
     prices (`shift(lag)`) until exit or directional flip, avoiding daily resizing churn.
   - `"threshold"`: Re-sizes an open position only when relative drift from current ideal
     signal-time sizing reaches `rebalance_threshold_pct` (default 2.0%).
   - `"daily"`: Re-computes contract and share counts every session to maintain constant
     $10M reference notional and continuous tailed hedge weights.
3. Expiry, roll, and early-close safeguards: Flattens at least `flatten_days_before_expiry`
   sessions ahead of quarterly SOQ settlement, blocks fills on and ahead of excluded early
   closes, prevents stale signals from an expiring contract filling on a new contract, and
   liquidates at sample end.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Literal, Tuple

import numpy as np
import pandas as pd

from src.pricing import PricingConfig, compute_pricing_metrics


@dataclass(frozen=True)
class BacktestConfig:
    """Parameters controlling cash leg, sizing, rebalancing, latency, financing, and trading costs."""

    spot_leg: Literal["index", "spy"] = "index"
    funding: Literal["sofr", "tbill", "pricing"] = "sofr"
    capital: float = 10_000_000.0
    integer_contracts: bool = False
    tailed: bool = True
    rebalance_mode: Literal["fixed", "daily", "threshold"] = "fixed"
    rebalance_threshold_pct: float = 0.02
    strategy_mode: Literal["zscore_mean_reversion", "no_arbitrage_band"] = (
        "zscore_mean_reversion"
    )
    z_entry: float = 1.5
    z_exit: float = 0.25
    one_way_cost_bps: float = 1.0        # One-way pair cost (bps of notional, split across legs)
    borrow_spread_bps: float = 40.0      # Cash borrowing spread over funding benchmark (bps p.a.)
    lend_spread_bps: float = 20.0        # Short-proceeds haircut below funding benchmark (bps p.a.)
    allow_reverse_cash_and_carry: bool = True
    execution_lag_days: int = 1          # 1 = next-session close; 0 = look-ahead diagnostic only
    flatten_days_before_expiry: int = 2  # Force flat at least N sessions prior to SOQ settlement


def _generate_target_positions(
    priced_df: pd.DataFrame, config: BacktestConfig
) -> pd.Series:
    """
    Stateful causal target position generator evaluated at each session close:
      -1 = Short Basis (Short ES Futures, Long Cash Leg — Cash-and-Carry)
      +1 = Long Basis  (Long ES Futures, Short Cash Leg — Reverse Cash-and-Carry)
       0 = Flat
    """
    n_obs = len(priced_df)
    targets = np.zeros(n_obs, dtype=int)

    z_vals = priced_df["mispricing_zscore"].to_numpy()
    mispricing_bps = priced_df["mispricing_bps"].to_numpy()
    breach_sig = priced_df["arb_breach_signal"].to_numpy()
    is_soq = priced_df["is_soq_settlement"].to_numpy(dtype=bool)
    tdays_left = priced_df["trading_days_to_expiry"].to_numpy()

    min_tdays = max(1, config.flatten_days_before_expiry)
    current_pos = 0

    for idx in range(n_obs):
        # Account for execution lag so scheduled flatten orders arrive in time before SOQ
        if is_soq[idx] or tdays_left[idx] <= min_tdays + config.execution_lag_days:
            current_pos = 0
            targets[idx] = 0
            continue

        if config.strategy_mode == "zscore_mean_reversion":
            z_val = z_vals[idx]
            if np.isnan(z_val):
                targets[idx] = current_pos
                continue

            if current_pos == 0:
                if z_val > config.z_entry:
                    current_pos = -1
                elif z_val < -config.z_entry and config.allow_reverse_cash_and_carry:
                    current_pos = 1
            elif current_pos == -1:
                if z_val <= config.z_exit:
                    current_pos = 0
            elif current_pos == 1:
                if z_val >= -config.z_exit:
                    current_pos = 0

        elif config.strategy_mode == "no_arbitrage_band":
            sig = breach_sig[idx]
            m_val = mispricing_bps[idx]
            if np.isnan(m_val):
                targets[idx] = current_pos
                continue

            if current_pos == 0:
                if sig == -1:
                    current_pos = -1
                elif sig == 1 and config.allow_reverse_cash_and_carry:
                    current_pos = 1
            elif current_pos == -1:
                if m_val <= 0.0:
                    current_pos = 0
            elif current_pos == 1:
                if m_val >= 0.0:
                    current_pos = 0
        else:
            raise ValueError(f"Unknown strategy_mode: {config.strategy_mode}")

        targets[idx] = current_pos

    return pd.Series(targets, index=priced_df.index, name="target_position")


def _apply_rebalance_schedule(
    exec_pos: pd.Series,
    ideal_contracts: pd.Series,
    ideal_shares: pd.Series,
    rebalance_mode: str,
    threshold_pct: float,
) -> Tuple[pd.Series, pd.Series]:
    """
    Compute executed ES contract and cash-leg share counts under the chosen rebalancing policy:
    - `daily`: update to `ideal_contracts` and `ideal_shares` every active session.
    - `fixed`: lock entry contract and share counts until flat or directional sign flip.
    - `threshold`: keep locked counts unless relative drift in contracts or shares >= `threshold_pct`.
    """
    if rebalance_mode == "daily":
        return ideal_contracts, ideal_shares

    pos_arr = exec_pos.to_numpy(dtype=int)
    ic_arr = ideal_contracts.to_numpy(dtype=float)
    is_arr = ideal_shares.to_numpy(dtype=float)

    n_obs = len(pos_arr)
    out_contracts = np.zeros(n_obs, dtype=float)
    out_shares = np.zeros(n_obs, dtype=float)

    prev_dir = 0
    locked_c = 0.0
    locked_s = 0.0

    for idx in range(n_obs):
        cur_dir = pos_arr[idx]
        if cur_dir == 0:
            locked_c = 0.0
            locked_s = 0.0
        elif cur_dir != prev_dir:
            # Fresh entry or direct sign flip: lock current signal-time sizing
            locked_c = ic_arr[idx]
            locked_s = is_arr[idx]
        elif rebalance_mode == "threshold":
            c_denom = max(abs(ic_arr[idx]), 1e-12)
            s_denom = max(abs(is_arr[idx]), 1e-12)
            rel_drift = max(
                abs(locked_c - ic_arr[idx]) / c_denom,
                abs(locked_s - is_arr[idx]) / s_denom,
            )
            if rel_drift >= threshold_pct:
                locked_c = ic_arr[idx]
                locked_s = is_arr[idx]
        elif rebalance_mode != "fixed":
            raise ValueError(f"Unsupported rebalance_mode: {rebalance_mode}")

        out_contracts[idx] = locked_c
        out_shares[idx] = locked_s
        prev_dir = cur_dir

    return (
        pd.Series(out_contracts, index=exec_pos.index, name="contracts"),
        pd.Series(out_shares, index=exec_pos.index, name="shares"),
    )


def equity(bt_df: pd.DataFrame) -> pd.DataFrame:
    """Recompute cumulative gross/net equity indices and underwater drawdown starting from 1.0."""
    for leg_prefix in ("gross", "net"):
        bt_df[f"{leg_prefix}_equity"] = (1.0 + bt_df[f"{leg_prefix}_return"]).cumprod()
    bt_df["running_peak"] = bt_df["net_equity"].cummax().clip(lower=1.0)
    bt_df["drawdown"] = (bt_df["net_equity"] / bt_df["running_peak"]) - 1.0
    return bt_df


def run_backtest(
    priced_df: pd.DataFrame,
    config: BacktestConfig = BacktestConfig(),
) -> pd.DataFrame:
    """
    Execute the basis strategy simulation and return a daily ledger DataFrame containing
    positions, contract/share counts, turnover, gross/net returns, and cumulative equity.
    """
    if (
        config.execution_lag_days < 0
        or config.flatten_days_before_expiry < 1
        or config.one_way_cost_bps < 0
        or config.capital <= 0
        or config.rebalance_threshold_pct < 0
        or config.rebalance_mode not in ("fixed", "daily", "threshold")
        or not (0 <= config.z_exit < config.z_entry)
    ):
        raise ValueError("Invalid trading or rebalancing parameters in BacktestConfig")

    bt = priced_df.copy()
    if bt.empty or not bt.index.is_monotonic_increasing or bt.index.has_duplicates:
        raise ValueError("Invalid or non-monotonic timeline in priced_df")

    lag = config.execution_lag_days
    bt["target_position"] = _generate_target_positions(bt, config)
    delayed_pos = bt["target_position"].shift(lag, fill_value=0)

    early_excluded = bt.get("excluded_early", pd.Series(False, index=bt.index)).astype(bool)
    blocked_close = (
        (bt["trading_days_to_expiry"] <= config.flatten_days_before_expiry)
        | bt["is_soq_settlement"].astype(bool)
        | early_excluded
        | early_excluded.shift(-1, fill_value=False)
    )
    # Never fill a lagged signal generated under an expired contract onto the new front contract
    blocked_close |= bt["contract_code"].ne(bt["contract_code"].shift(lag))

    exec_pos = delayed_pos.mask(blocked_close, 0).astype(int)
    exec_pos.iloc[-1] = 0  # Liquidate open exposure at end of sample
    held_pos = exec_pos.shift(1, fill_value=0)

    unsafe_holding_interval = held_pos.ne(0) & (
        bt["is_soq_settlement"].astype(bool)
        | bt["is_roll_date"].astype(bool)
        | bt["contract_code"].ne(bt["contract_code"].shift(1))
    )
    if unsafe_holding_interval.any():
        raise ValueError("Unsafe holding interval across SOQ settlement or contract roll")

    bt["held_position"] = held_pos
    bt["executed_position_close"] = exec_pos

    if config.spot_leg == "spy":
        spot_series = bt["spy_close"]
        cash_div_per_share = bt["spy_dividend"]
    elif config.spot_leg == "index":
        spot_series = bt["spot_close"]
        cash_div_per_share = None
    else:
        raise ValueError(f"Unknown spot_leg: {config.spot_leg}")

    funding_col_map = {
        "sofr": "r_sofr_cont",
        "tbill": "r_tbill_cont",
        "pricing": "benchmark_rate_cont",
    }
    if config.funding not in funding_col_map:
        raise ValueError(f"Unknown funding option: {config.funding}")
    funding_rate = bt[funding_col_map[config.funding]]

    fut_series = bt["futures_close"]
    ref_capital = config.capital

    # Size orders strictly using signal-time prices (`shift(lag)`) so future execution prices cannot leak
    hedge_ref_price = (bt["fair_futures"] if config.tailed else bt["spot_close"]).shift(lag)
    raw_units = ref_capital / (50.0 * hedge_ref_price)
    if config.integer_contracts:
        sized_units = raw_units.round()
        if (sized_units[exec_pos != 0] < 1).any():
            raise ValueError("Insufficient reference capital for 1 whole ES contract")
    else:
        sized_units = raw_units

    ideal_contracts = (exec_pos * sized_units).where(exec_pos != 0, 0.0)
    ideal_shares = (
        -ideal_contracts * 50.0 * hedge_ref_price / spot_series.shift(lag)
    ).where(exec_pos != 0, 0.0)
    if config.integer_contracts and config.spot_leg == "spy":
        ideal_shares = ideal_shares.round()

    contracts, shares = _apply_rebalance_schedule(
        exec_pos=exec_pos,
        ideal_contracts=ideal_contracts,
        ideal_shares=ideal_shares,
        rebalance_mode=config.rebalance_mode,
        threshold_pct=config.rebalance_threshold_pct,
    )
    bt["contracts"] = contracts
    bt["shares"] = shares

    # Daily P&L attribution: cash-leg price change + dividend - calendar-day financing + ES variation
    cal_dt = bt.index.to_series().diff().dt.days.fillna(0.0) / 365.0
    if cash_div_per_share is None:
        cash_div_per_share = spot_series.shift(1) * bt["div_yield_cont"].shift(1) * cal_dt

    funding_spread_dec = (
        np.where(held_pos < 0, config.borrow_spread_bps, -config.lend_spread_bps) * 1e-4
    )
    financing_cost_per_share = spot_series.shift(1) * np.expm1(
        (funding_rate.shift(1) + funding_spread_dec) * cal_dt
    )

    gross_pnl_ret = (
        shares.shift(1) * (spot_series.diff() + cash_div_per_share - financing_cost_per_share)
        + contracts.shift(1) * 50.0 * fut_series.diff()
    ) / ref_capital
    bt["gross_return"] = gross_pnl_ret.where(held_pos != 0, 0.0)

    # Transaction cost applied to absolute share and contract changes at execution closes
    bt["spot_turnover"] = (shares - shares.shift(1, fill_value=0.0)).abs() * spot_series / ref_capital
    bt["es_turnover"] = (
        (contracts - contracts.shift(1, fill_value=0.0)).abs() * 50.0 * fut_series / ref_capital
    )
    bt["turnover_units"] = 0.5 * (bt["spot_turnover"] + bt["es_turnover"])
    bt["cost_drag"] = bt["turnover_units"] * (config.one_way_cost_bps * 1e-4)
    bt["net_return"] = bt["gross_return"] - bt["cost_drag"]

    if not np.isfinite(bt["net_return"]).all():
        raise ValueError("Non-finite daily P&L or cost drag encountered in backtest")

    return equity(bt)


def compute_performance_summary(bt_df: pd.DataFrame) -> Dict[str, float]:
    """Compute annualized return, volatility, Sharpe, Sortino, drawdown, and trade statistics."""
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

    downside_r = net_r.clip(upper=0.0)
    downside_vol = (
        float(np.sqrt((downside_r**2).mean() * ann_factor)) if len(downside_r) > 0 else 0.0
    )
    sortino = (
        float((net_r.mean() * ann_factor) / downside_vol) if downside_vol > 1e-12 else 0.0
    )

    max_dd = float(bt_df["drawdown"].min())
    calmar = float(net_ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    held_pos = bt_df["held_position"]
    is_active = held_pos.ne(0)
    time_in_market_pct = float(is_active.mean() * 100.0)

    # Attribute entry cost (charged at t-1 close before first active holding day) + holding/exit costs
    trade_starts = is_active & ~is_active.shift(1, fill_value=False)
    trade_ids = trade_starts.cumsum()
    attributed_daily_net = (
        bt_df["gross_return"]
        - bt_df["cost_drag"]
        - bt_df["cost_drag"].shift(1, fill_value=0.0).where(trade_starts, 0.0)
    )
    net_trade_pnls = attributed_daily_net[is_active].groupby(trade_ids[is_active]).sum().tolist()
    holding_lengths = trade_ids[is_active].value_counts().tolist()

    n_trades = len(net_trade_pnls)
    total_cost_bps = float(bt_df["cost_drag"].sum() * 1e4)
    win_rate_pct = (
        float(sum(1 for pnl in net_trade_pnls if pnl > 0.0) / n_trades * 100.0)
        if n_trades > 0
        else 0.0
    )
    avg_hold_days = float(np.mean(holding_lengths)) if n_trades > 0 else 0.0

    return {
        "trading_days": float(n_days),
        "num_trades": float(n_trades),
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
    Evaluate strategy sensitivity across transaction cost assumptions and execution lags
    (0 = look-ahead diagnostic upper bound; 1 = next-session close fill).
    """
    rows = []
    for lag in lags:
        for cost_bps in cost_bps_grid:
            cfg = replace(base_config, one_way_cost_bps=cost_bps, execution_lag_days=lag)
            bt_res = run_backtest(priced_df, cfg)
            stats = compute_performance_summary(bt_res)
            rows.append(
                {
                    "execution_lag_days": lag,
                    "one_way_cost_bps": cost_bps,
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

    for strat_mode in ("zscore_mean_reversion", "no_arbitrage_band"):
        cfg = BacktestConfig(
            strategy_mode=strat_mode, one_way_cost_bps=1.0, execution_lag_days=1
        )
        bt_res = run_backtest(priced, cfg)
        summary = compute_performance_summary(bt_res)
        print(f"\n=== BACKTEST SUMMARY ({strat_mode}, lag=1d, fixed sizing, cost=1.0 bps) ===")
        for metric_name, metric_val in summary.items():
            print(f"  {metric_name:26s}: {metric_val:8.2f}")

    print("\n=== COST & EXECUTION LAG SENSITIVITY (Z-Score Strategy) ===")
    sens_table = run_cost_and_lag_sensitivity(priced)
    print(sens_table.round(2).to_string(index=False))
