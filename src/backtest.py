"""
Realistic Transaction-Cost-Aware Spot-Futures Basis Backtesting Engine.

Supports two institutional strategy modes on the dollar-neutral ES Futures vs. S&P 500 Spot pair:
1. `zscore_mean_reversion`: Dynamic regime-adjusted statistical basis arbitrage.
   Enters Short Basis (Cash-and-Carry: short ES, long spot) when causal rolling Z-score
   exceeds `+z_entry`; enters Long Basis (Reverse Cash-and-Carry: long ES, short spot)
   when Z-score falls below `-z_entry`; exits when `|Z| <= z_exit`.
2. `no_arbitrage_band`: Structural threshold arbitrage.
   Enters Short Basis when `F_t > F^+_t`, Long Basis when `F_t < F^-_t`, and exits once
   mispricing mean-reverts back across fair value (or within exit buffer).

Real-world safeguards enforced:
- Configurable execution delay (`execution_lag_days=1` default: signal observed at day t close
  is executed at day t+1 close, earning returns from t+1 -> t+2; `0` = same-day MOC execution).
- Automatic pre-expiration flattening (`flatten_days_before_expiry >= 1`): all positions are
  closed prior to quarterly 9:30 a.m. SOQ settlement days, guaranteeing that no held position
  ever crosses an asynchronous SOQ timestamp or a continuous-contract roll jump.
- Exact daily self-financing excess return accounting including calendar-day overnight/weekend
  financing accrual (`SOFR + borrow_spread` for long spot; `SOFR - lend_spread` for short spot),
  dividend accrual, and proportional one-way transaction & slippage costs on every position turn.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Literal

import numpy as np
import pandas as pd

from src.pricing import PricingConfig, compute_pricing_metrics


@dataclass(frozen=True)
class BacktestConfig:
    """Parameters controlling signal generation, execution delay, financing, and trading costs."""

    strategy_mode: Literal["zscore_mean_reversion", "no_arbitrage_band"] = "zscore_mean_reversion"
    z_entry: float = 1.5
    z_exit: float = 0.25
    one_way_cost_bps: float = 1.0           # One-way execution + half-spread cost per unit turn (bps)
    borrow_spread_bps: float = 40.0         # Financing spread over SOFR on Cash-and-Carry (bps p.a.)
    lend_spread_bps: float = 20.0           # Short-rebate haircut below SOFR on Reverse C&C (bps p.a.)
    allow_reverse_cash_and_carry: bool = True
    execution_lag_days: int = 1             # 1 = next-day close execution; 0 = same-day MOC execution
    flatten_days_before_expiry: int = 2     # Force flat N trading days prior to SOQ settlement


def _generate_target_positions(priced_df: pd.DataFrame, config: BacktestConfig) -> pd.Series:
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
        if soq[i] or tdays_left[i] <= min_tdays:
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


def run_backtest(
    priced_df: pd.DataFrame,
    config: BacktestConfig = BacktestConfig(),
) -> pd.DataFrame:
    """
    Execute the basis strategy backtest and return a daily DataFrame with positions,
    turnover, gross/net daily excess returns, and cumulative equity curves.
    """
    if config.execution_lag_days < 0:
        raise ValueError("execution_lag_days must be >= 0")

    bt = priced_df.copy()
    bt["target_position"] = _generate_target_positions(bt, config)

    # Position held OVER the interval [t-1, t]:
    # - If execution_lag_days == 0 (same-close MOC): signal at t-1 close is entered at t-1 close,
    #   so held position over [t-1, t] is target_position.shift(1).
    # - If execution_lag_days == 1 (next-day close): signal at t-2 close is entered at t-1 close,
    #   so held position over [t-1, t] is target_position.shift(2).
    shift_steps = 1 + config.execution_lag_days
    held_pos = bt["target_position"].shift(shift_steps).fillna(0).astype(int)

    # Hard microstructure safety guard: NEVER hold across SOQ settlement day or new-contract roll day.
    # Flattening occurs at the prior regular 4:00pm close, so held_pos over [t-1, t] is 0 on SOQ & roll days.
    unsafe_interval = bt["is_soq_settlement"].astype(bool) | bt["is_roll_date"].astype(bool)
    held_pos = held_pos.mask(unsafe_interval, 0)
    bt["held_position"] = held_pos

    # Verify contract consistency across every active holding interval
    same_contract = bt["contract_code"] == bt["contract_code"].shift(1)
    if not same_contract[bt["held_position"] != 0].all():
        raise AssertionError("Position held across distinct futures contracts!")

    # Position turnover executed at t-1 close (entering interval [t-1, t]) and exit cost when flattening
    # Express trading cost at the timestamp the trade occurs:
    # Executed position at close of day t is `held_pos.shift(-1)` (what we carry into tomorrow),
    # or equivalently turnover on day t is |exec_pos_t - exec_pos_{t-1}|.
    exec_pos_at_close = bt["held_position"].shift(-1).fillna(0).astype(int)
    bt["executed_position_close"] = exec_pos_at_close
    bt["turnover_units"] = (exec_pos_at_close - exec_pos_at_close.shift(1).fillna(0)).abs()

    # Exact delta-neutral tailed hedge P&L over [t-1, t] per $1 of Spot notional S_{t-1}
    # Per McDonald (Ch. 5, "Tailing the Hedge"), daily mark-to-market futures require holding
    # h_{t-1} = S_{t-1} / F^*_{t-1} = exp(-(r - div) * tau_{t-1}) futures units per 1 spot unit
    # so spot-beta exposure cancels exactly even during large market rallies/selloffs.
    spot_prev = bt["spot_close"].shift(1)
    fut_prev = bt["futures_close"].shift(1)
    fair_prev = bt["fair_futures"].shift(1)
    tail_ratio = (spot_prev / fair_prev).fillna(1.0)

    spot_price_ret = (bt["spot_close"] - spot_prev) / spot_prev
    tailed_fut_ret = tail_ratio * ((bt["futures_close"] - fut_prev) / spot_prev)

    cal_dt = bt.index.to_series().diff().dt.days.fillna(0.0) / 365.0
    r_base_prev = bt["r_sofr_cont"].shift(1).fillna(0.0)
    div_prev = bt["div_yield_cont"].shift(1).fillna(0.0)

    r_borrow_prev = r_base_prev + (config.borrow_spread_bps * 1e-4)
    r_lend_prev = r_base_prev - (config.lend_spread_bps * 1e-4)

    # Short Basis / Cash-and-Carry (held_pos == -1): Long Spot + Div - Borrow - Tailed Short Futures
    pnl_short_basis = (spot_price_ret + div_prev * cal_dt - r_borrow_prev * cal_dt) - tailed_fut_ret
    # Long Basis / Reverse C&C     (held_pos == +1): Tailed Long Futures - Spot - Div + Lend
    pnl_long_basis = tailed_fut_ret - (spot_price_ret + div_prev * cal_dt) + r_lend_prev * cal_dt

    gross_ret = np.where(
        bt["held_position"] == -1,
        pnl_short_basis,
        np.where(bt["held_position"] == 1, pnl_long_basis, 0.0),
    )
    gross_ret = np.nan_to_num(gross_ret, nan=0.0)

    # Transaction cost incurred when changing position (charged on the day turnover executes)
    cost_drag = bt["turnover_units"] * (config.one_way_cost_bps * 1e-4)

    bt["gross_return"] = gross_ret
    bt["cost_drag"] = cost_drag
    bt["net_return"] = bt["gross_return"] - bt["cost_drag"]

    bt["gross_equity"] = (1.0 + bt["gross_return"]).cumprod()
    bt["net_equity"] = (1.0 + bt["net_return"]).cumprod()
    bt["running_peak"] = bt["net_equity"].cummax()
    bt["drawdown"] = (bt["net_equity"] / bt["running_peak"]) - 1.0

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

    gross_sharpe = float((gross_r.mean() * ann_factor) / gross_vol) if gross_vol > 1e-12 else 0.0
    net_sharpe = float((net_r.mean() * ann_factor) / net_vol) if net_vol > 1e-12 else 0.0

    downside = net_r[net_r < 0.0]
    downside_vol = float(np.sqrt((downside ** 2).mean() * ann_factor)) if len(downside) > 0 else 0.0
    sortino = float((net_r.mean() * ann_factor) / downside_vol) if downside_vol > 1e-12 else 0.0

    max_dd = float(bt_df["drawdown"].min())
    calmar = float(net_ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    active_mask = bt_df["held_position"] != 0
    time_in_market_pct = float(active_mask.mean() * 100.0)

    # Identify discrete trade episodes (contiguous non-zero held_position blocks)
    pos = bt_df["held_position"]
    trade_id = ((pos != pos.shift(1)) & (pos != 0)).cumsum()
    active_trades = bt_df[pos != 0].groupby(trade_id[pos != 0])

    trade_pnls: List[float] = []
    holding_lengths: List[int] = []
    for _, grp in active_trades:
        # Approximate round-trip net trade P&L (gross holding P&L minus entry+exit round-trip cost)
        trade_pnls.append(float(grp["gross_return"].sum()))
        holding_lengths.append(len(grp))

    n_trades = len(trade_pnls)
    total_cost_bps = float(bt_df["cost_drag"].sum() * 1e4)
    avg_cost_per_trade = (bt_df["cost_drag"].sum() / n_trades) if n_trades > 0 else 0.0
    net_trade_pnls = [p - avg_cost_per_trade for p in trade_pnls]
    win_rate_pct = (
        float(sum(1 for p in net_trade_pnls if p > 0.0) / n_trades * 100.0) if n_trades > 0 else 0.0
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
    Evaluate strategy robustness across transaction cost assumptions and execution lags
    (0 = same-close MOC vs. 1 = next-day 4:00pm close execution).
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
        cfg = BacktestConfig(strategy_mode=mode, one_way_cost_bps=1.0, execution_lag_days=1)
        bt_res = run_backtest(priced, cfg)
        summary = compute_performance_summary(bt_res)
        print(f"\n=== BACKTEST SUMMARY ({mode}, lag=1d, one_way_cost=1.0 bps) ===")
        for k, v in summary.items():
            print(f"  {k:26s}: {v:8.2f}")

    print("\n=== COST & EXECUTION LAG SENSITIVITY (Z-Score Strategy) ===")
    sens = run_cost_and_lag_sensitivity(priced)
    print(sens.round(2).to_string(index=False))
