"""
Cost-of-Carry Fair-Value, Implied Financing & No-Arbitrage Bounds Engine.

Mathematical specification (McDonald, Derivatives Markets, Ch. 5):
1. Frictionless Cost-of-Carry Fair Value:
       F^*_{t,T} = S_t * exp((r_t - q_t) * tau_t)
   where tau_t = (T - t) / 365 is annualized time-to-maturity, r_t is the selected
   continuously compounded funding proxy (`sofr`, `tbill`, `term_proxy`, or external `ois`),
   and q_t is the trailing 365-day continuous dividend yield proxy.
2. Implied Equity Financing Rate (evaluated when days_to_expiry >= min_days_for_implied_repo):
       r_implied,t = q_t + (1 / tau_t) * ln(F_t / S_t)
   Note: Spreads over overnight SOFR combine term-structure expectations, dividend-forecast
   differences, and market intermediation frictions.
3. Asymmetric-Funding & Transaction-Cost No-Arbitrage Bounds:
       F^+_t = S_t * (1 + c) * exp((r_t + s_borrow - q_t) * tau_t)
       F^-_t = S_t * (1 - c) * exp((r_t - s_lend   - q_t) * tau_t)
4. Eligibility Masking:
   Excludes quarterly 9:30 a.m. SOQ settlement days (`is_soq_settlement`) and, by default,
   1:00 p.m. NYSE early-close sessions (`exclude_early=True`) from pricing signals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PricingConfig:
    """Configuration parameters for ES futures fair-value and no-arbitrage bounds."""

    rate_benchmark: Literal["sofr", "tbill", "term_proxy", "ois"] = "sofr"
    roundtrip_cost_bps: float = 4.0      # Round-trip signal buffer cost c (bps of spot)
    borrow_spread_bps: float = 40.0      # Cash borrowing spread over benchmark rate (bps p.a.)
    lend_spread_bps: float = 20.0        # Short-proceeds lending haircut below benchmark (bps p.a.)
    min_days_for_implied_repo: int = 7   # Minimum calendar days remaining to invert 1/tau safely
    exclude_early: bool = True           # Mask 1:00 p.m. NYSE early-close sessions from signals
    zscore_window: int = 40              # Causal rolling window (eligible sessions) for Z-score


def compute_pricing_metrics(
    df: pd.DataFrame,
    config: PricingConfig = PricingConfig(),
) -> pd.DataFrame:
    """
    Enrich the cleaned daily dataset with theoretical fair value, mispricing,
    implied financing rate, benchmark spreads, no-arbitrage bounds, and rolling Z-scores.
    """
    if config.zscore_window < 2:
        raise ValueError("zscore_window must be at least 2")

    out = df.copy()
    out["excluded_early"] = out.get("early_close", False) & config.exclude_early

    if config.rate_benchmark == "sofr":
        r_bench = out["r_sofr_cont"]
    elif config.rate_benchmark == "tbill":
        r_bench = out["r_tbill_cont"]
    elif config.rate_benchmark == "term_proxy":
        # Exploratory linear blend between overnight SOFR and 3M Treasury over 91 days
        tenor_weight = (out["days_to_expiry"] / 91.0).clip(0.0, 1.0)
        r_bench = (1.0 - tenor_weight) * out["r_sofr_cont"] + tenor_weight * out["r_tbill_cont"]
    elif config.rate_benchmark == "ois":
        r_bench = out["ois_cont"]
        if not np.isfinite(r_bench).all():
            raise ValueError("Missing or non-finite OIS curve values")
    else:
        raise ValueError(f"Unsupported rate_benchmark: {config.rate_benchmark}")

    tau = out["time_to_maturity"]
    spot = out["spot_close"]
    fut = out["futures_close"]
    div_y = out["div_yield_cont"]
    ineligible_mask = out["is_soq_settlement"].astype(bool) | out["excluded_early"].astype(bool)

    # 1. Frictionless Cost-of-Carry Fair Value
    out["benchmark_rate_cont"] = r_bench
    out["fair_futures"] = spot * np.exp((r_bench - div_y) * tau)
    out["fair_basis_pts"] = out["fair_futures"] - spot

    raw_mispricing_pts = fut - out["fair_futures"]
    out["mispricing_pts"] = raw_mispricing_pts.mask(ineligible_mask, np.nan)
    out["mispricing_bps"] = (out["mispricing_pts"] / spot) * 1e4

    # 2. No-Arbitrage Bounds with Transaction Costs & Asymmetric Borrowing/Lending Spreads
    c_prop = config.roundtrip_cost_bps * 1e-4
    r_borrow = r_bench + (config.borrow_spread_bps * 1e-4)
    r_lend = r_bench - (config.lend_spread_bps * 1e-4)

    out["arb_upper_bound"] = spot * (1.0 + c_prop) * np.exp((r_borrow - div_y) * tau)
    out["arb_lower_bound"] = spot * (1.0 - c_prop) * np.exp((r_lend - div_y) * tau)

    out["arb_upper_band_bps"] = ((out["arb_upper_bound"] - out["fair_futures"]) / spot) * 1e4
    out["arb_lower_band_bps"] = ((out["arb_lower_bound"] - out["fair_futures"]) / spot) * 1e4

    # Arbitrage breach indicator on eligible sessions:
    # -1 -> Futures > F^+ (Rich futures: Short Futures / Long Spot Cash-and-Carry)
    # +1 -> Futures < F^- (Cheap futures: Long Futures / Short Spot Reverse Cash-and-Carry)
    #  0 -> Inside no-arbitrage band [F^-, F^+]
    eligible = ~ineligible_mask
    breach = np.zeros(len(out), dtype=int)
    breach = np.where(eligible & (fut > out["arb_upper_bound"]), -1, breach)
    breach = np.where(eligible & (fut < out["arb_lower_bound"]), 1, breach)
    out["arb_breach_signal"] = breach
    out["inside_no_arb_band"] = np.where(eligible, breach == 0, np.nan)

    # 3. Implied Equity Financing Rate & Benchmark Spreads
    repo_valid = eligible & (out["days_to_expiry"] >= config.min_days_for_implied_repo)
    safe_tau = tau.where(repo_valid, np.nan)
    implied_repo = div_y + (np.log(fut / spot) / safe_tau)

    out["implied_repo_cont"] = implied_repo
    out["financing_spread_sofr_bps"] = (implied_repo - out["r_sofr_cont"]) * 1e4
    out["financing_spread_tbill_bps"] = (implied_repo - out["r_tbill_cont"]) * 1e4

    # 4. Rolling Z-Score of Mispricing over full eligible window (no partial early warm-up)
    eligible_mispricing = out.loc[eligible, "mispricing_bps"]
    roll_mean = eligible_mispricing.rolling(
        window=config.zscore_window, min_periods=config.zscore_window
    ).mean()
    roll_std = eligible_mispricing.rolling(
        window=config.zscore_window, min_periods=config.zscore_window
    ).std()
    eligible_zscore = (eligible_mispricing - roll_mean) / roll_std.replace(0.0, np.nan)

    out["mispricing_roll_mean_bps"] = roll_mean.reindex(out.index).ffill()
    out["mispricing_roll_std_bps"] = roll_std.reindex(out.index).ffill()
    out["mispricing_zscore"] = eligible_zscore.reindex(out.index)

    return out


def summarize_pricing_by_year(priced_df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce an annual summary table across eligible sessions covering Spot, Basis,
    SOFR, 3M T-Bill, Dividend Yield, Implied Repo Rate, Spread vs. SOFR, and Band Adherence.
    """
    eligible_df = priced_df[priced_df["mispricing_bps"].notna()].copy()
    grouped = eligible_df.groupby(eligible_df.index.year)

    summary = pd.DataFrame(
        {
            "trading_days": grouped["spot_close"].count(),
            "mean_spot": grouped["spot_close"].mean(),
            "mean_basis_pts": grouped["basis_points"].mean(),
            "sofr_pct": grouped["r_sofr_cont"].mean() * 100.0,
            "tbill_pct": grouped["r_tbill_cont"].mean() * 100.0,
            "div_yield_pct": grouped["div_yield_cont"].mean() * 100.0,
            "implied_repo_pct": grouped["implied_repo_cont"].mean() * 100.0,
            "spread_vs_sofr_bps": grouped["financing_spread_sofr_bps"].mean(),
            "mispricing_mean_bps": grouped["mispricing_bps"].mean(),
            "mispricing_std_bps": grouped["mispricing_bps"].std(),
            "pct_inside_no_arb_band": grouped["inside_no_arb_band"].mean() * 100.0,
        }
    )
    summary.index.name = "year"
    return summary


def attach_ois(df: pd.DataFrame, ois_curve: pd.DataFrame) -> pd.DataFrame:
    """
    Interpolate an external continuously compounded OIS zero curve onto contract tenors.

    Parameters:
    - `ois_curve`: DataFrame indexed by availability Timestamp, with integer tenor-day columns
      (e.g., 1, 7, 30, 90, 180) containing continuous decimal zero rates. Uses strictly prior
      available curve dates (`searchsorted(..., side='left') - 1`) and rejects stale (>7d) curves.
    """
    curve = ois_curve.sort_index().copy()
    curve.columns = curve.columns.astype(int)
    curve = curve.sort_index(axis=1)
    if (
        curve.columns.has_duplicates
        or curve.index.has_duplicates
        or not np.isfinite(curve).all().all()
    ):
        raise ValueError("Invalid OIS curve structure or non-finite rate entries")

    prior_curve_idx = curve.index.searchsorted(df.index, side="left") - 1
    if (prior_curve_idx < 0).any() or ((df.index - curve.index[prior_curve_idx]).days > 7).any():
        raise ValueError("Missing or stale OIS curve relative to equity session dates")

    target_tenors = df["days_to_expiry"].clip(lower=1)
    if not target_tenors.between(curve.columns.min(), curve.columns.max()).all():
        raise ValueError("Insufficient OIS tenor coverage for observed days_to_expiry")

    tenor_grid = curve.columns.to_numpy(dtype=float)
    curve_matrix = curve.to_numpy(dtype=float)
    interpolated = [
        float(np.interp(tenor_day, tenor_grid, curve_row))
        for tenor_day, curve_row in zip(target_tenors, curve_matrix[prior_curve_idx])
    ]
    return df.assign(ois_cont=interpolated)
