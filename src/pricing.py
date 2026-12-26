"""Price the equity index future and form signals from eligible daily closes.

For annual continuous financing r, dividend yield q and years to expiry T,
fair value F* = S exp((r - q) T). Inverting the observed F yields implied
financing q + log(F/S)/T. Exclude the final week from that inversion because
division by small T magnifies price noise. The rolling signal standardizes
10,000 (F - F*) / S using eligible observations through the signal date.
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
    roundtrip_cost_bps: float = 4.0  # Round-trip execution + bid-ask cost (bps of spot)
    borrow_spread_bps: float = (
        40.0  # Cash borrowing spread over benchmark rate (bps p.a.)
    )
    lend_spread_bps: float = (
        20.0  # Short-proceeds lending haircut below benchmark (bps p.a.)
    )
    min_days_for_implied_repo: int = (
        7  # Avoid 1/tau noise explosion in final week before expiry
    )
    exclude_early: bool = True
    zscore_window: int = 40  # Causal rolling window (trading days) for regime Z-score


def compute_pricing_metrics(
    df: pd.DataFrame,
    config: PricingConfig = PricingConfig(),
) -> pd.DataFrame:
    """
    Enrich the cleaned daily dataset with theoretical fair value, mispricing,
    implied repo rate, financing spreads, no-arbitrage bounds, and causal rolling Z-scores.
    """
    if config.zscore_window < 2:
        raise ValueError("Invalid window")
    out = df.copy()
    out["excluded_early"] = out.get("early_close", False) & config.exclude_early

    if config.rate_benchmark == "sofr":
        r_bench = out["r_sofr_cont"]
    elif config.rate_benchmark == "tbill":
        r_bench = out["r_tbill_cont"]
    elif config.rate_benchmark == "term_proxy":
        weight = (out.days_to_expiry / 91).clip(0, 1)
        r_bench = (1 - weight) * out.r_sofr_cont + weight * out.r_tbill_cont
    elif config.rate_benchmark == "ois":
        r_bench = out["ois_cont"]
        if not np.isfinite(r_bench).all():
            raise ValueError("Missing OIS")
    else:
        raise ValueError(f"Unsupported rate_benchmark: {config.rate_benchmark}")

    tau = out["time_to_maturity"]
    spot = out["spot_close"]
    fut = out["futures_close"]
    div_y = out["div_yield_cont"]
    soq_mask = out["is_soq_settlement"].astype(bool) | out.excluded_early

    # 1. Frictionless Cost-of-Carry Fair Value
    out["benchmark_rate_cont"] = r_bench
    out["fair_futures"] = spot * np.exp((r_bench - div_y) * tau)
    out["fair_basis_pts"] = out["fair_futures"] - spot

    # Mask synchronous mispricing on 9:30am SOQ settlement day (timestamp mismatch vs 4:00pm spot)
    raw_mispricing_pts = fut - out["fair_futures"]
    out["mispricing_pts"] = raw_mispricing_pts.mask(soq_mask, np.nan)
    out["mispricing_bps"] = (out["mispricing_pts"] / spot) * 1e4

    # 2. No-Arbitrage Bounds with Transaction Costs & Asymmetric Borrowing/Lending Spreads
    c_prop = config.roundtrip_cost_bps * 1e-4
    r_borrow = r_bench + (config.borrow_spread_bps * 1e-4)
    r_lend = r_bench - (config.lend_spread_bps * 1e-4)

    out["arb_upper_bound"] = spot * (1.0 + c_prop) * np.exp((r_borrow - div_y) * tau)
    out["arb_lower_bound"] = spot * (1.0 - c_prop) * np.exp((r_lend - div_y) * tau)

    out["arb_upper_band_bps"] = (
        (out["arb_upper_bound"] - out["fair_futures"]) / spot
    ) * 1e4
    out["arb_lower_band_bps"] = (
        (out["arb_lower_bound"] - out["fair_futures"]) / spot
    ) * 1e4

    # Arbitrage breach indicator on synchronous days:
    # -1 -> Futures > F^+ (Overpriced futures: Short Futures / Long Spot Cash-and-Carry)
    # +1 -> Futures < F^- (Underpriced futures: Long Futures / Short Spot Reverse Cash-and-Carry)
    #  0 -> Inside no-arbitrage band [F^-, F^+]
    breach = np.zeros(len(out), dtype=int)
    valid_sync = ~soq_mask
    breach = np.where(valid_sync & (fut > out["arb_upper_bound"]), -1, breach)
    breach = np.where(valid_sync & (fut < out["arb_lower_bound"]), 1, breach)
    out["arb_breach_signal"] = breach
    out["inside_no_arb_band"] = np.where(valid_sync, breach == 0, np.nan)

    # 3. Implied Equity Repo Rate & Financing Spreads (masked when days_to_expiry < min_days or SOQ)
    repo_valid = valid_sync & (
        out["days_to_expiry"] >= config.min_days_for_implied_repo
    )
    safe_tau = tau.where(repo_valid, np.nan)
    implied_repo = div_y + (np.log(fut / spot) / safe_tau)

    out["implied_repo_cont"] = implied_repo
    out["financing_spread_sofr_bps"] = (implied_repo - out["r_sofr_cont"]) * 1e4
    out["financing_spread_tbill_bps"] = (implied_repo - out["r_tbill_cont"]) * 1e4

    # 4. Strictly Causal Rolling Z-Score of Mispricing (adapts to shifting dealer funding regimes)
    # Computed over synchronous observations only, then aligned back to full index
    sync_m = out.loc[valid_sync, "mispricing_bps"]
    roll_mean = sync_m.rolling(
        window=config.zscore_window, min_periods=config.zscore_window
    ).mean()
    roll_std = sync_m.rolling(
        window=config.zscore_window, min_periods=config.zscore_window
    ).std()
    sync_z = (sync_m - roll_mean) / roll_std.replace(0.0, np.nan)

    out["mispricing_roll_mean_bps"] = roll_mean.reindex(out.index).ffill()
    out["mispricing_roll_std_bps"] = roll_std.reindex(out.index).ffill()
    out["mispricing_zscore"] = sync_z.reindex(out.index)

    return out


def summarize_pricing_by_year(priced_df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce an annual institutional summary table across 2022–2026 covering
    Spot, Basis, SOFR, Implied Repo Rate, Financing Spread, Mispricing, and No-Arb Band adherence.
    """
    sync = priced_df[priced_df.mispricing_bps.notna()].copy()
    grouped = sync.groupby(sync.index.year)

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


def attach_ois(df, curve):
    """Continuous decimal zero rates, columns in days, index = availability date."""
    curve = curve.sort_index()
    curve.columns = curve.columns.astype(int)
    curve = curve.sort_index(axis=1)
    if (
        curve.columns.has_duplicates
        or curve.index.has_duplicates
        or not np.isfinite(curve).all().all()
    ):
        raise ValueError("Invalid curve")
    idx = curve.index.searchsorted(df.index, side="left") - 1
    if (idx < 0).any() or ((df.index - curve.index[idx]).days > 7).any():
        raise ValueError("Missing or stale OIS")
    tenor = df.days_to_expiry.clip(lower=1)
    if not tenor.between(curve.columns.min(), curve.columns.max()).all():
        raise ValueError("Insufficient tenor coverage")
    return df.assign(
        ois_cont=[
            np.interp(t, curve.columns, row)
            for t, row in zip(tenor, curve.to_numpy()[idx])
        ]
    )
