"""
ES Basis Quant — Interactive Institutional Analytics & Backtesting Dashboard.

Launch locally:
    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import replace
import importlib
import inspect

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import src.backtest as _bt_mod
import src.data_loader as _dl_mod
import src.pricing as _pr_mod
import src.research as _rs_mod

# Ensure Streamlit Cloud hot-reloads updated `src.*` submodules after live Git pushes
if "rebalance_threshold" not in inspect.signature(_bt_mod.BacktestConfig).parameters:
    importlib.reload(_dl_mod)
    importlib.reload(_pr_mod)
    importlib.reload(_bt_mod)
    importlib.reload(_rs_mod)

from src.backtest import (
    BacktestConfig,
    REBALANCE_MODES,
    equity,
    compute_performance_summary,
    run_backtest,
    run_cost_and_lag_sensitivity,
)
from src.data_loader import build_dataset, load_processed_dataset
from src.pricing import (
    PricingConfig,
    compute_pricing_metrics,
    summarize_pricing_by_year,
)
from src.research import compute_statistical_inference

st.set_page_config(
    page_title="ES Basis Quant | S&P 500 Futures Pricing & Arbitrage Engine",
    layout="wide",
)


@st.cache_data(show_spinner="Loading S&P 500 Spot, ES Futures & FRED Rate Data...")
def get_base_dataset() -> pd.DataFrame:
    return load_processed_dataset(auto_build=True)


def main() -> None:
    st.title(
        "ES Basis Quant: S&P 500 E-mini Fair-Value, Implied Repo & Arbitrage Engine"
    )
    st.caption(
        "Empirical cost-of-carry pricing, implied equity financing spreads (vs. SOFR & 3M T-Bills), "
        "transaction-cost-adjusted no-arbitrage bounds, and tailed basis arbitrage backtesting."
    )

    # ---------------- Sidebar Controls ----------------
    with st.sidebar:
        st.header("Model & Friction Parameters")

        if st.button("Refresh Live Data (Yahoo & FRED)", width="stretch"):
            with st.spinner("Downloading latest ^GSPC, ES=F, SPY, DGS3MO & SOFR..."):
                build_dataset(save_files=True)
                st.cache_data.clear()
            st.success("Dataset updated!")

        base_df = get_base_dataset()
        min_dt = base_df.index.min().date()
        max_dt = base_df.index.max().date()

        date_range = st.date_input(
            "Sample Window",
            value=(min_dt, max_dt),
            min_value=min_dt,
            max_value=max_dt,
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        else:
            start_dt, end_dt = pd.Timestamp(min_dt), pd.Timestamp(max_dt)

        st.subheader("1. Pricing & No-Arbitrage Bounds")
        rate_benchmark = st.selectbox(
            "Risk-Free / OIS Benchmark",
            options=["sofr", "tbill", "term_proxy"],
            format_func=lambda x: (
                "SOFR (Overnight Secured Financing)"
                if x == "sofr"
                else (
                    "3M Treasury"
                    if x == "tbill"
                    else "Interpolated SOFR/Treasury proxy"
                )
            ),
            index=0,
        )
        borrow_spread_bps = st.slider(
            "Dealer Borrow Spread over Benchmark (bps p.a.)",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=5.0,
            help="Prime-broker balance-sheet spread above the chosen benchmark required to finance long cash equities.",
        )
        lend_spread_bps = st.slider(
            "Short-Proceeds Haircut below Benchmark (bps p.a.)",
            min_value=0.0,
            max_value=100.0,
            value=20.0,
            step=5.0,
            help="Interest haircut on short equity proceeds in Reverse Cash-and-Carry.",
        )
        roundtrip_band_bps = st.slider(
            "No-Arb Band Round-Trip Execution Cost (bps)",
            min_value=0.0,
            max_value=20.0,
            value=4.0,
            step=0.5,
        )
        zscore_window = st.slider(
            "Rolling Regime Z-Score Window (days)",
            min_value=20,
            max_value=90,
            value=40,
            step=5,
        )
        exclude_early = st.checkbox(
            "Exclude 1:00 p.m. Early-Close Sessions",
            value=True,
            help="Masks 11 NYSE half-day sessions and flattens positions ahead of early closes.",
        )

        st.subheader("2. Backtest & Execution Realism")
        strategy_mode = st.selectbox(
            "Trading Strategy Mode",
            options=["zscore_mean_reversion", "no_arbitrage_band"],
            format_func=lambda x: (
                "Regime Z-Score Basis Mean-Reversion"
                if x == "zscore_mean_reversion"
                else "Structural No-Arbitrage Band Breach"
            ),
            index=0,
        )
        spot_leg = st.selectbox(
            "Cash Leg Instrument",
            options=["spy", "index"],
            format_func=lambda x: (
                "SPY ETF (Tradable Cash Leg + Ex-Date Dividends)"
                if x == "spy"
                else "S&P 500 Index (Theoretical Fractional Benchmark)"
            ),
        )
        funding = st.selectbox(
            "Cash Financing Rate",
            options=["sofr", "tbill", "pricing"],
            format_func=lambda x: (
                "SOFR (Overnight Secured Financing)"
                if x == "sofr"
                else (
                    "3M Treasury Bill (DGS3MO)"
                    if x == "tbill"
                    else "Match Selected Pricing Benchmark"
                )
            ),
        )
        rebalance_mode = st.selectbox(
            "Position Rebalancing Policy",
            options=["fixed", "threshold", "daily"],
            format_func=lambda m: (
                "Fixed at Entry (Lock units until exit)"
                if m == "fixed"
                else (
                    "Threshold (Rebalance on notional drift)"
                    if m == "threshold"
                    else "Daily Dynamic (Resize every session)"
                )
            ),
            index=0,
        )
        threshold_pct = st.slider("Rebalance Drift Threshold (%)", 0.5, 10.0, 5.0, 0.5,
            help="Also applies to the threshold row in the rebalancing comparison.")
        integer = st.checkbox(
            "Whole ES Contracts ($10M reference notional)", value=True
        )
        tailed = st.checkbox(
            "Tailed Futures Hedge (McDonald Ch. 5)",
            value=True,
            help="Sizes ES contracts against fair futures price F* rather than spot S to neutralize daily MTM beta leakage.",
        )
        execution_lag_days = st.radio(
            "Execution Latency",
            options=[1, 0],
            index=0,
            format_func=lambda d: (
                "0-Day Lag (diagnostic only)"
                if d == 0
                else "1-Day Lag (Next session close)"
            ),
            help="Same-close execution uses unavailable information.",
        )
        one_way_cost_bps = st.slider(
            "Backtest One-Way Transaction Cost (bps)",
            min_value=0.0,
            max_value=6.0,
            value=1.0,
            step=0.25,
            help="Combined one-way slippage + commission per unit change in the spot-futures pair.",
        )
        if strategy_mode == "zscore_mean_reversion":
            z_entry = st.slider("Z-Score Entry Threshold", 0.75, 3.0, 1.5, 0.25)
            z_exit = st.slider("Z-Score Exit Threshold", 0.0, 1.0, 0.25, 0.05)
        else:
            z_entry, z_exit = 1.5, 0.25

        allow_reverse = st.checkbox(
            "Allow Reverse Cash-and-Carry (Short Spot / Long ES)", value=True
        )
        notional_leverage = st.slider(
            "Display Leverage Multiplier (1x = Unlevered Cash Notional)",
            min_value=1.0,
            max_value=10.0,
            value=1.0,
            step=1.0,
            help="Scales daily excess returns linearly to illustrate futures/prime-broker capital efficiency (Sharpe is invariant).",
        )

    # ---------------- Run Pricing & Backtest ----------------
    df_slice = base_df.loc[start_dt:end_dt].copy()
    if len(df_slice) < 30:
        st.warning("Please select a date window with at least 30 trading days.")
        return

    if execution_lag_days == 0:
        st.warning("Same-close look-ahead scenario. Diagnostic only.")
    if z_exit >= z_entry:
        st.warning("Exit threshold must be smaller than entry.")
        return
    pricing_cfg = PricingConfig(
        rate_benchmark=rate_benchmark,
        roundtrip_cost_bps=roundtrip_band_bps,
        borrow_spread_bps=borrow_spread_bps,
        lend_spread_bps=lend_spread_bps,
        exclude_early=exclude_early,
        zscore_window=zscore_window,
    )
    priced_df = compute_pricing_metrics(base_df.loc[:end_dt], pricing_cfg).loc[
        start_dt:
    ]

    bt_cfg = BacktestConfig(
        spot_leg=spot_leg,
        funding=funding,
        integer_contracts=integer,
        tailed=tailed,
        rebalance_mode=rebalance_mode,
        rebalance_threshold=threshold_pct / 100.0,
        strategy_mode=strategy_mode,
        z_entry=z_entry,
        z_exit=z_exit,
        one_way_cost_bps=one_way_cost_bps,
        borrow_spread_bps=borrow_spread_bps,
        lend_spread_bps=lend_spread_bps,
        allow_reverse_cash_and_carry=allow_reverse,
        execution_lag_days=execution_lag_days,
        flatten_days_before_expiry=2,
    )
    bt_df = run_backtest(priced_df, bt_cfg)

    # Optional display leverage scaling on excess returns
    if notional_leverage != 1.0:
        bt_display = bt_df.copy()
        bt_display["gross_return"] = bt_df["gross_return"] * notional_leverage
        bt_display["net_return"] = bt_df["net_return"] * notional_leverage
        bt_display["cost_drag"] = bt_df["cost_drag"] * notional_leverage
        equity(bt_display)
    else:
        bt_display = bt_df

    perf = compute_performance_summary(bt_display)
    inf = compute_statistical_inference(bt_display)
    sync_df = priced_df[priced_df.mispricing_bps.notna()]

    # ---------------- Top KPI Row ----------------
    c1, c2, c3, c4, c5 = st.columns(5)
    mean_repo_spread = sync_df["financing_spread_sofr_bps"].mean()
    pct_in_band = sync_df["inside_no_arb_band"].mean() * 100.0

    c1.metric(
        "Mean Implied Repo vs. SOFR",
        f"{mean_repo_spread:+.1f} bps",
        help="Average annualized spread of ES implied financing rate over overnight SOFR.",
    )
    c2.metric(
        "Days Inside No-Arb Band",
        f"{pct_in_band:.1f}%",
        help="Percentage of eligible daily observations falling within [F^-, F^+].",
    )
    c3.metric(
        f"Net Sharpe Ratio ({notional_leverage:.0f}x)",
        f"{perf['net_sharpe']:.2f}",
        delta=f"Gross: {perf['gross_sharpe']:.2f}",
    )
    c4.metric(
        f"Net Ann. Excess Return ({notional_leverage:.0f}x)",
        f"{perf['net_ann_return_pct']:+.2f}%",
        delta=f"Max DD: {perf['max_drawdown_pct']:.2f}%",
    )
    c5.metric(
        "Completed Trades / Win Rate",
        f"{int(perf['num_trades'])} trades",
        delta=f"Win Rate: {perf['win_rate_pct']:.1f}%",
    )

    # ---------------- Main Analytics Tabs ----------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Fair Value & No-Arbitrage Band",
            "Implied Repo & Funding Regimes",
            "Backtest & Tear-Sheet",
            "Rebalancing, Latency & Costs",
        ]
    )

    # === TAB 1: Fair Value Mispricing & Basis Convergence ===
    with tab1:
        st.subheader(
            "Mispricing Relative to Frictionless Fair Value & Dynamic No-Arbitrage Channel"
        )
        fig_band = go.Figure()
        fig_band.add_trace(
            go.Scatter(
                x=sync_df.index,
                y=sync_df["arb_upper_band_bps"],
                mode="lines",
                line=dict(color="rgba(239, 85, 59, 0.55)", width=1.3, dash="dash"),
                name="Upper Bound F⁺ (Cash-and-Carry Threshold)",
            )
        )
        fig_band.add_trace(
            go.Scatter(
                x=sync_df.index,
                y=sync_df["arb_lower_band_bps"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(99, 110, 250, 0.08)",
                line=dict(color="rgba(0, 204, 150, 0.55)", width=1.3, dash="dash"),
                name="Lower Bound F⁻ (Reverse C&C Threshold)",
            )
        )
        fig_band.add_trace(
            go.Scatter(
                x=sync_df.index,
                y=sync_df["mispricing_bps"],
                mode="lines",
                line=dict(color="#636EFA", width=1.5),
                name="Observed Mispricing (F - F*) / S (bps)",
            )
        )
        fig_band.add_trace(
            go.Scatter(
                x=sync_df.index,
                y=sync_df["mispricing_roll_mean_bps"],
                mode="lines",
                line=dict(color="#FFA15A", width=2.0),
                name=f"{zscore_window}D Rolling Equilibrium Spread (bps)",
            )
        )

        breach_up = sync_df[sync_df["arb_breach_signal"] == -1]
        breach_dn = sync_df[sync_df["arb_breach_signal"] == 1]
        if not breach_up.empty:
            fig_band.add_trace(
                go.Scatter(
                    x=breach_up.index,
                    y=breach_up["mispricing_bps"],
                    mode="markers",
                    marker=dict(color="#EF553B", size=5),
                    name="Rich Breach (F > F⁺ → Short Basis)",
                )
            )
        if not breach_dn.empty:
            fig_band.add_trace(
                go.Scatter(
                    x=breach_dn.index,
                    y=breach_dn["mispricing_bps"],
                    mode="markers",
                    marker=dict(color="#00CC96", size=5),
                    name="Cheap Breach (F < F⁻ → Long Basis)",
                )
            )

        fig_band.add_hline(y=0.0, line_width=1, line_color="gray", line_dash="dot")
        fig_band.update_layout(
            height=430,
            yaxis_title="Mispricing (% of Spot, in bps)",
            xaxis_title="Date",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=40, r=20, t=40, b=30),
        )
        st.plotly_chart(fig_band, width="stretch")

        st.subheader(
            "Quarterly Sawtooth Basis Convergence (F - S) vs. Theoretical Carry Basis"
        )
        fig_basis = make_subplots(specs=[[{"secondary_y": True}]])
        fig_basis.add_trace(
            go.Scatter(
                x=sync_df.index,
                y=sync_df["basis_points"],
                mode="lines",
                name="Observed Basis (F - S, Index Pts)",
                line=dict(color="#00CC96", width=1.6),
            ),
            secondary_y=False,
        )
        fig_basis.add_trace(
            go.Scatter(
                x=sync_df.index,
                y=sync_df["fair_basis_pts"],
                mode="lines",
                name="Theoretical Cost-of-Carry Basis (F* - S)",
                line=dict(color="#AB63FA", width=1.3, dash="dot"),
            ),
            secondary_y=False,
        )
        fig_basis.add_trace(
            go.Scatter(
                x=sync_df.index,
                y=sync_df["r_sofr_cont"] * 100.0,
                mode="lines",
                name="SOFR Continuous Rate (%)",
                line=dict(color="#FFA15A", width=1.5),
            ),
            secondary_y=True,
        )
        fig_basis.update_yaxes(
            title_text="Basis (S&P 500 Index Points)", secondary_y=False
        )
        fig_basis.update_yaxes(title_text="SOFR Annualized Rate (%)", secondary_y=True)
        fig_basis.update_layout(
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=40, r=40, t=40, b=30),
        )
        st.plotly_chart(fig_basis, width="stretch")

    # === TAB 2: Implied Equity Repo & Macro Funding Regimes ===
    with tab2:
        col_a, col_b = st.columns([3, 2])
        with col_a:
            st.subheader("ES Implied Equity Repo Rate vs. SOFR & 3M Treasury Yield")
            repo_df = sync_df.dropna(subset=["implied_repo_cont"])
            fig_repo = go.Figure()
            fig_repo.add_trace(
                go.Scatter(
                    x=repo_df.index,
                    y=repo_df["implied_repo_cont"].rolling(5, min_periods=1).mean()
                    * 100.0,
                    mode="lines",
                    name="ES Implied Repo Rate (5D MA, %)",
                    line=dict(color="#636EFA", width=1.8),
                )
            )
            fig_repo.add_trace(
                go.Scatter(
                    x=repo_df.index,
                    y=repo_df["r_sofr_cont"] * 100.0,
                    mode="lines",
                    name="SOFR (%)",
                    line=dict(color="#EF553B", width=1.8),
                )
            )
            fig_repo.add_trace(
                go.Scatter(
                    x=repo_df.index,
                    y=repo_df["r_tbill_cont"] * 100.0,
                    mode="lines",
                    name="3M T-Bill (DGS3MO, %)",
                    line=dict(color="#00CC96", width=1.5, dash="dash"),
                )
            )
            fig_repo.update_layout(
                height=380,
                yaxis_title="Annualized Rate (%)",
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0
                ),
                margin=dict(l=40, r=20, t=40, b=30),
            )
            st.plotly_chart(fig_repo, width="stretch")

        with col_b:
            st.subheader("Annual Regime Summary")
            ann_tbl = summarize_pricing_by_year(priced_df)
            display_tbl = ann_tbl[
                [
                    "mean_spot",
                    "mean_basis_pts",
                    "sofr_pct",
                    "implied_repo_pct",
                    "spread_vs_sofr_bps",
                    "pct_inside_no_arb_band",
                ]
            ].rename(
                columns={
                    "mean_spot": "Spot",
                    "mean_basis_pts": "Basis (pts)",
                    "sofr_pct": "SOFR (%)",
                    "implied_repo_pct": "Impl. Repo (%)",
                    "spread_vs_sofr_bps": "Spread (bps)",
                    "pct_inside_no_arb_band": "In-Band (%)",
                }
            )
            st.dataframe(display_tbl.round(2), width="stretch")
            st.info(
                "Spreads include term and dividend estimation effects. These data do not identify dealer demand."
            )

        st.subheader(
            "Implied Equity Financing Spread (Implied Repo − SOFR) vs. VIX Regime"
        )
        fig_sp = make_subplots(specs=[[{"secondary_y": True}]])
        fig_sp.add_trace(
            go.Scatter(
                x=repo_df.index,
                y=repo_df["financing_spread_sofr_bps"]
                .rolling(10, min_periods=1)
                .mean(),
                mode="lines",
                name="10D Rolling Implied Financing Spread vs. SOFR (bps)",
                line=dict(color="#636EFA", width=2.0),
            ),
            secondary_y=False,
        )
        fig_sp.add_trace(
            go.Scatter(
                x=repo_df.index,
                y=repo_df["vix_close"],
                mode="lines",
                name="CBOE VIX Index",
                line=dict(color="rgba(239, 85, 59, 0.5)", width=1.3),
            ),
            secondary_y=True,
        )
        fig_sp.add_hline(y=0.0, line_dash="dot", line_color="gray")
        fig_sp.update_yaxes(
            title_text="Implied Spread over SOFR (bps)", secondary_y=False
        )
        fig_sp.update_yaxes(title_text="VIX", secondary_y=True)
        fig_sp.update_layout(
            height=350,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=40, r=40, t=40, b=30),
        )
        st.plotly_chart(fig_sp, width="stretch")

    # === TAB 3: Strategy Backtest & Position Tear-Sheet ===
    with tab3:
        st.subheader(
            f"Cumulative Excess Return Curve — {strategy_mode} "
            f"(Lag={execution_lag_days}D, Cost={one_way_cost_bps:.2f} bps, {notional_leverage:.0f}x Notional)"
        )
        held_contracts = bt_display["contracts"].shift(1, fill_value=0.0)
        fig_bt = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.52, 0.24, 0.24],
            subplot_titles=(
                "Cumulative Excess Equity (1.00 = Initial Capital)",
                "Underwater Drawdown (%)",
                "Held ES Futures Contracts ($10M Base Sizing; <0 Short ES / >0 Long ES)",
            ),
        )
        fig_bt.add_trace(
            go.Scatter(
                x=bt_display.index,
                y=bt_display["gross_equity"],
                mode="lines",
                name="Gross Excess Equity (Pre-Transaction Cost)",
                line=dict(color="#AB63FA", width=1.6, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig_bt.add_trace(
            go.Scatter(
                x=bt_display.index,
                y=bt_display["net_equity"],
                mode="lines",
                name="Net Excess Equity (After Costs & Financing Spreads)",
                line=dict(color="#00CC96", width=2.2),
            ),
            row=1,
            col=1,
        )
        fig_bt.add_trace(
            go.Scatter(
                x=bt_display.index,
                y=bt_display["drawdown"] * 100.0,
                mode="lines",
                fill="tozeroy",
                name="Net Drawdown (%)",
                line=dict(color="#EF553B", width=1.4),
            ),
            row=2,
            col=1,
        )
        fig_bt.add_trace(
            go.Scatter(
                x=bt_display.index,
                y=held_contracts,
                mode="lines",
                line=dict(color="#636EFA", width=1.3, shape="hv"),
                name="Held ES Contracts",
            ),
            row=3,
            col=1,
        )
        fig_bt.update_layout(
            height=620,
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
            margin=dict(l=40, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_bt, width="stretch")

        left_m, right_m = st.columns(2)
        with left_m:
            st.markdown("#### Performance Tear-Sheet")
            metrics_df = pd.DataFrame(
                [
                    (
                        "Gross Annualized Excess Return",
                        f"{perf['gross_ann_return_pct']:+.2f}%",
                    ),
                    (
                        "Net Annualized Excess Return",
                        f"{perf['net_ann_return_pct']:+.2f}%",
                    ),
                    ("Annualized Volatility", f"{perf['ann_volatility_pct']:.2f}%"),
                    ("Gross Sharpe Ratio", f"{perf['gross_sharpe']:.2f}"),
                    ("Net Sharpe Ratio", f"{perf['net_sharpe']:.2f}"),
                    (
                        "95% Block-Bootstrap Sharpe CI",
                        f"[{inf['sharpe_low']:+.2f}, {inf['sharpe_high']:+.2f}]",
                    ),
                    ("Newey-West HAC Mean t-Stat", f"{inf['hac_t']:+.2f}"),
                    (
                        "Ex-Post S&P 500 Beta (95% HAC CI)",
                        f"{inf['beta']:+.4f} [{inf['beta_low']:+.4f}, {inf['beta_high']:+.4f}]",
                    ),
                    ("Sortino Ratio", f"{perf['sortino_ratio']:.2f}"),
                    ("Maximum Drawdown", f"{perf['max_drawdown_pct']:.2f}%"),
                    ("Calmar Ratio", f"{perf['calmar_ratio']:.2f}"),
                    ("Completed Round-Trip Trades", f"{int(perf['num_trades'])}"),
                    ("Trade Win Rate", f"{perf['win_rate_pct']:.1f}%"),
                    (
                        "Average Holding Horizon",
                        f"{perf['avg_holding_days']:.1f} trading days",
                    ),
                    ("Time in Market", f"{perf['time_in_market_pct']:.1f}%"),
                    (
                        "Cumulative Transaction Cost Drag",
                        f"{perf['total_cost_drag_bps']:.1f} bps",
                    ),
                ],
                columns=["Metric", "Value"],
            )
            st.dataframe(metrics_df, hide_index=True, width="stretch")

        with right_m:
            st.markdown("#### Assumptions")
            st.write(
                "SOQ and early closes excluded. Positions are flat by T−2. Prior observations proxy available funding. SPY uses ex-date distributions. The index leg uses estimated dividends. Daily quotes cannot verify synchronized fills."
            )
            st.write(
                "Z-score exits on crossing the directional threshold, including overshoots. Costs split equally between legs. Display leverage scales returns only."
            )
    # === TAB 4: Execution-Lag & Cost Sensitivity ===
    with tab4:
        st.subheader("Rebalancing comparison at 1×")
        st.caption(
            f"Same signals and fills for each policy. Threshold triggers above {threshold_pct}% drift in ES reference notional. Resizing counts days when either quantity changes during a position."
        )
        comparisons = []
        for policy in REBALANCE_MODES:
            simulation = (
                bt_df
                if policy == rebalance_mode
                else run_backtest(priced_df, replace(bt_cfg, rebalance_mode=policy))
            )
            summary = compute_performance_summary(simulation)
            comparisons.append(
                {
                    "Policy": policy,
                    "Trades": int(summary["num_trades"]),
                    "Resize days": summary["resize_days"],
                    "Resize cost (bp)": summary["resize_cost_bps"],
                    "Total cost (bp)": summary["total_cost_drag_bps"],
                    "Annual net (%)": summary["net_ann_return_pct"],
                    "Sharpe": summary["net_sharpe"],
                    "Drawdown (%)": summary["max_drawdown_pct"],
                }
            )
        st.dataframe(
            pd.DataFrame(comparisons).round(3), hide_index=True, width="stretch"
        )
        st.subheader(f"Cost and latency sensitivity at 1× ({rebalance_mode})")
        sens_df = run_cost_and_lag_sensitivity(
            priced_df,
            base_config=bt_cfg,
            cost_bps_grid=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0),
            lags=(0, 1),
        )

        fig_sens = go.Figure()
        for lag_val, label, color in [
            (0, "0-Day Lag (Diagnostic Only)", "#00CC96"),
            (1, "1-Day Lag (Next-Session Close)", "#EF553B"),
        ]:
            sub = sens_df[sens_df["execution_lag_days"] == lag_val]
            fig_sens.add_trace(
                go.Scatter(
                    x=sub["one_way_cost_bps"],
                    y=sub["net_sharpe"],
                    mode="lines+markers",
                    name=label,
                    line=dict(color=color, width=2.5),
                    marker=dict(size=8),
                )
            )
        fig_sens.add_hline(y=0.0, line_dash="dash", line_color="gray")
        fig_sens.update_layout(
            height=400,
            xaxis_title="One-Way Transaction Cost + Slippage (bps of Notional)",
            yaxis_title="Net Annualized Sharpe Ratio",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=40, r=20, t=40, b=30),
        )
        st.plotly_chart(fig_sens, width="stretch")

        st.dataframe(
            sens_df.rename(
                columns={
                    "execution_lag_days": "Execution Lag (Days)",
                    "one_way_cost_bps": "One-Way Cost (bps)",
                    "num_trades": "Trades",
                    "net_ann_return_pct": "Unlevered Net Ann. Return (%)",
                    "ann_volatility_pct": "Unlevered Ann. Vol (%)",
                    "net_sharpe": "Net Sharpe",
                    "max_drawdown_pct": "Unlevered Max DD (%)",
                }
            ).round(2),
            hide_index=True,
            width="stretch",
        )


if __name__ == "__main__":
    main()
