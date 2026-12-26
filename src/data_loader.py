"""
Automated Market & Interest Rate Data Pipeline for ES Basis Quant.

Microstructure details handled explicitly:
1. Holiday-adjusted CME quarterly settlement dates: E-mini S&P 500 futures settle at
   9:30 a.m. ET on the 3rd Friday of Mar/Jun/Sep/Dec, OR on the preceding business day
   if the 3rd Friday is an NYSE/CME market holiday (e.g., Juneteenth on 2026-06-19 ->
   settled Thursday 2026-06-18; or Good Friday in March).
2. Asynchronous SOQ settlement trap prevention: On final settlement day (`is_soq_settlement`),
   continuous `ES=F` records the 9:30 a.m. ET Special Opening Quotation (SOQ) final settlement
   price (identifiable by sub-0.25-tick decimals), whereas `^GSPC` `spot_close` records the
   4:00 p.m. ET close 6.5 hours later. Flagging `is_soq_settlement` eliminates false
   intraday look-ahead "arbitrage" spikes.
3. Roll transition return masking: The first trading day after settlement (`is_roll_date`)
   switches `ES=F` to the deferred quarterly contract (~90 days to expiry). Both the SOQ
   day and the roll-in day are masked in `futures_log_ret_clean`.
4. Strictly causal inputs: Trailing 365-calendar-day realized SPY cash dividends + SPY
   expense ratio (9.45 bps) for S&P 500 dividend yield, and forward-filled FRED `DGS3MO`
   and `SOFR` continuous rates across bond-market holidays.
"""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

QUARTERLY_MONTHS = (3, 6, 9, 12)
MONTH_CODES = {3: "H", 6: "M", 9: "U", 12: "Z"}

# SPDR S&P 500 ETF Trust (SPY) annual gross expense ratio (~9.45 bps).
SPY_EXPENSE_RATIO = 0.000945


def third_friday(year: int, month: int) -> pd.Timestamp:
    """Return the nominal 3rd Friday of a given (year, month) as a normalized Timestamp."""
    cal = calendar.monthcalendar(year, month)
    fridays = [week[calendar.FRIDAY] for week in cal if week[calendar.FRIDAY] != 0]
    return pd.Timestamp(year=year, month=month, day=fridays[2])


def get_nominal_cme_expirations(start_year: int, end_year: int) -> List[pd.Timestamp]:
    """Generate nominal CME quarterly 3rd-Friday dates across [start_year, end_year + 1]."""
    expirations: List[pd.Timestamp] = []
    for yr in range(start_year, end_year + 2):
        for mo in QUARTERLY_MONTHS:
            expirations.append(third_friday(yr, mo))
    return sorted(expirations)


def resolve_cme_settlement_dates(
    nominal_expirations: List[pd.Timestamp],
    trading_dates: pd.DatetimeIndex,
) -> List[pd.Timestamp]:
    """
    Adjust nominal 3rd-Friday expiration dates for US market holidays (e.g., Juneteenth
    2026-06-19 -> Thursday 2026-06-18, or Good Friday). For dates within the observed
    `trading_dates` span, if the 3rd Friday is a market holiday, CME final settlement
    occurs on the immediately preceding trading day.
    """
    if len(trading_dates) == 0:
        return nominal_expirations

    first_dt = trading_dates.min()
    last_dt = trading_dates.max()
    trading_set = set(trading_dates)

    resolved: List[pd.Timestamp] = []
    for exp in nominal_expirations:
        if first_dt <= exp <= last_dt and exp not in trading_set:
            prior_days = trading_dates[trading_dates < exp]
            resolved.append(prior_days[-1] if len(prior_days) > 0 else exp)
        else:
            resolved.append(exp)
    return sorted(resolved)


def format_contract_code(expiry: pd.Timestamp) -> str:
    """Format a CME quarterly settlement Timestamp into ticker code like 'ESH24' or 'ESZ26'."""
    code = MONTH_CODES[expiry.month]
    yr_suffix = f"{expiry.year % 100:02d}"
    return f"ES{code}{yr_suffix}"


def fetch_fred_series(series_id: str, start_date: str, end_date: str) -> pd.Series:
    """
    Download a daily interest rate series from FRED's public CSV endpoint.
    Converts percentage points (e.g., 5.33) into decimal rates (0.0533).
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url)
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce") / 100.0
    series = df.set_index(date_col)[val_col].sort_index()
    buffer_start = (pd.Timestamp(start_date) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    return series.loc[buffer_start:end_date]


def _extract_field(df: pd.DataFrame, field: str, ticker: str) -> Optional[pd.Series]:
    """Safely extract a single OHLCV column from single-level or MultiIndex yfinance DataFrame."""
    if isinstance(df.columns, pd.MultiIndex):
        if field not in df.columns.get_level_values(0):
            return None
        sub = df[field]
        ser = sub[ticker] if ticker in sub.columns else sub.iloc[:, 0]
    else:
        if field not in df.columns:
            return None
        ser = df[field]

    ser = ser.copy()
    ser.index = pd.to_datetime(ser.index).tz_localize(None).normalize()
    return ser.sort_index()


def compute_causal_dividend_yield(
    trading_dates: pd.DatetimeIndex,
    start_date: str,
    end_date: str,
) -> pd.Series:
    """
    Compute a strictly causal continuous S&P 500 dividend yield using SPY's trailing
    365-calendar-day realized cash distributions divided by SPY close, plus SPY's
    9.45 bps expense ratio, converted to continuous compounding.
    """
    buffer_start = (pd.Timestamp(start_date) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    spy_hist = yf.Ticker("SPY").history(start=buffer_start, end=end_date, auto_adjust=False)
    if spy_hist.empty:
        raise RuntimeError("Failed to download SPY history from Yahoo Finance.")

    spy_hist.index = pd.to_datetime(spy_hist.index).tz_localize(None).normalize()
    spy_close = spy_hist["Close"].sort_index()
    spy_divs = spy_hist["Dividends"].fillna(0.0).sort_index()

    cal_idx = pd.date_range(spy_divs.index.min(), spy_close.index.max(), freq="D")
    daily_divs = spy_divs.reindex(cal_idx, fill_value=0.0)
    trailing_12m_div = daily_divs.rolling(window=365, min_periods=250).sum()

    aligned_div = trailing_12m_div.reindex(spy_close.index).ffill()
    gross_simple_yield = (aligned_div / spy_close) + SPY_EXPENSE_RATIO
    continuous_div_yield = np.log1p(gross_simple_yield)

    return continuous_div_yield.reindex(trading_dates).ffill().bfill()


def assign_cme_contract_schedule(
    df: pd.DataFrame,
    nominal_expirations: Optional[List[pd.Timestamp]] = None,
    cme_roll_lead_trading_days: int = 5,
) -> pd.DataFrame:
    """
    Assign active CME quarterly contract codes, holiday-adjusted settlement dates,
    SOQ settlement flags, continuous-series roll flags, and institutional roll-window flags.

    Columns added:
    - `active_expiry`: Holiday-adjusted final settlement date of the contract quoted by `ES=F`.
    - `contract_code`: CME contract ticker (e.g., `ESH24`, `ESM24`, `ESU24`, `ESZ24`).
    - `days_to_expiry`: Calendar days remaining until `active_expiry` (0 on SOQ settlement day).
    - `time_to_maturity`: `days_to_expiry / 365.0`.
    - `is_soq_settlement`: True on quarterly final settlement day (where `ES=F` is 9:30 a.m. SOQ
      and `spot_close` is 4:00 p.m. close — must be excluded from synchronous 4:00 p.m. signals).
    - `is_roll_date`: True on the first trading day `ES=F` switches to the newly front contract.
    - `in_roll_window`: True within the last `cme_roll_lead_trading_days` up through settlement
      (standard institutional CME Equity Index Roll Week).
    """
    out = df.copy()
    dates = pd.DatetimeIndex(out.index)

    if nominal_expirations is None:
        nominal_expirations = get_nominal_cme_expirations(dates.min().year, dates.max().year)

    settlements = resolve_cme_settlement_dates(nominal_expirations, dates)

    active_expiries: List[pd.Timestamp] = []
    contract_codes: List[str] = []
    is_soq: List[bool] = []
    is_roll: List[bool] = []

    exp_idx = 0
    while settlements[exp_idx] < dates[0]:
        exp_idx += 1

    prev_exp_idx = exp_idx
    for i, dt in enumerate(dates):
        while settlements[exp_idx] < dt:
            exp_idx += 1

        cur_exp = settlements[exp_idx]
        active_expiries.append(cur_exp)
        contract_codes.append(format_contract_code(cur_exp))
        is_soq.append(dt == cur_exp)
        is_roll.append(i > 0 and exp_idx != prev_exp_idx)
        prev_exp_idx = exp_idx

    out["active_expiry"] = active_expiries
    out["contract_code"] = contract_codes
    out["days_to_expiry"] = (out["active_expiry"] - dates).dt.days
    out["time_to_maturity"] = out["days_to_expiry"] / 365.0
    out["is_soq_settlement"] = is_soq
    out["is_roll_date"] = is_roll

    # Trading days remaining in the current contract cycle (0 on SOQ settlement day)
    out["trading_days_to_expiry"] = out.groupby("contract_code").cumcount(ascending=False)
    out["in_roll_window"] = out["trading_days_to_expiry"] <= cme_roll_lead_trading_days

    return out


def build_dataset(
    start_date: str = "2022-01-01",
    end_date: str = "2026-12-26",
    save_files: bool = True,
) -> pd.DataFrame:
    """
    Download, align, clean, and enrich the complete daily ES basis dataset (2022–2026).
    Saves raw snapshots to `data/raw/` and cleaned dataset to `data/processed/es_basis_daily.csv`.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    yf_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    spot_raw = yf.download("^GSPC", start=start_date, end=yf_end, progress=False, auto_adjust=False)
    fut_raw = yf.download("ES=F", start=start_date, end=yf_end, progress=False, auto_adjust=False)
    spy_raw = yf.download("SPY", start=start_date, end=yf_end, progress=False, auto_adjust=False)
    vix_raw = yf.download("^VIX", start=start_date, end=yf_end, progress=False, auto_adjust=False)

    if spot_raw.empty or fut_raw.empty:
        raise RuntimeError("Yahoo Finance returned empty data for ^GSPC or ES=F.")

    spot_open = _extract_field(spot_raw, "Open", "^GSPC")
    spot_close = _extract_field(spot_raw, "Close", "^GSPC")
    fut_close = _extract_field(fut_raw, "Close", "ES=F")
    fut_vol = _extract_field(fut_raw, "Volume", "ES=F")
    spy_close = _extract_field(spy_raw, "Close", "SPY")
    vix_close = _extract_field(vix_raw, "Close", "^VIX")

    dgs3mo = fetch_fred_series("DGS3MO", start_date=start_date, end_date=end_date)
    sofr = fetch_fred_series("SOFR", start_date=start_date, end_date=end_date)

    if save_files:
        pd.DataFrame({"spot_open": spot_open, "spot_close": spot_close}).to_csv(
            RAW_DATA_DIR / "sp500_spot_raw.csv"
        )
        pd.DataFrame({"futures_close": fut_close, "futures_volume": fut_vol}).to_csv(
            RAW_DATA_DIR / "es_futures_raw.csv"
        )
        dgs3mo.to_csv(RAW_DATA_DIR / "fred_dgs3mo_raw.csv", header=["dgs3mo"])
        sofr.to_csv(RAW_DATA_DIR / "fred_sofr_raw.csv", header=["sofr"])

    common_dates = spot_close.dropna().index.intersection(fut_close.dropna().index).sort_values()
    common_dates = common_dates[
        (common_dates >= pd.Timestamp(start_date)) & (common_dates <= pd.Timestamp(end_date))
    ]

    df = pd.DataFrame(index=common_dates)
    df.index.name = "date"
    df["spot_open"] = spot_open.reindex(common_dates) if spot_open is not None else np.nan
    df["spot_close"] = spot_close.reindex(common_dates)
    df["futures_close"] = fut_close.reindex(common_dates)
    df["futures_volume"] = fut_vol.reindex(common_dates) if fut_vol is not None else np.nan
    df["spy_close"] = spy_close.reindex(common_dates).ffill() if spy_close is not None else np.nan
    df["vix_close"] = vix_close.reindex(common_dates).ffill() if vix_close is not None else np.nan

    # Causal forward-fill across US bond market holidays (SIFMA closed, NYSE/CME open)
    union_rate_idx = common_dates.union(dgs3mo.index).union(sofr.index).sort_values()
    df["r_tbill_raw"] = dgs3mo.reindex(union_rate_idx).ffill().reindex(common_dates)
    df["r_sofr_raw"] = sofr.reindex(union_rate_idx).ffill().reindex(common_dates)

    # Continuous compounding conversions
    df["r_tbill_cont"] = 4.0 * np.log1p(df["r_tbill_raw"] / 4.0)
    df["r_sofr_cont"] = 365.0 * np.log1p(df["r_sofr_raw"] / 360.0)

    df["div_yield_cont"] = compute_causal_dividend_yield(
        trading_dates=common_dates,
        start_date=start_date,
        end_date=end_date,
    )

    # CME Contract Schedule & Holiday-Adjusted SOQ Settlement Flags
    df = assign_cme_contract_schedule(df)

    # Basis metrics (mask synchronous basis on 9:30am SOQ settlement day into a clean series too)
    df["basis_points_raw"] = df["futures_close"] - df["spot_close"]
    df["basis_points"] = df["basis_points_raw"].mask(df["is_soq_settlement"], np.nan)
    df["basis_pct"] = df["basis_points"] / df["spot_close"]

    # Daily log returns (mask both SOQ 9:30am jump and next-day new-contract roll jump)
    df["spot_log_ret"] = np.log(df["spot_close"] / df["spot_close"].shift(1))
    raw_fut_ret = np.log(df["futures_close"] / df["futures_close"].shift(1))
    df["futures_log_ret_raw"] = raw_fut_ret
    df["futures_log_ret_clean"] = raw_fut_ret.mask(
        df["is_soq_settlement"] | df["is_roll_date"], np.nan
    )

    if save_files:
        df.to_csv(PROCESSED_DATA_DIR / "es_basis_daily.csv")

    return df


def load_processed_dataset(auto_build: bool = True) -> pd.DataFrame:
    """Load `data/processed/es_basis_daily.csv`, building it first if missing and `auto_build=True`."""
    csv_path = PROCESSED_DATA_DIR / "es_basis_daily.csv"
    if not csv_path.exists():
        if not auto_build:
            raise FileNotFoundError(f"Processed dataset not found at {csv_path}")
        return build_dataset()

    return pd.read_csv(csv_path, parse_dates=["date", "active_expiry"], index_col="date")


if __name__ == "__main__":
    dataset = build_dataset()
    synchronous = dataset[~dataset["is_soq_settlement"]]
    soq_days = dataset[dataset["is_soq_settlement"]]
    rolls = dataset[dataset["is_roll_date"]]
    print(
        f"Dataset built: {len(dataset)} total trading days "
        f"({dataset.index.min().date()} -> {dataset.index.max().date()})"
    )
    print(
        f"Synchronous 4:00pm observations: {len(synchronous)} | "
        f"9:30am SOQ settlement days flagged: {len(soq_days)} | "
        f"New-contract roll-in days flagged: {len(rolls)}"
    )
    print(
        "Clean synchronous basis summary (pts): "
        f"mean={synchronous['basis_points'].mean():.2f}, "
        f"std={synchronous['basis_points'].std():.2f}, "
        f"min={synchronous['basis_points'].min():.2f}, "
        f"max={synchronous['basis_points'].max():.2f}"
    )
