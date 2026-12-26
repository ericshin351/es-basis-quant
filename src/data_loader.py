"""
Automated Market & Interest Rate Data Pipeline for ES Basis Quant.

Key calendar and timing conventions enforced:
1. Official NYSE session calendar (`exchange_calendars` `XNYS`) proxies equity index
   settlement sessions and early-close half-days (e.g., post-Thanksgiving, Christmas Eve).
   Missing vendor quotes are validated against `XNYS` sessions and never misclassified
   as exchange holidays.
2. Holiday-adjusted CME quarterly settlement dates: E-mini S&P 500 futures settle at
   9:30 a.m. ET on the 3rd Friday of Mar/Jun/Sep/Dec, or on the preceding `XNYS` session
   if the 3rd Friday is an exchange holiday (e.g., Juneteenth 2026-06-19 -> 2026-06-18).
3. Asynchronous SOQ settlement flagging (`is_soq_settlement`): Continuous `ES=F` records
   the 9:30 a.m. ET Special Opening Quotation (SOQ) on settlement days while `^GSPC`
   records the 4:00 p.m. ET close 6.5 hours later.
4. Publication-lagged interest rates (`add_rates`): Approximates New York Fed next-business-day
   reference rate availability by selecting the observation strictly prior to the latest
   available rate date on or before each equity session, rejecting stale (>7 day) inputs.
5. Trailing dividend yield (`add_spy`): Computes continuous yield from trailing 365-day
   realized `SPY` cash distributions divided by `SPY` close plus `SPY`'s 9.45 bps expense ratio.
"""

from __future__ import annotations

import calendar
from io import BytesIO
from pathlib import Path
from typing import List, Optional

import exchange_calendars as xc
import numpy as np
import pandas as pd
import requests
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
    month_cal = calendar.monthcalendar(year, month)
    fridays = [week[calendar.FRIDAY] for week in month_cal if week[calendar.FRIDAY] != 0]
    return pd.Timestamp(year=year, month=month, day=fridays[2])


def get_nominal_cme_expirations(start_year: int, end_year: int) -> List[pd.Timestamp]:
    """Generate nominal CME quarterly 3rd-Friday dates across [start_year, end_year + 1]."""
    expirations: List[pd.Timestamp] = []
    for year in range(start_year, end_year + 2):
        for month in QUARTERLY_MONTHS:
            expirations.append(third_friday(year, month))
    return sorted(expirations)


def resolve_cme_settlement_dates(
    nominal_expirations: List[pd.Timestamp],
    trading_dates: Optional[pd.DatetimeIndex] = None,
) -> List[pd.Timestamp]:
    """
    Map each nominal 3rd-Friday expiration to the official `XNYS` session on or immediately
    preceding that date. Missing vendor quotes are never treated as exchange holidays.
    """
    nyse_cal = xc.get_calendar("XNYS")
    return [
        nyse_cal.date_to_session(exp_day, direction="previous")
        for exp_day in nominal_expirations
    ]


def format_contract_code(expiry: pd.Timestamp) -> str:
    """Format a CME quarterly settlement Timestamp into ticker code like 'ESH24' or 'ESZ26'."""
    month_code = MONTH_CODES[expiry.month]
    year_suffix = f"{expiry.year % 100:02d}"
    return f"ES{month_code}{year_suffix}"


def fetch_fred_series(series_id: str, start_date: str, end_date: str) -> pd.Series:
    """
    Download a daily interest rate series from FRED's public CSV endpoint.
    Converts percentage points (e.g., 5.33) into decimal rates (0.0533).
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    raw_csv = pd.read_csv(BytesIO(response.content))
    date_col, val_col = raw_csv.columns[0], raw_csv.columns[1]
    raw_csv[date_col] = pd.to_datetime(raw_csv[date_col])
    raw_csv[val_col] = pd.to_numeric(raw_csv[val_col], errors="coerce") / 100.0
    rate_series = raw_csv.set_index(date_col)[val_col].sort_index()
    buffer_start = (pd.Timestamp(start_date) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    return rate_series.loc[buffer_start:end_date]


def _extract_field(df: pd.DataFrame, field: str, ticker: str) -> Optional[pd.Series]:
    """Safely extract a single OHLCV column from a single-level or MultiIndex yfinance DataFrame."""
    if isinstance(df.columns, pd.MultiIndex):
        if field not in df.columns.get_level_values(0):
            return None
        sub = df[field]
        extracted = sub[ticker] if ticker in sub.columns else sub.iloc[:, 0]
    else:
        if field not in df.columns:
            return None
        extracted = df[field]

    extracted = extracted.copy()
    extracted.index = pd.to_datetime(extracted.index).tz_localize(None).normalize()
    return extracted.sort_index()


def add_rates(df: pd.DataFrame, rate_series: pd.Series, rate_name: str) -> None:
    """
    Align publication-lagged benchmark rates onto equity sessions without backfilling.

    Because reference rates such as SOFR are published on the following business morning
    (New York Fed T+1 convention), we select the observation strictly preceding the latest
    non-missing rate date on or before each equity session (`searchsorted(..., side='right') - 2`),
    and reject missing or stale (>7 calendar days old) inputs.
    """
    clean_obs = rate_series.dropna().sort_index()
    if clean_obs.index.has_duplicates:
        raise ValueError(f"Duplicate rate timestamp in {rate_name}")

    available_idx = clean_obs.index.searchsorted(df.index, side="right") - 2
    if (available_idx < 0).any():
        raise ValueError(f"Missing prior {rate_name} rate observation before sample start")

    value_dates = clean_obs.index[available_idx]
    if ((df.index - value_dates).days > 7).any():
        raise ValueError(f"Stale {rate_name} rate observation (>7 calendar days)")

    df[f"{rate_name}_value_date"] = value_dates
    df[f"r_{rate_name}_raw"] = clean_obs.iloc[available_idx].to_numpy()
    raw_rate = df[f"r_{rate_name}_raw"]

    # Convert to continuous compounding:
    # - SOFR: overnight ACT/360 money-market convention -> 365 * ln(1 + r / 360)
    # - 3M Treasury (DGS3MO): quarterly compounding proxy -> 4 * ln(1 + r / 4)
    df[f"r_{rate_name}_cont"] = (
        365.0 * np.log1p(raw_rate / 360.0)
        if rate_name == "sofr"
        else 4.0 * np.log1p(raw_rate / 4.0)
    )


def add_spy(df: pd.DataFrame, spy_history: pd.DataFrame) -> None:
    """
    Attach unadjusted `SPY` closes, ex-date cash distributions, and trailing 365-day
    continuous dividend yield proxy (`ln(1 + D_365 / P_SPY + 0.000945)`).
    """
    hist = spy_history.copy()
    hist.index = pd.to_datetime(hist.index).tz_localize(None).normalize()
    if hist.index.has_duplicates or not hist.index.is_monotonic_increasing:
        raise ValueError("Invalid or duplicate SPY history dates")

    expected_sessions = xc.get_calendar("XNYS").sessions_in_range(
        df.index.min() - pd.Timedelta(days=365), df.index.max()
    )
    if hist.reindex(expected_sessions)[["Close", "Dividends"]].isna().any().any():
        raise ValueError("Incomplete SPY price or dividend history across XNYS sessions")

    df["spy_close"] = hist["Close"]
    df["spy_dividend"] = hist["Dividends"]
    trailing_365d_div = hist["Dividends"].rolling("365D").sum()
    df["div_yield_cont"] = np.log1p(trailing_365d_div / hist["Close"] + SPY_EXPENSE_RATIO)


def validate(df: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp) -> None:
    """Verify exact session coverage, strictly positive prices, and 1-to-7 day rate freshness."""
    expected_sessions = xc.get_calendar("XNYS").sessions_in_range(start, end)
    if df.empty or not df.index.equals(expected_sessions):
        diff = expected_sessions.symmetric_difference(df.index)
        raise ValueError(f"Missing or unexpected XNYS sessions: {diff}")

    price_cols = df[["spot_close", "futures_close", "spy_close"]]
    if not np.isfinite(price_cols).all().all() or (price_cols <= 0).any().any():
        raise ValueError("Non-finite or non-positive price detected")

    for col_name in ["div_yield_cont", "spy_dividend", "r_sofr_cont", "r_tbill_cont"]:
        if not np.isfinite(df[col_name]).all():
            raise ValueError(f"Missing or non-finite values in {col_name}")

    for rate_key in ["sofr", "tbill"]:
        age_days = (df.index - df[f"{rate_key}_value_date"]).dt.days
        if not age_days.between(1, 7).all():
            raise ValueError(f"Invalid {rate_key} publication lag outside [1, 7] days")


def assign_cme_contract_schedule(
    df: pd.DataFrame,
    nominal_expirations: Optional[List[pd.Timestamp]] = None,
    cme_roll_lead_trading_days: int = 5,
) -> pd.DataFrame:
    """
    Assign quarterly CME E-mini S&P 500 contract metadata using the official `XNYS`
    session calendar (independent of where the sample slice terminates).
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
    for idx, current_dt in enumerate(dates):
        while settlements[exp_idx] < current_dt:
            exp_idx += 1

        active_exp = settlements[exp_idx]
        active_expiries.append(active_exp)
        contract_codes.append(format_contract_code(active_exp))
        is_soq.append(current_dt == active_exp)
        is_roll.append(idx > 0 and exp_idx != prev_exp_idx)
        prev_exp_idx = exp_idx

    out["active_expiry"] = active_expiries
    out["contract_code"] = contract_codes
    out["days_to_expiry"] = (out["active_expiry"] - dates).dt.days
    out["time_to_maturity"] = out["days_to_expiry"] / 365.0
    out["is_soq_settlement"] = is_soq
    out["is_roll_date"] = is_roll

    nyse_cal = xc.get_calendar("XNYS")
    out["early_close"] = dates.isin(nyse_cal.early_closes)
    out["trading_days_to_expiry"] = nyse_cal.sessions.searchsorted(
        out["active_expiry"]
    ) - nyse_cal.sessions.searchsorted(dates)
    out["in_roll_window"] = out["trading_days_to_expiry"] <= cme_roll_lead_trading_days

    return out


def build_dataset(
    start_date: str = "2022-01-01",
    end_date: str | None = None,
    save_files: bool = True,
) -> pd.DataFrame:
    """
    Download, align, validate, and enrich the daily ES basis dataset.
    Saves raw snapshots to `data/raw/` and atomic processed output to `data/processed/es_basis_daily.csv`.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    auto_end = end_date is None
    if auto_end:
        end_date = (
            (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=1))
            .date()
            .isoformat()
        )
    yf_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    spot_raw = yf.download("^GSPC", start=start_date, end=yf_end, progress=False, auto_adjust=False)
    fut_raw = yf.download("ES=F", start=start_date, end=yf_end, progress=False, auto_adjust=False)
    spy_raw = yf.Ticker("SPY").history(
        start=(pd.Timestamp(start_date) - pd.Timedelta(days=400)).date().isoformat(),
        end=yf_end,
        auto_adjust=False,
        actions=True,
    )
    vix_raw = yf.download("^VIX", start=start_date, end=yf_end, progress=False, auto_adjust=False)

    if spot_raw.empty or fut_raw.empty:
        raise RuntimeError("Yahoo Finance returned empty data for ^GSPC or ES=F.")

    spot_open = _extract_field(spot_raw, "Open", "^GSPC")
    spot_close = _extract_field(spot_raw, "Close", "^GSPC")
    fut_close = _extract_field(fut_raw, "Close", "ES=F")
    fut_vol = _extract_field(fut_raw, "Volume", "ES=F")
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
    # When auto-refreshing near midnight ET before vendors finalize yesterday's bar,
    # step back at most one XNYS session while keeping interior session validation strict.
    if auto_end and len(common_dates) > 0:
        nyse_sessions = xc.get_calendar("XNYS").sessions_in_range(start_date, end_date)
        if len(nyse_sessions) > 0 and nyse_sessions[-1] not in common_dates:
            end_date = nyse_sessions[-2].date().isoformat() if len(nyse_sessions) > 1 else end_date
            common_dates = common_dates[common_dates <= pd.Timestamp(end_date)]

    dataset = pd.DataFrame(index=common_dates)
    dataset.index.name = "date"
    dataset["spot_open"] = spot_open.reindex(common_dates) if spot_open is not None else np.nan
    dataset["spot_close"] = spot_close.reindex(common_dates)
    dataset["futures_close"] = fut_close.reindex(common_dates)
    dataset["futures_volume"] = fut_vol.reindex(common_dates) if fut_vol is not None else np.nan
    dataset["vix_close"] = vix_close.reindex(common_dates) if vix_close is not None else np.nan

    add_spy(dataset, spy_raw)
    add_rates(dataset, dgs3mo, "tbill")
    add_rates(dataset, sofr, "sofr")
    validate(dataset, start_date, end_date)

    dataset = assign_cme_contract_schedule(dataset)

    dataset["basis_points_raw"] = dataset["futures_close"] - dataset["spot_close"]
    dataset["basis_points"] = dataset["basis_points_raw"].mask(dataset["is_soq_settlement"], np.nan)
    dataset["basis_pct"] = dataset["basis_points"] / dataset["spot_close"]

    dataset["spot_log_ret"] = np.log(dataset["spot_close"] / dataset["spot_close"].shift(1))
    raw_fut_ret = np.log(dataset["futures_close"] / dataset["futures_close"].shift(1))
    dataset["futures_log_ret_raw"] = raw_fut_ret
    dataset["futures_log_ret_clean"] = raw_fut_ret.mask(
        dataset["is_soq_settlement"] | dataset["is_roll_date"], np.nan
    )

    if save_files:
        target_path = PROCESSED_DATA_DIR / "es_basis_daily.csv"
        tmp_path = target_path.with_suffix(".tmp")
        dataset.to_csv(tmp_path)
        tmp_path.replace(target_path)

    return dataset


def load_processed_dataset(auto_build: bool = True) -> pd.DataFrame:
    """Load and validate `data/processed/es_basis_daily.csv`, building it first if missing."""
    csv_path = PROCESSED_DATA_DIR / "es_basis_daily.csv"
    if not csv_path.exists():
        if not auto_build:
            raise FileNotFoundError(f"Processed dataset not found at {csv_path}")
        return build_dataset()

    loaded_df = pd.read_csv(
        csv_path,
        parse_dates=["date", "active_expiry", "sofr_value_date", "tbill_value_date"],
        index_col="date",
    )
    validate(loaded_df, loaded_df.index.min(), loaded_df.index.max())
    return assign_cme_contract_schedule(loaded_df)


if __name__ == "__main__":
    built_df = build_dataset()
    non_soq = built_df[~built_df["is_soq_settlement"]]
    soq_days = built_df[built_df["is_soq_settlement"]]
    roll_days = built_df[built_df["is_roll_date"]]
    print(
        f"Dataset built: {len(built_df)} total trading days "
        f"({built_df.index.min().date()} -> {built_df.index.max().date()})"
    )
    print(
        f"Non-SOQ observations: {len(non_soq)} | "
        f"9:30am SOQ settlement days flagged: {len(soq_days)} | "
        f"New-contract roll-in days flagged: {len(roll_days)}"
    )
    print(
        "Non-SOQ basis summary (pts): "
        f"mean={non_soq['basis_points'].mean():.2f}, "
        f"std={non_soq['basis_points'].std():.2f}, "
        f"min={non_soq['basis_points'].min():.2f}, "
        f"max={non_soq['basis_points'].max():.2f}"
    )
