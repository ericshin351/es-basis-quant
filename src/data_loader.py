"""Build the aligned daily snapshot for the pricing and execution models.

XNYS sessions proxy the US equity settlement calendar. Compute expiry from
that calendar independently of missing quotes and the sample end. Retain rate
value dates so the conservative publication lag can be audited. Keep SPY cash
distributions separate from the trailing dividend estimate used in pricing.
"""

from __future__ import annotations

import calendar
from io import BytesIO
import requests
import exchange_calendars as xc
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
    """Missing quotes are never treated as exchange holidays."""
    cal = xc.get_calendar("XNYS")
    return [
        cal.date_to_session(day, direction="previous") for day in nominal_expirations
    ]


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
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    df = pd.read_csv(BytesIO(response.content))
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce") / 100.0
    series = df.set_index(date_col)[val_col].sort_index()
    buffer_start = (pd.Timestamp(start_date) - pd.Timedelta(days=15)).strftime(
        "%Y-%m-%d"
    )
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


def add_rates(df, series, name):
    """Use strictly earlier observations for pricing. Never backfill."""
    obs = series.dropna().sort_index()
    if obs.index.has_duplicates:
        raise ValueError("Duplicate rate date")
    # Wait for the next rate business date, even on equity-only sessions.
    # If the feed ends before the calendar is known, retain the older observation.
    available = obs.index.searchsorted(df.index, side="right") - 2
    if (available < 0).any():
        raise ValueError("Missing prior rate")
    dates = obs.index[available]
    if ((df.index - dates).days > 7).any():
        raise ValueError(f"Stale {name} rates")
    df[name + "_value_date"] = dates
    df["r_" + name + "_raw"] = obs.iloc[available].to_numpy()
    r = df["r_" + name + "_raw"]
    df["r_" + name + "_cont"] = (
        365 * np.log1p(r / 360) if name == "sofr" else 4 * np.log1p(r / 4)
    )


def add_spy(df, hist):
    hist = hist.copy()
    hist.index = pd.to_datetime(hist.index).tz_localize(None).normalize()
    if hist.index.has_duplicates or not hist.index.is_monotonic_increasing:
        raise ValueError("Invalid SPY dates")
    sessions = xc.get_calendar("XNYS").sessions_in_range(
        df.index.min() - pd.Timedelta(days=365), df.index.max()
    )
    if hist.reindex(sessions)[["Close", "Dividends"]].isna().any().any():
        raise ValueError("Incomplete SPY history")
    df["spy_close"] = hist.Close
    df["spy_dividend"] = hist.Dividends
    trailing = hist.Dividends.rolling("365D").sum()
    df["div_yield_cont"] = np.log1p(trailing / hist.Close + SPY_EXPENSE_RATIO)


def validate(df, start, end):
    sessions = xc.get_calendar("XNYS").sessions_in_range(start, end)
    if df.empty or not df.index.equals(sessions):
        raise ValueError(
            f"Missing or unexpected sessions: {sessions.symmetric_difference(df.index)}"
        )
    prices = df[["spot_close", "futures_close", "spy_close"]]
    if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError("Invalid price")
    for field in ["div_yield_cont", "spy_dividend", "r_sofr_cont", "r_tbill_cont"]:
        if not np.isfinite(df[field]).all():
            raise ValueError(f"Missing {field}")
    for key in ["sofr", "tbill"]:
        age = (df.index - df[key + "_value_date"]).dt.days
        if not age.between(1, 7).all():
            raise ValueError(f"Invalid {key} timing")


def assign_cme_contract_schedule(
    df: pd.DataFrame,
    nominal_expirations: Optional[List[pd.Timestamp]] = None,
    cme_roll_lead_trading_days: int = 5,
) -> pd.DataFrame:
    """Quarterly ES schedule using the equity calendar, independent of sample end."""
    out = df.copy()
    dates = pd.DatetimeIndex(out.index)

    if nominal_expirations is None:
        nominal_expirations = get_nominal_cme_expirations(
            dates.min().year, dates.max().year
        )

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

    cal = xc.get_calendar("XNYS")
    out["early_close"] = dates.isin(cal.early_closes)
    # Trading days remaining in the current contract cycle (0 on SOQ settlement day)
    out["trading_days_to_expiry"] = cal.sessions.searchsorted(
        out.active_expiry
    ) - cal.sessions.searchsorted(dates)
    out["in_roll_window"] = out["trading_days_to_expiry"] <= cme_roll_lead_trading_days

    return out


def build_dataset(
    start_date: str = "2022-01-01",
    end_date: str | None = None,
    save_files: bool = True,
) -> pd.DataFrame:
    """
    Download, align, clean, and enrich the complete daily ES basis dataset (2022–2026).
    Saves raw snapshots to `data/raw/` and cleaned dataset to `data/processed/es_basis_daily.csv`.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if end_date is None:
        end_date = (
            (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=1))
            .date()
            .isoformat()
        )
    yf_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    spot_raw = yf.download(
        "^GSPC", start=start_date, end=yf_end, progress=False, auto_adjust=False
    )
    fut_raw = yf.download(
        "ES=F", start=start_date, end=yf_end, progress=False, auto_adjust=False
    )
    spy_raw = yf.Ticker("SPY").history(
        start=(pd.Timestamp(start_date) - pd.Timedelta(days=400)).date().isoformat(),
        end=yf_end,
        auto_adjust=False,
        actions=True,
    )
    vix_raw = yf.download(
        "^VIX", start=start_date, end=yf_end, progress=False, auto_adjust=False
    )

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

    common_dates = (
        spot_close.dropna().index.intersection(fut_close.dropna().index).sort_values()
    )
    common_dates = common_dates[
        (common_dates >= pd.Timestamp(start_date))
        & (common_dates <= pd.Timestamp(end_date))
    ]

    df = pd.DataFrame(index=common_dates)
    df.index.name = "date"
    df["spot_open"] = (
        spot_open.reindex(common_dates) if spot_open is not None else np.nan
    )
    df["spot_close"] = spot_close.reindex(common_dates)
    df["futures_close"] = fut_close.reindex(common_dates)
    df["futures_volume"] = (
        fut_vol.reindex(common_dates) if fut_vol is not None else np.nan
    )
    df["vix_close"] = (
        vix_close.reindex(common_dates) if vix_close is not None else np.nan
    )
    add_spy(df, spy_raw)
    add_rates(df, dgs3mo, "tbill")
    add_rates(df, sofr, "sofr")
    validate(df, start_date, end_date)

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
        target = PROCESSED_DATA_DIR / "es_basis_daily.csv"
        tmp = target.with_suffix(".tmp")
        df.to_csv(tmp)
        tmp.replace(target)

    return df


def load_processed_dataset(auto_build: bool = True) -> pd.DataFrame:
    """Load `data/processed/es_basis_daily.csv`, building it first if missing and `auto_build=True`."""
    csv_path = PROCESSED_DATA_DIR / "es_basis_daily.csv"
    if not csv_path.exists():
        if not auto_build:
            raise FileNotFoundError(f"Processed dataset not found at {csv_path}")
        return build_dataset()

    df = pd.read_csv(
        csv_path,
        parse_dates=["date", "active_expiry", "sofr_value_date", "tbill_value_date"],
        index_col="date",
    )
    validate(df, df.index.min(), df.index.max())
    return assign_cme_contract_schedule(df)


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
        f"Non-SOQ observations: {len(synchronous)} | "
        f"9:30am SOQ settlement days flagged: {len(soq_days)} | "
        f"New-contract roll-in days flagged: {len(rolls)}"
    )
    print(
        "Non-SOQ basis summary (pts): "
        f"mean={synchronous['basis_points'].mean():.2f}, "
        f"std={synchronous['basis_points'].std():.2f}, "
        f"min={synchronous['basis_points'].min():.2f}, "
        f"max={synchronous['basis_points'].max():.2f}"
    )
