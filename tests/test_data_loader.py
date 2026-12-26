"""Unit tests for CME expiration calendar, holiday settlement adjustment, and roll flags."""

import pandas as pd

from src.data_loader import (
    assign_cme_contract_schedule,
    format_contract_code,
    get_nominal_cme_expirations,
    resolve_cme_settlement_dates,
    third_friday,
)


def test_third_friday_known_cme_dates():
    assert third_friday(2024, 3) == pd.Timestamp("2024-03-15")
    assert third_friday(2024, 6) == pd.Timestamp("2024-06-21")
    assert third_friday(2024, 9) == pd.Timestamp("2024-09-20")
    assert third_friday(2024, 12) == pd.Timestamp("2024-12-20")
    assert third_friday(2026, 6) == pd.Timestamp("2026-06-19")
    assert third_friday(2026, 12) == pd.Timestamp("2026-12-18")


def test_juneteenth_holiday_shifts_settlement_to_thursday():
    # June 19, 2026 (3rd Friday) was Juneteenth (NYSE/CME closed); settlement moved to 2026-06-18
    bates = pd.bdate_range("2026-06-01", "2026-06-30").drop(pd.Timestamp("2026-06-19"))
    nominal = get_nominal_cme_expirations(2026, 2026)
    resolved = resolve_cme_settlement_dates(nominal, bates)
    assert pd.Timestamp("2026-06-18") in resolved
    assert pd.Timestamp("2026-06-19") not in resolved


def test_contract_code_formatting():
    assert format_contract_code(pd.Timestamp("2024-03-15")) == "ESH24"
    assert format_contract_code(pd.Timestamp("2025-06-20")) == "ESM25"
    assert format_contract_code(pd.Timestamp("2025-09-19")) == "ESU25"
    assert format_contract_code(pd.Timestamp("2026-06-18")) == "ESM26"
    assert format_contract_code(pd.Timestamp("2026-12-18")) == "ESZ26"


def test_assign_cme_contract_schedule_flags_soq_and_roll_day():
    # Simulate June 2026 around Juneteenth (2026-06-19 closed -> SOQ on 2026-06-18, roll on 2026-06-22)
    dates = pd.bdate_range("2026-06-10", "2026-06-26").drop(pd.Timestamp("2026-06-19"))
    df = pd.DataFrame({"spot_close": 7400.0, "futures_close": 7450.0}, index=dates)
    res = assign_cme_contract_schedule(df)

    assert (res.loc[:"2026-06-18", "contract_code"] == "ESM26").all()
    assert (res.loc["2026-06-22":, "contract_code"] == "ESU26").all()

    soq_dates = res.index[res["is_soq_settlement"]].tolist()
    roll_dates = res.index[res["is_roll_date"]].tolist()
    assert soq_dates == [pd.Timestamp("2026-06-18")]
    assert roll_dates == [pd.Timestamp("2026-06-22")]
    assert res.loc["2026-06-18", "days_to_expiry"] == 0
    assert res.loc["2026-06-22", "days_to_expiry"] == 88
