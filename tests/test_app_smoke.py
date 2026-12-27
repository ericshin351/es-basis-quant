"""Headless smoke test ensuring the Streamlit dashboard renders cleanly with zero exceptions."""

from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_streamlit_dashboard_renders_without_error():
    at = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
    )
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.metric) == 5
    assert at.radio[0].value == 1
    assert at.selectbox[4].value == "fixed"
    at.selectbox[0].select("term_proxy")
    at.selectbox[1].select("no_arbitrage_band")
    at.selectbox[2].select("index")
    at.selectbox[3].select("pricing")
    at.selectbox[4].select("threshold")
    at.radio[0].set_value(0)
    at.run()
    assert not at.exception
    assert len(at.warning) > 0
    for policy in ["daily", "threshold"]:
        at.selectbox[4].select(policy)
        at.run()
        assert not at.exception
        comparison = next(
            table.value for table in at.dataframe if "Policy" in table.value
        )
        assert list(comparison.Policy) == ["fixed", "daily", "threshold"]
        assert comparison.iloc[0]["Resize days"] == 0
