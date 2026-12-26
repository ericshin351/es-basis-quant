"""Headless smoke test ensuring the Streamlit dashboard renders cleanly with zero exceptions."""

from streamlit.testing.v1 import AppTest


def test_streamlit_dashboard_renders_without_error():
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.metric) == 5
