"""Streamlit AppTest verification across all 7 navigation pages."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

ALL_PAGES = [
    "Overview Dashboard",
    "Fraud Prediction",
    "Bulk Transaction Analysis",
    "Transaction History",
    "Model Performance",
    "Explainable AI",
    "Settings / About",
]


def test_all_sidebar_pages_render_without_exceptions():
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception

    for page_name in ALL_PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception raised on page '{page_name}': {at.exception}"


def test_settings_threshold_update_persists_in_session():
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    at.sidebar.radio[0].set_value("Settings / About").run()
    assert not at.exception

    # Adjust first slider (Low Risk Upper Bound) and click Apply Threshold Policy
    at.slider[0].set_value(0.25).run()
    apply_buttons = [btn for btn in at.button if btn.label == "Apply Threshold Policy"]
    assert len(apply_buttons) == 1
    apply_buttons[0].click().run()

    assert not at.exception
    assert at.session_state["low_threshold"] == 0.25
