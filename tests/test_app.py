from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_runs_with_demo_data():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Yield" in labels and "Aggregate" in labels


def test_tight_limit_shows_error_not_crash():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.number_input[2].set_value(0.1).run()      # order: extinction, path, max aggregate, load
    assert not at.exception
    assert any("No contiguous pool" in e.value for e in at.error)
