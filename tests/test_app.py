"""Smoke tests: the app starts, every page renders, and the models learn something."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # app writes .streamlit/config.toml into the cwd
    return AppTest.from_file(APP, default_timeout=120).run()


def test_overview_loads(app):
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Rows in file"] == "800"
    assert metrics["Labels"] == "4"


def test_performance_page(app):
    app.radio[0].set_value("📈 Performance").run()
    assert not app.exception
    assert any("TOP PICK" in m.value for m in app.markdown)


def test_predict_page(app):
    app.radio[0].set_value("🔮 Predict").run()
    app.text_area[0].set_value("Production server is down and no customer can log in")
    app.button[0].click().run()
    assert not app.exception
    assert any("PREDICTED" in m.value and "Critical" in m.value for m in app.markdown)


def test_duplicate_warning_shown_for_demo_data(app):
    """Demo data is highly repetitive, so the app must warn that 100% is not realistic."""
    app.radio[0].set_value("📈 Performance").run()
    assert any("word-for-word" in w.value for w in app.warning)
