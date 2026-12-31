"""Smoke test of the Streamlit dashboard (runs the real script headlessly)."""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.conftest import ROOT  # noqa: E402


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    return at


def test_loads_without_errors(app):
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "WattWise plan (projected)" in labels


def test_every_preset_and_eco(app, presets):
    for name in presets:
        app.selectbox(key="preset_choice").set_value(name).run()
        app.toggle(key="eco").set_value(True).run()
        app.button(key="run").click().run()
        assert not app.exception, name
        app.toggle(key="eco").set_value(False).run()


def test_bad_outage_text_shows_error(app):
    app.selectbox(key="in_outage_preset").set_value("Custom").run()
    app.text_area(key="in_custom_outage").input("nonsense").run()
    assert not app.exception
    assert any("Could not read outage" in e.value for e in app.error)
