import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wattwise import Appliance, Household, OutageSchedule, TariffBook  # noqa: E402
from wattwise.models import load_households  # noqa: E402


@pytest.fixture(scope="session")
def book():
    return TariffBook.load(ROOT / "data" / "tariff_nepra_2026.json")


@pytest.fixture(scope="session")
def presets():
    return load_households(ROOT / "data" / "sample_households.json")


@pytest.fixture(scope="session")
def outage_presets():
    return OutageSchedule.presets(ROOT / "data" / "outage_schedules.csv")


def fridge(**kw):
    return Appliance("Fridge", 150, 1440, usual_starts="00:00", shiftable=False, **kw)


def make_household(appliances, **kw):
    defaults = dict(name="Test", sanctioned_load_kw=3.0, category="unprotected", meter="standard",
                    month=6, units_so_far=0, days_elapsed=0, cycle_days=30)
    defaults.update(kw)
    return Household(appliances=appliances, **defaults)
