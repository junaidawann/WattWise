import numpy as np
import pytest

from tests.conftest import fridge, make_household
from wattwise import Appliance, OutageSchedule
from wattwise.timeutils import (cyclic_distance, interval_to_slots, minutes_to_slots, parse_time,
                                slot_to_time, time_to_slot)


class TestTime:
    def test_parse(self):
        assert parse_time("09:30") == 570
        assert parse_time("24:00") == 1440
        assert parse_time(7.5) == 450
        for bad in ("25:00", "9:75", "nine", "-1:00"):
            with pytest.raises(ValueError):
                parse_time(bad)

    def test_slots(self):
        assert time_to_slot("09:15") == 18
        assert time_to_slot("09:15", round_up=True) == 19
        assert slot_to_time(47) == "23:30"
        assert slot_to_time(48) == "00:00"
        assert minutes_to_slots(45) == 2
        assert cyclic_distance(1, 47) == 2

    def test_intervals(self):
        assert interval_to_slots("09:00", "10:00") == {18, 19}
        assert interval_to_slots("23:00", "01:00") == {46, 47, 0, 1}            # crosses midnight
        assert interval_to_slots("09:15", "10:00", "cover") == {18, 19}         # outage: block touched slot
        assert interval_to_slots("09:15", "10:00", "inside") == {19}            # window: only full slots
        assert interval_to_slots("09:10", "09:20", "inside") == set()
        assert len(interval_to_slots("00:00", "24:00")) == 48
        assert len(interval_to_slots("06:00", "06:00")) == 48


class TestAppliance:
    def test_derived_values(self):
        a = Appliance("Pump", 750, 60, "05:00", "22:00", "07:00, 18:00", runs_per_day=2, min_gap_min=240)
        assert a.n_slots == 2 and a.gap_slots == 8
        assert a.daily_kwh == pytest.approx(1.5)
        assert a.usual_start_slots == [14, 36]

    @pytest.mark.parametrize("kwargs", [
        dict(power_w=0), dict(duration_min=0), dict(runs_per_day=0),
        dict(window_start="09:00", window_end="10:00", duration_min=120),
        dict(usual_starts="07:00, 08:00"), dict(min_duration_min=200), dict(after="Washer"),
        dict(window_start="9am")])
    def test_validation(self, kwargs):
        base = dict(name="Washer", power_w=500, duration_min=90)
        base.update(kwargs)
        with pytest.raises(ValueError):
            Appliance(**base)

    def test_missing_usual_start_defaults_to_window_start(self):
        a = Appliance("Iron", 1000, 30, "07:00", "23:00")
        assert a.usual_starts == ["07:00"]


class TestOutage:
    def test_from_string_and_blocks(self):
        o = OutageSchedule.from_string("09:00-10:00, 23:00-01:00; 15:00 to 16:30")
        assert o.hours_per_day == 4.5
        assert o.blocks() == [(18, 2), (30, 3), (46, 4)]
        assert o.describe() == "09:00-10:00, 15:00-16:30, 23:00-01:00"
        assert o.is_out(0) and not o.is_out(20)

    def test_bad_input(self):
        with pytest.raises(ValueError):
            OutageSchedule.from_string("nine to ten-ish")
        with pytest.raises(ValueError):
            OutageSchedule.from_string("09:00-09:00")

    def test_presets_file(self, outage_presets):
        assert outage_presets["No load-shedding"].hours_per_day == 0
        assert outage_presets["High-loss feeder (6 h/day)"].hours_per_day == 6


class TestHousehold:
    def test_base_profile_zero_during_outage(self):
        h = make_household([fridge(), Appliance("Iron", 1000, 30, usual_starts="07:00")])
        o = OutageSchedule.from_string("10:00-11:00")
        prof = h.base_load_profile(o)
        assert prof[20] == 0 and prof[21] == 0
        assert prof[0] == pytest.approx(0.15)
        assert np.isclose(prof.sum() * 0.5, 0.15 * 23)

    def test_validation(self):
        with pytest.raises(ValueError):
            make_household([fridge(), fridge()])                       # duplicate names
        with pytest.raises(ValueError):
            make_household([Appliance("Washer", 500, 60, after="Pump")])  # unknown prerequisite
        with pytest.raises(ValueError):
            make_household([fridge(), Appliance("Washer", 500, 60, after="Fridge")])  # fixed prerequisite
        with pytest.raises(ValueError):
            make_household([fridge()], days_elapsed=30)
        with pytest.raises(ValueError):
            make_household([fridge()], category="vip")

    def test_round_trip_dict(self, presets):
        from wattwise import Household
        for data in presets.values():
            h = Household.from_dict(data)
            again = Household.from_dict(h.to_dict())
            assert [a.name for a in again.appliances] == [a.name for a in h.appliances]
            assert again.max_load_kw == h.max_load_kw
