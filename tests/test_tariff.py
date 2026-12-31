"""Bill calculator checks against the official SRO 279(I)/2026 rates (worked by hand)."""
import pytest

from wattwise.tariff import round_units


def bill(book, units, kw=3.0, **kw_args):
    return book.bill(units=units, sanctioned_kw=kw, **kw_args)


class TestUnprotected:
    def test_first_slab(self, book):
        b = bill(book, 100)
        assert b.energy_charge == pytest.approx(100 * 22.44)
        assert b.fixed_charge == pytest.approx(275 * 3)
        assert b.slab_label == "1-100 units"

    def test_all_units_at_new_rate_after_crossing(self, book):
        b = bill(book, 101)
        assert b.energy_charge == pytest.approx(101 * 28.91)   # ALL units, not just the 101st
        assert b.fixed_charge == pytest.approx(300 * 3)

    def test_slab_cliff_200_to_201(self, book):
        b200, b201 = bill(book, 200), bill(book, 201)
        assert b200.total == pytest.approx(200 * 28.91 + 900)
        assert b201.total == pytest.approx(201 * 33.10 + 1050)
        assert b201.total - b200.total > 1000                  # one extra unit costs > Rs 1,000

    @pytest.mark.parametrize("units,rate,fixed", [
        (250, 33.10, 350), (350, 36.46, 400), (450, 38.95, 500), (550, 40.22, 675),
        (650, 41.85, 675), (700, 41.85, 675), (701, 47.20, 675), (1500, 47.20, 675)])
    def test_every_slab(self, book, units, rate, fixed):
        b = bill(book, units, kw=2.0)
        assert b.energy_charge == pytest.approx(units * rate)
        assert b.fixed_charge == pytest.approx(fixed * 2.0)

    def test_zero_units_still_pays_fixed(self, book):
        assert bill(book, 0).total == pytest.approx(275 * 3)


class TestProtected:
    def test_previous_slab_benefit(self, book):
        b = bill(book, 150, kw=2.0, category="protected")
        assert b.energy_charge == pytest.approx(100 * 10.54 + 50 * 13.01)
        assert b.fixed_charge == pytest.approx(300 * 2)

    def test_first_slab(self, book):
        b = bill(book, 80, kw=2.0, category="protected")
        assert b.energy_charge == pytest.approx(80 * 10.54)
        assert b.fixed_charge == pytest.approx(200 * 2)

    def test_losing_status_above_200(self, book):
        b = bill(book, 201, kw=2.0, category="protected")
        assert b.category == "unprotected"
        assert b.energy_charge == pytest.approx(201 * 33.10)
        assert "above" in b.notes[0]


class TestLifeline:
    def test_rates_no_fixed_charge(self, book):
        assert bill(book, 50, kw=1, category="lifeline").total == pytest.approx(50 * 3.95)
        assert bill(book, 80, kw=1, category="lifeline").total == pytest.approx(80 * 7.74)

    def test_minimum_charge(self, book):
        single = bill(book, 10, kw=1, category="lifeline")
        three = bill(book, 10, kw=1, category="lifeline", phase="three")
        assert single.total == pytest.approx(75)
        assert three.total == pytest.approx(150)
        assert single.min_charge_adjustment == pytest.approx(75 - 39.5)

    def test_above_100_becomes_protected(self, book):
        b = bill(book, 150, kw=1, category="lifeline")
        assert b.category == "protected"
        b = bill(book, 250, kw=1, category="lifeline")
        assert b.category == "unprotected"


class TestTimeOfUse:
    def test_mandatory_from_5_kw(self, book):
        assert book.meter_type(5.0, "standard") == "tou"
        assert book.meter_type(4.9, "standard") == "standard"
        assert book.meter_type(3.0, "tou") == "tou"

    def test_peak_offpeak_and_mdi_fixed(self, book):
        b = bill(book, 600, kw=7, peak_units=120, mdi_kw=4.2)
        assert b.energy_charge == pytest.approx(120 * 46.85 + 480 * 34.53)
        assert b.fixed_charge == pytest.approx(675 * 4.2)

    def test_fixed_floor_is_half_sanctioned(self, book):
        b = bill(book, 600, kw=8, peak_units=100, mdi_kw=2.0)
        assert b.billed_kw == pytest.approx(4.0)
        assert b.fixed_charge == pytest.approx(675 * 4.0)

    def test_needs_peak_units(self, book):
        with pytest.raises(ValueError):
            bill(book, 600, kw=7)
        with pytest.raises(ValueError):
            bill(book, 100, kw=7, peak_units=150)


def test_tax_estimate(book):
    b = bill(book, 250, tax_rate=0.18)
    assert b.tax == pytest.approx(0.18 * (250 * 33.10 + 1050))
    assert b.total == pytest.approx(1.18 * (250 * 33.10 + 1050))


def test_rounding_half_up():
    assert round_units(200.4) == 200
    assert round_units(200.5) == 201
    with pytest.raises(ValueError):
        round_units(-1)


def test_peak_windows(book):
    assert book.peak_window(6) == ("19:00", "23:00")
    assert book.peak_window(12) == ("17:00", "21:00")
    assert book.peak_slots(6) == set(range(38, 46))
    assert all(len(book.peak_slots(m)) == 8 for m in range(1, 13))   # always 4 hours


def test_invalid_inputs(book):
    with pytest.raises(ValueError):
        bill(book, 100, kw=0)
    with pytest.raises(ValueError):
        book.bill(units=100, sanctioned_kw=3, category="vip")


def test_rounding_ignores_float_noise():
    assert round_units(118.49999999999) == round_units(118.50000000001) == 119
