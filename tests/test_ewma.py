import pytest

from rolling_stats import Ewma


def test_the_first_sample_seeds_the_average():
    ewma = Ewma(0.5)
    assert ewma.initialized is False
    assert ewma.update(10.0) == 10.0
    assert ewma.initialized is True
    assert ewma.value == 10.0


def test_each_update_moves_a_fraction_of_the_gap():
    ewma = Ewma(0.5)
    ewma.update(0.0)
    assert ewma.update(10.0) == pytest.approx(5.0)
    assert ewma.update(10.0) == pytest.approx(7.5)
    assert ewma.update(10.0) == pytest.approx(8.75)


def test_alpha_one_follows_the_input_exactly():
    ewma = Ewma(1.0)
    for value in (3.0, -1.0, 42.0):
        assert ewma.update(value) == value


def test_a_small_alpha_barely_moves():
    ewma = Ewma(0.1)
    ewma.update(0.0)
    assert ewma.update(100.0) == pytest.approx(10.0)


def test_alpha_validation():
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            Ewma(bad)


def test_half_life_conversion():
    assert Ewma.from_half_life(1).alpha == pytest.approx(0.5)
    slow = Ewma.from_half_life(10)
    assert 0.0 < slow.alpha < 0.1
    with pytest.raises(ValueError):
        Ewma.from_half_life(0)


def test_reading_before_any_sample_raises():
    ewma = Ewma(0.3)
    with pytest.raises(ValueError):
        ewma.value


def test_reset_clears_the_average():
    ewma = Ewma(0.3)
    ewma.update(5.0)
    ewma.reset()
    assert ewma.initialized is False
    assert ewma.update(2.0) == 2.0


def test_repr_shows_the_state():
    ewma = Ewma(0.25)
    assert "empty" in repr(ewma)
    ewma.update(1.5)
    assert "1.500000" in repr(ewma)
