import pytest

from rolling_stats import RollingWindow


def test_capacity_must_be_positive():
    with pytest.raises(ValueError):
        RollingWindow(0)
    with pytest.raises(ValueError):
        RollingWindow(-3)


def test_push_returns_the_evicted_sample_only_when_full():
    window = RollingWindow(3)
    assert window.push(1.0) is None
    assert window.push(2.0) is None
    assert window.push(3.0) is None
    assert window.full is True
    assert window.push(4.0) == 1.0
    assert window.values() == [2.0, 3.0, 4.0]


def test_count_and_length():
    window = RollingWindow(5)
    assert window.count == 0
    assert len(window) == 0
    window.push(7.0)
    assert window.count == 1
    assert len(window) == 1
    assert window.full is False


def test_mean_of_the_window():
    window = RollingWindow(4)
    for value in (2.0, 4.0, 6.0, 8.0):
        window.push(value)
    assert window.mean() == pytest.approx(5.0)
    window.push(10.0)
    assert window.values() == [4.0, 6.0, 8.0, 10.0]
    assert window.mean() == pytest.approx(7.0)


def test_variance_matches_a_hand_computed_value():
    window = RollingWindow(8)
    for value in (2, 4, 4, 4, 5, 5, 7, 9):
        window.push(value)
    assert window.variance() == pytest.approx(4.0)
    assert window.variance(sample=True) == pytest.approx(32.0 / 7.0)
    assert window.stddev() == pytest.approx(2.0)


def test_variance_after_eviction():
    window = RollingWindow(3)
    for value in (1.0, 2.0, 3.0, 10.0):
        window.push(value)
    assert window.values() == [2.0, 3.0, 10.0]
    assert window.mean() == pytest.approx(5.0)
    assert window.variance() == pytest.approx(((2 - 5) ** 2 + (3 - 5) ** 2 + (10 - 5) ** 2) / 3)


def test_sample_variance_needs_two_samples():
    window = RollingWindow(4)
    window.push(1.0)
    with pytest.raises(ValueError):
        window.variance(sample=True)
    assert window.variance() == 0.0


def test_empty_window_statistics_raise():
    window = RollingWindow(2)
    for method in (window.mean, window.variance, window.minimum, window.maximum, window.range):
        with pytest.raises(ValueError):
            method()


def test_minimum_and_maximum_follow_the_window():
    window = RollingWindow(3)
    for value in (5.0, 1.0, 9.0):
        window.push(value)
    assert window.minimum() == 1.0
    assert window.maximum() == 9.0
    assert window.range() == 8.0
    window.push(4.0)
    assert window.values() == [1.0, 9.0, 4.0]
    assert window.minimum() == 1.0
    window.push(6.0)
    assert window.values() == [9.0, 4.0, 6.0]
    assert window.minimum() == 4.0
    assert window.maximum() == 9.0


def test_values_returns_a_copy():
    window = RollingWindow(3)
    window.push(1.0)
    copy = window.values()
    copy.append(99.0)
    assert window.values() == [1.0]


def test_clear_resets_everything():
    window = RollingWindow(2)
    window.push(3.0)
    window.push(4.0)
    window.clear()
    assert window.values() == []
    assert window.count == 0
    assert window.full is False
    with pytest.raises(ValueError):
        window.mean()


def test_variance_never_goes_negative_on_a_constant_window():
    window = RollingWindow(3)
    for _ in range(10):
        window.push(0.1)
    assert window.variance() >= 0.0
