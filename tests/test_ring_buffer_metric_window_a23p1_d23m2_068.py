import math

import pytest

from repo_ready.ring_buffer_metric_window_a23p1_d23m2_068 import RingBuffer


def filled(capacity, *values):
    buf = RingBuffer(capacity)
    for v in values:
        buf.push(v)
    return buf


# --- construction -----------------------------------------------------------

def test_new_buffer_is_empty_with_capacity():
    buf = RingBuffer(3)
    assert buf.capacity == 3
    assert len(buf) == 0
    assert buf.is_full() is False
    assert buf.values() == []


@pytest.mark.parametrize("bad", [0, -1, -10])
def test_capacity_below_one_rejected(bad):
    with pytest.raises(ValueError):
        RingBuffer(bad)


@pytest.mark.parametrize("bad", [1.0, "3", None, True, False])
def test_capacity_wrong_type_rejected(bad):
    with pytest.raises(TypeError):
        RingBuffer(bad)


def test_capacity_one_is_allowed():
    buf = RingBuffer(1)
    assert buf.capacity == 1


# --- push and eviction ------------------------------------------------------

def test_push_below_capacity_returns_none_and_keeps_order():
    buf = RingBuffer(3)
    assert buf.push(5) is None
    assert buf.push(2) is None
    assert len(buf) == 2
    assert buf.is_full() is False
    assert buf.values() == [5, 2]


def test_push_when_full_evicts_oldest():
    buf = filled(3, 1, 2, 3)
    assert buf.is_full() is True
    assert buf.push(4) == 1
    assert buf.values() == [2, 3, 4]
    assert buf.push(5) == 2
    assert buf.values() == [3, 4, 5]
    assert len(buf) == 3


def test_capacity_one_always_keeps_latest():
    buf = RingBuffer(1)
    assert buf.push(7) is None
    assert buf.push(8) == 7
    assert buf.values() == [8]
    assert buf.min() == buf.max() == buf.mean() == 8.0


def test_iteration_matches_values():
    buf = filled(2, 10, 20, 30)
    assert list(buf) == [20, 30]


def test_floats_and_ints_accepted_and_returned_as_given():
    buf = filled(4, 1, 2.5, -3, 0.5)
    assert buf.values() == [1, 2.5, -3, 0.5]


@pytest.mark.parametrize("bad", ["1", None, [1], True, False, 1j])
def test_push_wrong_type_rejected_and_buffer_unchanged(bad):
    buf = filled(2, 1)
    with pytest.raises(TypeError):
        buf.push(bad)
    assert buf.values() == [1]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_push_non_finite_rejected_and_buffer_unchanged(bad):
    buf = filled(2, 1, 2)
    with pytest.raises(ValueError):
        buf.push(bad)
    assert buf.values() == [1, 2]


# --- min / max / mean -------------------------------------------------------

def test_min_and_max_basic():
    buf = filled(5, 4, -2, 9, 0, 3)
    assert buf.min() == -2
    assert buf.max() == 9


def test_min_max_after_eviction():
    buf = filled(3, 100, 1, 2)
    assert buf.max() == 100
    buf.push(3)  # evicts 100
    assert buf.max() == 3
    assert buf.min() == 1


def test_min_max_single_sample():
    buf = filled(3, 7)
    assert buf.min() == 7
    assert buf.max() == 7


def test_mean_exact_integers():
    buf = filled(4, 1, 2, 3, 4)
    assert buf.mean() == 2.5


def test_mean_after_eviction():
    buf = filled(3, 1, 2, 3)
    buf.push(9)  # window is 2, 3, 9
    assert buf.mean() == pytest.approx(14 / 3)
    assert buf.mean() == 14 / 3


def test_mean_uses_exact_arithmetic_for_floats():
    # 0.1 + 0.2 + 0.3 is inexact in float; exact sum of the float values
    # rounded once gives the float nearest to the true mean of those values.
    buf = filled(3, 0.1, 0.2, 0.3)
    from fractions import Fraction

    expected = float((Fraction(0.1) + Fraction(0.2) + Fraction(0.3)) / 3)
    assert buf.mean() == expected


def test_mean_of_negative_values():
    buf = filled(2, -5, -1)
    assert buf.mean() == -3.0


def test_mean_returns_float():
    buf = filled(2, 2, 4)
    assert isinstance(buf.mean(), float)
    assert buf.mean() == 3.0


# --- percentiles (nearest rank) ---------------------------------------------

def test_percentile_nearest_rank_on_ten_values():
    buf = filled(10, 15, 20, 35, 40, 50, 60, 70, 80, 90, 100)
    # n = 10: rank = ceil(p * 10 / 100)
    assert buf.percentile(10) == 15   # rank 1
    assert buf.percentile(30) == 35   # rank 3
    assert buf.percentile(50) == 50   # rank 5
    assert buf.percentile(50.5) == 60  # rank 6
    assert buf.percentile(90) == 90   # rank 9
    assert buf.percentile(91) == 100  # rank 10
    assert buf.percentile(100) == 100


def test_percentile_zero_returns_minimum():
    buf = filled(4, 8, 3, 9, 5)
    assert buf.percentile(0) == 3


def test_percentile_hundred_returns_maximum():
    buf = filled(4, 8, 3, 9, 5)
    assert buf.percentile(100) == 9


def test_percentile_single_sample_any_p():
    buf = filled(3, 42)
    assert buf.percentile(0) == 42
    assert buf.percentile(37.5) == 42
    assert buf.percentile(100) == 42


def test_percentile_uses_window_after_eviction():
    buf = filled(3, 1, 2, 3)
    buf.push(10)  # window: 2, 3, 10
    assert buf.percentile(50) == 3
    assert buf.percentile(100) == 10
    assert buf.percentile(0) == 2


def test_percentile_unsorted_input_and_duplicates():
    buf = filled(5, 5, 1, 5, 1, 3)
    # sorted: 1 1 3 5 5
    assert buf.percentile(20) == 1
    assert buf.percentile(40) == 1
    assert buf.percentile(41) == 3
    assert buf.percentile(60) == 3
    assert buf.percentile(61) == 5


def test_percentile_boundary_exact_rank_not_rounded_up():
    buf = filled(4, 1, 2, 3, 4)
    # p = 25 -> rank ceil(1) = 1; p = 25.0001 -> rank 2
    assert buf.percentile(25) == 1
    assert buf.percentile(25.0001) == 2


def test_percentile_accepts_fraction_p():
    from fractions import Fraction

    buf = filled(4, 1, 2, 3, 4)
    assert buf.percentile(Fraction(25)) == 1


@pytest.mark.parametrize("bad", [-0.1, -1, 100.1, 101, math.nan, math.inf])
def test_percentile_out_of_range_rejected(bad):
    buf = filled(2, 1, 2)
    with pytest.raises(ValueError):
        buf.percentile(bad)


@pytest.mark.parametrize("bad", ["50", None, True, False])
def test_percentile_wrong_type_rejected(bad):
    buf = filled(2, 1, 2)
    with pytest.raises(TypeError):
        buf.percentile(bad)


# --- empty buffer errors ----------------------------------------------------

def test_empty_buffer_min_max_mean_percentile_raise():
    buf = RingBuffer(2)
    with pytest.raises(ValueError):
        buf.min()
    with pytest.raises(ValueError):
        buf.max()
    with pytest.raises(ValueError):
        buf.mean()
    with pytest.raises(ValueError):
        buf.percentile(50)


def test_empty_percentile_still_validates_p_first():
    buf = RingBuffer(2)
    with pytest.raises(ValueError):
        buf.percentile(101)
    with pytest.raises(TypeError):
        buf.percentile("x")
