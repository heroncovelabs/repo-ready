from fractions import Fraction

import pytest

from repo_ready.ring_buffer_metric_window_n23p1 import MetricWindow


def filled(capacity: int, values: list) -> MetricWindow:
    window = MetricWindow(capacity)
    window.extend(values)
    return window


class TestConstruction:
    def test_new_window_is_empty(self) -> None:
        window = MetricWindow(3)
        assert window.capacity == 3
        assert len(window) == 0
        assert window.values() == []
        assert not window.is_full()

    def test_capacity_one_allowed(self) -> None:
        assert MetricWindow(1).capacity == 1

    @pytest.mark.parametrize("bad", [0, -1, -10])
    def test_non_positive_capacity_rejected(self, bad: int) -> None:
        with pytest.raises(ValueError):
            MetricWindow(bad)

    @pytest.mark.parametrize("bad", [2.0, "3", None, True])
    def test_non_int_capacity_rejected(self, bad: object) -> None:
        with pytest.raises(TypeError):
            MetricWindow(bad)  # type: ignore[arg-type]


class TestPushAndEviction:
    def test_fills_without_eviction(self) -> None:
        window = MetricWindow(3)
        assert window.push(1) is None
        assert window.push(2) is None
        assert window.push(3) is None
        assert window.is_full()
        assert window.values() == [1, 2, 3]

    def test_push_evicts_oldest_when_full(self) -> None:
        window = filled(3, [1, 2, 3])
        assert window.push(4) == 1
        assert window.values() == [2, 3, 4]
        assert window.push(5) == 2
        assert window.values() == [3, 4, 5]
        assert len(window) == 3

    def test_wraps_many_times(self) -> None:
        window = MetricWindow(4)
        evicted = [window.push(i) for i in range(10)]
        assert evicted == [None, None, None, None, 0, 1, 2, 3, 4, 5]
        assert window.values() == [6, 7, 8, 9]

    def test_capacity_one_keeps_latest(self) -> None:
        window = MetricWindow(1)
        assert window.push(7) is None
        assert window.push(8) == 7
        assert window.values() == [8]
        assert window.min() == 8 and window.max() == 8

    def test_floats_and_ints_mix(self) -> None:
        window = filled(3, [1, 2.5, 3])
        assert window.values() == [1, 2.5, 3]

    def test_extend_matches_repeated_push(self) -> None:
        window = filled(2, [5, 6, 7])
        assert window.values() == [6, 7]

    def test_clear_resets_contents(self) -> None:
        window = filled(2, [1, 2, 3])
        window.clear()
        assert len(window) == 0
        assert window.values() == []
        assert window.capacity == 2
        assert window.push(9) is None
        assert window.values() == [9]

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_sample_rejected(self, bad: float) -> None:
        window = MetricWindow(2)
        with pytest.raises(ValueError):
            window.push(bad)
        assert len(window) == 0

    @pytest.mark.parametrize("bad", ["1", None, True, [1]])
    def test_non_numeric_sample_rejected(self, bad: object) -> None:
        window = MetricWindow(2)
        with pytest.raises(TypeError):
            window.push(bad)  # type: ignore[arg-type]
        assert len(window) == 0


class TestMinMaxMean:
    def test_min_and_max(self) -> None:
        window = filled(5, [4, -2, 9, 0, 3])
        assert window.min() == -2
        assert window.max() == 9

    def test_min_max_after_eviction(self) -> None:
        window = filled(3, [100, 1, 2, 3])
        assert window.min() == 1
        assert window.max() == 3

    def test_mean_is_exact(self) -> None:
        window = filled(3, [1, 2, 2])
        assert window.mean() == Fraction(5, 3)

    def test_mean_of_floats_is_exact_fraction(self) -> None:
        window = filled(2, [0.5, 0.25])
        assert window.mean() == Fraction(3, 8)

    def test_mean_single_sample(self) -> None:
        assert filled(4, [7]).mean() == Fraction(7)

    def test_mean_after_eviction(self) -> None:
        window = filled(2, [10, 20, 30])
        assert window.mean() == Fraction(25)

    @pytest.mark.parametrize("method", ["min", "max", "mean", "percentile"])
    def test_empty_window_raises(self, method: str) -> None:
        window = MetricWindow(3)
        call = (lambda: window.percentile(50)) if method == "percentile" else getattr(window, method)
        with pytest.raises(ValueError):
            call()


class TestPercentile:
    def test_nearest_rank_on_ten_samples(self) -> None:
        window = filled(10, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        assert window.percentile(50) == 50
        assert window.percentile(90) == 90
        assert window.percentile(95) == 100
        assert window.percentile(10) == 10
        assert window.percentile(11) == 20

    def test_boundaries_zero_and_hundred(self) -> None:
        window = filled(4, [3, 1, 4, 2])
        assert window.percentile(0) == 1
        assert window.percentile(100) == 4

    def test_unsorted_input_is_sorted(self) -> None:
        window = filled(5, [5, 1, 4, 2, 3])
        assert window.percentile(40) == 2
        assert window.percentile(60) == 3

    def test_single_sample_every_percentile(self) -> None:
        window = filled(3, [42])
        for p in (0, 1, 50, 99.9, 100):
            assert window.percentile(p) == 42

    def test_fractional_percentile_uses_exact_decimal(self) -> None:
        window = filled(1000, list(range(1, 1001)))
        assert window.percentile(99.9) == 999
        assert window.percentile(99) == 990
        assert window.percentile(0.1) == 1

    def test_percentile_after_eviction(self) -> None:
        window = filled(3, [1, 2, 3, 100, 200])
        assert window.percentile(50) == 100
        assert window.percentile(100) == 200

    def test_percentile_returns_stored_value_type(self) -> None:
        window = filled(2, [1.5, 2])
        assert window.percentile(100) == 2
        assert window.percentile(50) == 1.5

    @pytest.mark.parametrize("bad", [-0.1, 100.1, -1, 101])
    def test_out_of_range_percentile_rejected(self, bad: float) -> None:
        window = filled(2, [1, 2])
        with pytest.raises(ValueError):
            window.percentile(bad)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_percentile_rejected(self, bad: float) -> None:
        window = filled(2, [1, 2])
        with pytest.raises(ValueError):
            window.percentile(bad)

    @pytest.mark.parametrize("bad", ["50", None, True])
    def test_non_numeric_percentile_rejected(self, bad: object) -> None:
        window = filled(2, [1, 2])
        with pytest.raises(TypeError):
            window.percentile(bad)  # type: ignore[arg-type]
