from __future__ import annotations

import pytest

from repo_ready.sliding_window_rate_counter import SlidingWindowRateCounter


def test_empty_counter_reports_zero() -> None:
    counter = SlidingWindowRateCounter(10.0, buckets=5)
    assert counter.count(0.0) == 0
    assert counter.count(1000.0) == 0


def test_defaults_and_properties() -> None:
    counter = SlidingWindowRateCounter(60)
    assert counter.window_seconds == 60.0
    assert counter.buckets == 10
    assert isinstance(counter.window_seconds, float)


def test_records_accumulate_within_window() -> None:
    counter = SlidingWindowRateCounter(10.0, buckets=10)
    counter.record(0.5)
    counter.record(1.5)
    counter.record(2.5, count=3)
    assert counter.count(3.0) == 5


def test_events_expire_after_window() -> None:
    counter = SlidingWindowRateCounter(4.0, buckets=4)  # width 1s
    counter.record(0.0)
    counter.record(1.0)
    assert counter.count(3.0) == 2
    # bucket 0 is evicted once now reaches bucket 4 (window covers buckets 1..4)
    assert counter.count(4.0) == 1
    assert counter.count(5.0) == 0


def test_count_is_idempotent_for_same_timestamp() -> None:
    counter = SlidingWindowRateCounter(10.0, buckets=2)
    counter.record(1.0, 2)
    assert counter.count(1.0) == 2
    assert counter.count(1.0) == 2


def test_record_zero_is_noop_but_advances_window() -> None:
    counter = SlidingWindowRateCounter(2.0, buckets=2)
    counter.record(0.0, 3)
    counter.record(5.0, 0)
    assert counter.count(5.0) == 0


def test_record_zero_on_empty_counter() -> None:
    counter = SlidingWindowRateCounter(2.0, buckets=2)
    counter.record(0.0, 0)
    assert counter.count(0.0) == 0


def test_same_subbucket_entries_are_merged() -> None:
    counter = SlidingWindowRateCounter(10.0, buckets=10)  # width 1s
    counter.record(0.1)
    counter.record(0.2)
    counter.record(0.9)
    assert len(counter._queue) == 1
    assert counter.count(0.9) == 3


def test_bucket_boundary_belongs_to_upper_bucket() -> None:
    counter = SlidingWindowRateCounter(2.0, buckets=2)  # width 1s
    counter.record(1.0)  # bucket 1
    assert counter.count(1.999) == 1
    # window ending at 2.0 covers buckets 1..2, so bucket 1 still counts
    assert counter.count(2.0) == 1
    # window ending at 3.0 covers buckets 2..3, so bucket 1 has expired
    assert counter.count(3.0) == 0


def test_expired_buckets_are_evicted_from_storage() -> None:
    counter = SlidingWindowRateCounter(3.0, buckets=3)
    for second in range(10):
        counter.record(float(second))
        assert len(counter._queue) <= 3
    assert counter.count(9.0) == 3


def test_large_gap_clears_everything() -> None:
    counter = SlidingWindowRateCounter(5.0, buckets=5)
    counter.record(0.0, 7)
    counter.record(1.0, 2)
    assert counter.count(1_000_000.0) == 0
    assert counter._queue == type(counter._queue)()
    counter.record(1_000_000.5)
    assert counter.count(1_000_000.5) == 1


def test_single_bucket_window() -> None:
    counter = SlidingWindowRateCounter(1.0, buckets=1)
    counter.record(0.2)
    counter.record(0.7)
    assert counter.count(0.9) == 2
    assert counter.count(1.0) == 0


def test_fractional_window_and_buckets() -> None:
    counter = SlidingWindowRateCounter(0.5, buckets=5)  # width 0.1s
    counter.record(0.0)
    counter.record(0.25)
    assert counter.count(0.45) == 2
    assert counter.count(0.55) == 1


def test_integer_timestamps_are_accepted() -> None:
    counter = SlidingWindowRateCounter(10, buckets=10)
    counter.record(3)
    assert counter.count(3) == 1


def test_identical_inputs_give_identical_outputs() -> None:
    events = [(0.0, 1), (0.4, 2), (1.7, 1), (3.2, 4), (6.9, 1)]
    queries = [0.5, 2.0, 4.0, 7.0, 12.0]

    def run() -> list[int]:
        counter = SlidingWindowRateCounter(5.0, buckets=5)
        results: list[int] = []
        pending = list(events)
        for query in queries:
            while pending and pending[0][0] <= query:
                ts, n = pending.pop(0)
                counter.record(ts, n)
            results.append(counter.count(query))
        return results

    assert run() == run()


@pytest.mark.parametrize("window", [0, 0.0, -1, -0.5])
def test_non_positive_window_rejected(window: float) -> None:
    with pytest.raises(ValueError, match="window_seconds must be positive"):
        SlidingWindowRateCounter(window)


@pytest.mark.parametrize("window", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_window_rejected(window: float) -> None:
    with pytest.raises(ValueError, match="window_seconds must be finite"):
        SlidingWindowRateCounter(window)


@pytest.mark.parametrize("window", ["10", None, True, [1]])
def test_window_wrong_type_rejected(window: object) -> None:
    with pytest.raises(TypeError, match="window_seconds must be a real number"):
        SlidingWindowRateCounter(window)  # type: ignore[arg-type]


@pytest.mark.parametrize("buckets", [0, -1])
def test_buckets_below_one_rejected(buckets: int) -> None:
    with pytest.raises(ValueError, match="buckets must be at least 1"):
        SlidingWindowRateCounter(10.0, buckets=buckets)


@pytest.mark.parametrize("buckets", [2.0, "3", None, True])
def test_buckets_wrong_type_rejected(buckets: object) -> None:
    with pytest.raises(TypeError, match="buckets must be an int"):
        SlidingWindowRateCounter(10.0, buckets=buckets)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_timestamp_rejected(bad: float) -> None:
    counter = SlidingWindowRateCounter(10.0)
    with pytest.raises(ValueError, match="timestamp must be finite"):
        counter.record(bad)
    with pytest.raises(ValueError, match="timestamp must be finite"):
        counter.count(bad)


@pytest.mark.parametrize("bad", ["1.0", None, True])
def test_timestamp_wrong_type_rejected(bad: object) -> None:
    counter = SlidingWindowRateCounter(10.0)
    with pytest.raises(TypeError, match="timestamp must be a real number"):
        counter.record(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="timestamp must be a real number"):
        counter.count(bad)  # type: ignore[arg-type]


def test_backwards_timestamp_rejected_for_record_and_count() -> None:
    counter = SlidingWindowRateCounter(10.0, buckets=10)
    counter.record(5.0)
    with pytest.raises(ValueError, match="must not be earlier"):
        counter.record(4.9)
    with pytest.raises(ValueError, match="must not be earlier"):
        counter.count(4.0)
    # a rejected call must not change state
    assert counter.count(5.0) == 1


@pytest.mark.parametrize("count", [-1, -5])
def test_negative_count_rejected(count: int) -> None:
    counter = SlidingWindowRateCounter(10.0)
    with pytest.raises(ValueError, match="count must be non-negative"):
        counter.record(0.0, count)


@pytest.mark.parametrize("count", [1.5, "2", None, True])
def test_count_wrong_type_rejected(count: object) -> None:
    counter = SlidingWindowRateCounter(10.0)
    with pytest.raises(TypeError, match="count must be an int"):
        counter.record(0.0, count)  # type: ignore[arg-type]


def test_rejected_record_does_not_mutate_state() -> None:
    counter = SlidingWindowRateCounter(10.0)
    with pytest.raises(TypeError):
        counter.record(1.0, "x")  # type: ignore[arg-type]
    assert counter.count(1.0) == 0
