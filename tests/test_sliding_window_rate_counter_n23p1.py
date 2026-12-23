import pytest

from repo_ready.sliding_window_rate_counter_n23p1 import SlidingWindowRateCounter


def make_counter() -> SlidingWindowRateCounter:
    # 10-unit window split into 5 buckets of width 2.
    return SlidingWindowRateCounter(window_size=10, bucket_count=5)


def test_properties_expose_configuration() -> None:
    counter = make_counter()
    assert counter.window_size == 10
    assert counter.bucket_count == 5
    assert counter.bucket_width == 2


def test_empty_counter_counts_zero() -> None:
    counter = make_counter()
    assert counter.count(0) == 0
    assert counter.bucket_snapshot() == []


def test_record_returns_running_total() -> None:
    counter = make_counter()
    assert counter.record(0) == 1
    assert counter.record(1) == 2
    assert counter.record(3, count=4) == 6
    assert counter.count(3) == 6


def test_events_in_same_bucket_are_merged() -> None:
    counter = make_counter()
    counter.record(4)
    counter.record(5, count=2)
    assert counter.bucket_snapshot() == [(4, 3)]


def test_buckets_expire_as_window_slides() -> None:
    counter = make_counter()
    counter.record(0)
    counter.record(2, count=2)
    counter.record(4, count=3)
    assert counter.count(9) == 6
    # At t=10 the window covers buckets starting at 2..10, dropping bucket 0.
    assert counter.count(10) == 5
    assert counter.count(12) == 3
    assert counter.count(14) == 0
    assert counter.bucket_snapshot() == []


def test_window_boundary_is_exact() -> None:
    counter = make_counter()
    counter.record(1)
    assert counter.count(9) == 1
    assert counter.count(10) == 0


def test_long_gap_clears_all_buckets() -> None:
    counter = make_counter()
    for t in range(0, 10, 2):
        counter.record(t)
    assert counter.count(9) == 5
    assert counter.record(1000) == 1
    assert counter.bucket_snapshot() == [(1000, 1)]


def test_repeated_timestamp_is_allowed() -> None:
    counter = make_counter()
    counter.record(3)
    counter.record(3)
    assert counter.count(3) == 2


def test_single_bucket_behaves_like_fixed_window() -> None:
    counter = SlidingWindowRateCounter(window_size=5, bucket_count=1)
    counter.record(0)
    counter.record(4)
    assert counter.count(4) == 2
    assert counter.count(5) == 0


def test_bucket_width_one_is_exact_sliding_window() -> None:
    counter = SlidingWindowRateCounter(window_size=3, bucket_count=3)
    for t in range(5):
        counter.record(t)
    assert counter.count(4) == 3
    assert counter.bucket_snapshot() == [(2, 1), (3, 1), (4, 1)]


def test_try_record_enforces_limit() -> None:
    counter = make_counter()
    assert counter.try_record(0, limit=2) is True
    assert counter.try_record(1, limit=2) is True
    assert counter.try_record(2, limit=2) is False
    assert counter.count(2) == 2
    # Once the earliest bucket expires capacity frees up again.
    assert counter.try_record(10, limit=2) is True
    assert counter.count(10) == 1


def test_try_record_with_count_and_zero_limit() -> None:
    counter = make_counter()
    assert counter.try_record(0, limit=5, count=5) is True
    assert counter.try_record(0, limit=5, count=1) is False
    assert counter.try_record(0, limit=0) is False
    assert counter.count(0) == 5


def test_results_are_deterministic() -> None:
    events = [(0, 1), (1, 2), (5, 1), (9, 3), (11, 1), (17, 2)]

    def run() -> list[int]:
        counter = make_counter()
        return [counter.record(t, n) for t, n in events]

    assert run() == run() == [1, 3, 4, 7, 5, 6]


@pytest.mark.parametrize(
    ("window_size", "bucket_count", "error"),
    [
        (0, 1, ValueError),
        (-10, 5, ValueError),
        (10, 0, ValueError),
        (10, 3, ValueError),
        (10.0, 5, TypeError),
        (10, "5", TypeError),
        (True, 1, TypeError),
    ],
)
def test_invalid_constructor_arguments(
    window_size: object, bucket_count: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        SlidingWindowRateCounter(window_size, bucket_count)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("timestamp", "error"),
    [(-1, ValueError), (1.5, TypeError), ("3", TypeError), (None, TypeError), (False, TypeError)],
)
def test_invalid_timestamp(timestamp: object, error: type[Exception]) -> None:
    counter = make_counter()
    with pytest.raises(error):
        counter.record(timestamp)  # type: ignore[arg-type]
    with pytest.raises(error):
        counter.count(timestamp)  # type: ignore[arg-type]


@pytest.mark.parametrize(("count", "error"), [(0, ValueError), (-2, ValueError), (1.0, TypeError)])
def test_invalid_record_count(count: object, error: type[Exception]) -> None:
    counter = make_counter()
    with pytest.raises(error):
        counter.record(0, count)  # type: ignore[arg-type]
    assert counter.count(0) == 0


def test_timestamp_going_backwards_is_rejected_without_mutation() -> None:
    counter = make_counter()
    counter.record(5)
    with pytest.raises(ValueError, match="earlier"):
        counter.record(4)
    with pytest.raises(ValueError, match="earlier"):
        counter.count(4)
    assert counter.count(5) == 1


@pytest.mark.parametrize(
    ("limit", "count", "error"),
    [(-1, 1, ValueError), (2.0, 1, TypeError), (2, 0, ValueError), (2, "1", TypeError)],
)
def test_try_record_invalid_arguments(limit: object, count: object, error: type[Exception]) -> None:
    counter = make_counter()
    with pytest.raises(error):
        counter.try_record(0, limit, count)  # type: ignore[arg-type]
    assert counter.count(0) == 0
