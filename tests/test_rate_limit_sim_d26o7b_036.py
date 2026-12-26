import pytest

from repo_ready.rate_limit_sim_d26o7b_036 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


def _readmit_after_retry(limiter_factory, prefix, timestamp):
    """Deny at ``timestamp``, then check the request is admitted at now + retry."""
    limiter = limiter_factory()
    for t in prefix:
        limiter.request(t)
    denied = limiter.request(timestamp)
    assert not denied.allowed
    assert denied.retry_after_s > 0.0
    retry_time = timestamp + denied.retry_after_s
    return limiter.request(retry_time), denied


# --- C1: explicit float timestamps, no wall clock ---------------------------


def test_token_bucket_uses_only_supplied_timestamps(monkeypatch):
    import time

    def boom(*_args, **_kwargs):
        raise AssertionError("wall clock must not be read")

    monkeypatch.setattr(time, "time", boom)
    monkeypatch.setattr(time, "monotonic", boom)
    bucket = TokenBucket(1.0, 1.0)
    assert bucket.request(0.0).allowed
    assert not bucket.request(0.0).allowed


# --- C4: burst absorption ----------------------------------------------------


def test_token_bucket_absorbs_burst_up_to_capacity():
    bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
    decisions = [bucket.request(0.0) for _ in range(7)]
    assert [d.allowed for d in decisions] == [True] * 5 + [False] * 2


def test_token_bucket_burst_is_capped_after_idle_period():
    bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
    for _ in range(3):
        bucket.request(0.0)
    # A long idle period refills only up to capacity, not beyond it.
    decisions = [bucket.request(1000.0) for _ in range(4)]
    assert [d.allowed for d in decisions] == [True, True, True, False]


def test_sliding_window_absorbs_burst_up_to_limit():
    limiter = SlidingWindowCounter(limit=4, window_s=10.0)
    decisions = [limiter.request(0.0) for _ in range(6)]
    assert [d.allowed for d in decisions] == [True] * 4 + [False] * 2


def test_sliding_window_previous_window_weighted_by_overlap():
    limiter = SlidingWindowCounter(limit=10, window_s=10.0)
    for _ in range(10):
        assert limiter.request(9.0).allowed
    # Halfway into the next window, 10 * 0.5 = 5 from the previous window
    # still counts, so 5 more requests fit and the sixth is denied.
    results = [limiter.request(15.0).allowed for _ in range(6)]
    assert results == [True] * 5 + [False]


def test_sliding_window_previous_window_fully_expires():
    limiter = SlidingWindowCounter(limit=3, window_s=10.0)
    for _ in range(3):
        limiter.request(0.0)
    assert not limiter.request(5.0).allowed
    # Two full windows later nothing from the first window still counts.
    assert all(limiter.request(20.0).allowed for _ in range(3))


# --- C4: refill precision ----------------------------------------------------


def test_ten_refills_of_one_tenth_give_one_whole_token():
    bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
    assert bucket.request(0.0).allowed
    # Ten refills of 0.1 tokens each must sum to exactly one whole token.
    for i in range(1, 10):
        assert not bucket.request(i * 0.1).allowed
    assert bucket.request(1.0).allowed


def test_refill_rate_of_point_one_gives_exact_token_at_ten_seconds():
    bucket = TokenBucket(rate_per_s=0.1, capacity=2.0)
    bucket.request(0.0)
    bucket.request(0.0)
    assert not bucket.request(9.999).allowed
    assert bucket.request(10.0).allowed


@pytest.mark.parametrize("rate", [0.3, 1.1])
def test_retry_after_is_readmitted_at_non_dyadic_rates(rate):
    result, denied = _readmit_after_retry(
        lambda: TokenBucket(rate_per_s=rate, capacity=1.0), [0.0], 0.0
    )
    assert result.allowed


@pytest.mark.parametrize("rate", [0.3, 1.1, 0.7])
@pytest.mark.parametrize("base", [0.0, 1.0e9, 1.7e9 + 0.1, 123456789.123])
def test_retry_after_readmits_at_large_timestamps(rate, base):
    result, denied = _readmit_after_retry(
        lambda: TokenBucket(rate_per_s=rate, capacity=1.0, start_time=base),
        [base],
        base,
    )
    assert result.allowed
    assert denied.retry_after_s > 0.0


def test_sliding_window_retry_after_readmits_at_large_timestamps():
    base = 1.7e9 + 0.3
    result, denied = _readmit_after_retry(
        lambda: SlidingWindowCounter(limit=2, window_s=0.3, start_time=base),
        [base, base],
        base,
    )
    assert result.allowed
    assert denied.retry_after_s > 0.0


# --- C4: retry-after computation ---------------------------------------------


def test_denied_request_never_reports_zero_wait():
    bucket = TokenBucket(rate_per_s=1000.0, capacity=1.0)
    bucket.request(0.0)
    denied = bucket.request(0.0)
    assert not denied.allowed
    assert denied.retry_after_s > 0.0


def test_token_bucket_retry_after_matches_refill_time():
    bucket = TokenBucket(rate_per_s=0.5, capacity=1.0)
    bucket.request(0.0)
    denied = bucket.request(0.5)
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(1.5)
    assert bucket.request(0.5 + denied.retry_after_s).allowed


def test_token_bucket_retry_after_accounts_for_partial_tokens():
    bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
    bucket.request(0.0)
    bucket.request(0.0)
    denied = bucket.request(0.25)  # 0.5 tokens refilled, 0.5 short
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(0.25)


def test_allowed_request_reports_zero_retry_after():
    decision = TokenBucket(1.0, 1.0).request(0.0)
    assert decision.allowed
    assert decision.retry_after_s == 0.0


def test_sliding_window_retry_after_points_at_expiry_of_previous_window():
    limiter = SlidingWindowCounter(limit=2, window_s=10.0)
    limiter.request(0.0)
    limiter.request(0.0)
    denied = limiter.request(10.0)
    assert not denied.allowed
    # Admissions from window [0, 10) decay linearly; one slot frees at t = 15.
    assert denied.retry_after_s == pytest.approx(5.0)
    assert limiter.request(10.0 + denied.retry_after_s).allowed


def test_sliding_window_retry_after_when_next_window_is_saturated():
    limiter = SlidingWindowCounter(limit=2, window_s=10.0)
    assert limiter.request(10.0).allowed
    assert limiter.request(10.0).allowed
    denied = limiter.request(10.0)
    assert not denied.allowed
    # At t=20 the two admissions roll into the previous window and still
    # fill the limit; they decay to one free slot at t=25.
    assert denied.retry_after_s == pytest.approx(15.0)
    assert limiter.request(10.0 + denied.retry_after_s).allowed


# --- Decision outputs: remaining tokens ---------------------------------------


def test_token_bucket_reports_remaining_tokens():
    bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
    assert bucket.request(0.0).remaining == pytest.approx(2.0)
    assert bucket.request(0.0).remaining == pytest.approx(1.0)
    assert bucket.request(0.0).remaining == pytest.approx(0.0)
    denied = bucket.request(0.0)
    assert denied.remaining == pytest.approx(0.0)


# --- Trace simulation and aggregate stats (C2) -------------------------------


def test_simulate_trace_bursty_stats():
    bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
    trace = [0.0, 0.0, 0.0, 0.0, 5.0, 5.0]
    result = simulate_trace(bucket, trace)
    assert [d.allowed for d in result.decisions] == [True, True, False, False, True, True]
    assert result.total == 6
    assert result.allowed == 4
    assert result.denied == 2
    assert result.rejection_rate == pytest.approx(2 / 6)
    assert result.decisions[2].retry_after_s == pytest.approx(1.0)


def test_simulate_trace_empty_trace_has_zero_rejection_rate():
    result = simulate_trace(TokenBucket(1.0, 1.0), [])
    assert result.total == 0
    assert result.rejection_rate == 0.0
    assert result.decisions == ()


def test_simulate_trace_with_sliding_window():
    limiter = SlidingWindowCounter(limit=2, window_s=1.0)
    result = simulate_trace(limiter, [0.0, 0.1, 0.2, 1.5])
    assert [d.allowed for d in result.decisions] == [True, True, False, True]
    assert result.denied == 1


def test_simulate_trace_is_deterministic():
    trace = [0.0, 0.05, 0.05, 0.4, 0.4, 0.4, 2.0]
    first = simulate_trace(TokenBucket(3.0, 2.0), trace)
    second = simulate_trace(TokenBucket(3.0, 2.0), trace)
    assert first == second


# --- C3: invalid parameters and inputs fail closed ----------------------------


@pytest.mark.parametrize("rate", [0.0, -1.0, float("nan"), float("inf"), True, "1"])
def test_token_bucket_rejects_invalid_rate(rate):
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=rate, capacity=1.0)


@pytest.mark.parametrize("capacity", [0.0, -2.0, 0.5, float("nan"), float("inf"), None])
def test_token_bucket_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        TokenBucket(rate_per_s=1.0, capacity=capacity)


@pytest.mark.parametrize("limit", [0.0, -1.0, 0.5, float("nan")])
def test_sliding_window_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=limit, window_s=1.0)


@pytest.mark.parametrize("window", [0.0, -1.0, float("nan"), float("inf")])
def test_sliding_window_rejects_invalid_window(window):
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=1.0, window_s=window)


@pytest.mark.parametrize("start", [float("nan"), float("-inf")])
def test_constructors_reject_non_finite_start_time(start):
    with pytest.raises(ValueError):
        TokenBucket(1.0, 1.0, start_time=start)
    with pytest.raises(ValueError):
        SlidingWindowCounter(1.0, 1.0, start_time=start)


def test_token_bucket_rejects_decreasing_timestamp():
    bucket = TokenBucket(1.0, 1.0)
    bucket.request(5.0)
    with pytest.raises(ValueError):
        bucket.request(4.9)


def test_sliding_window_rejects_decreasing_timestamp():
    limiter = SlidingWindowCounter(1.0, 1.0)
    limiter.request(5.0)
    with pytest.raises(ValueError):
        limiter.request(4.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, "1.0"])
def test_request_rejects_non_finite_timestamp(bad):
    with pytest.raises(ValueError):
        TokenBucket(1.0, 1.0).request(bad)


def test_rejected_timestamp_does_not_change_state():
    bucket = TokenBucket(1.0, 1.0)
    bucket.request(0.0)
    with pytest.raises(ValueError):
        bucket.request(float("nan"))
    with pytest.raises(ValueError):
        bucket.request(-1.0)
    assert bucket.request(1.0).allowed


def test_simulate_trace_rejects_non_monotonic_trace_before_processing():
    bucket = TokenBucket(1.0, 1.0)
    with pytest.raises(ValueError):
        simulate_trace(bucket, [0.0, 2.0, 1.0])
    # Nothing was processed, so the bucket is still full.
    assert bucket.request(0.0).allowed


def test_simulate_trace_rejects_non_finite_timestamp():
    with pytest.raises(ValueError):
        simulate_trace(TokenBucket(1.0, 1.0), [0.0, float("inf")])


