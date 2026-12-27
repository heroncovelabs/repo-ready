import dataclasses
import math

import pytest

from repo_ready.rate_limit_sim_d27n2_050 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


# ---------- token bucket: burst absorption ----------

def test_full_bucket_absorbs_burst_up_to_capacity():
    result = simulate_token_bucket([0.0, 0.0, 0.0, 0.0], rate=1.0, capacity=3)
    assert [d.allowed for d in result.decisions] == [True, True, True, False]
    assert [d.remaining for d in result.decisions] == [2.0, 1.0, 0.0, 0.0]


def test_denied_burst_request_reports_wait_for_one_token():
    result = simulate_token_bucket([0.0, 0.0, 0.0, 0.0], rate=1.0, capacity=3)
    denied = result.decisions[3]
    assert denied.retry_after_s == pytest.approx(1.0)
    assert result.decisions[0].retry_after_s == 0.0


def test_weighted_cost_consumes_multiple_tokens():
    result = simulate_token_bucket([(0.0, 2.0), (0.0, 2.0)], rate=1.0, capacity=3)
    assert [d.allowed for d in result.decisions] == [True, False]
    assert result.decisions[0].remaining == pytest.approx(1.0)
    assert result.decisions[1].retry_after_s == pytest.approx(1.0)


def test_cost_larger_than_capacity_is_rejected_with_value_error():
    bucket = TokenBucket(rate=1.0, capacity=3)
    with pytest.raises(ValueError):
        bucket.request(0.0, cost=4.0)


# ---------- token bucket: refill precision ----------

def test_refill_is_exact_between_timestamps():
    result = simulate_token_bucket(
        [0.0, 0.0, 0.25, 0.5], rate=2.0, capacity=2
    )
    assert [d.allowed for d in result.decisions] == [True, True, False, True]
    denied = result.decisions[2]
    # 0.5 tokens available at t=0.25, need 0.5 more at rate 2/s -> 0.25 s.
    assert denied.retry_after_s == pytest.approx(0.25)
    assert denied.remaining == pytest.approx(0.5)
    assert result.decisions[3].remaining == pytest.approx(0.0)


def test_refill_is_capped_at_capacity():
    bucket = TokenBucket(rate=10.0, capacity=2)
    bucket.request(0.0)
    bucket.request(0.0)
    decision = bucket.request(1000.0)
    assert decision.allowed
    assert decision.remaining == pytest.approx(1.0)


def test_bucket_starts_full():
    assert TokenBucket(rate=1.0, capacity=5).tokens == 5.0


def test_token_bucket_decision_is_frozen():
    decision = TokenBucket(rate=1.0, capacity=1).request(0.0)
    assert isinstance(decision, Decision)
    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.allowed = False  # type: ignore[misc]


# ---------- sliding window counter ----------

def test_window_admits_up_to_limit_then_denies():
    result = simulate_sliding_window([0.0, 1.0, 2.0], limit=2, window_s=10.0)
    assert [d.allowed for d in result.decisions] == [True, True, False]
    assert [d.remaining for d in result.decisions] == [1.0, 0.0, 0.0]


def test_retry_after_is_time_until_oldest_admission_leaves_window():
    result = simulate_sliding_window([0.0, 1.0, 2.0], limit=2, window_s=10.0)
    assert result.decisions[2].retry_after_s == pytest.approx(8.0)


def test_window_is_half_open_on_the_left():
    # At t=10 the request at t=0 is outside (0, 10], so the slot is free.
    result = simulate_sliding_window([0.0, 5.0, 10.0], limit=2, window_s=10.0)
    assert [d.allowed for d in result.decisions] == [True, True, True]
    assert result.decisions[2].remaining == pytest.approx(0.0)


def test_denied_requests_are_not_recorded():
    counter = SlidingWindowCounter(limit=1, window_s=10.0)
    assert counter.request(0.0).allowed
    assert not counter.request(1.0).allowed
    # Only the admission at t=0 counts; it expires at t=10.
    assert counter.request(10.0).allowed


# ---------- aggregate statistics ----------

def test_aggregate_stats_for_mixed_trace():
    result = simulate_token_bucket([0.0, 0.0, 0.0, 0.0], rate=1.0, capacity=3)
    assert isinstance(result, SimulationResult)
    assert result.total == 4
    assert result.allowed == 3
    assert result.rejected == 1
    assert result.rejection_rate == pytest.approx(0.25)
    assert result.max_retry_after_s == pytest.approx(1.0)


def test_empty_trace_has_zero_stats():
    result = simulate_sliding_window([], limit=1, window_s=1.0)
    assert result.decisions == ()
    assert result.total == 0
    assert result.rejected == 0
    assert result.rejection_rate == 0.0
    assert result.max_retry_after_s == 0.0


def test_all_allowed_trace_has_no_retry_after():
    result = simulate_sliding_window([0.0, 20.0], limit=1, window_s=10.0)
    assert result.rejected == 0
    assert result.max_retry_after_s == 0.0


# ---------- invalid parameters and traces ----------

@pytest.mark.parametrize("rate", [0, -1.0, math.nan, math.inf, True, "1"])
def test_token_bucket_rejects_bad_rate(rate):
    with pytest.raises(ValueError):
        TokenBucket(rate=rate, capacity=1)


@pytest.mark.parametrize("capacity", [0, -3, 1.5, True])
def test_token_bucket_rejects_bad_capacity(capacity):
    with pytest.raises(ValueError):
        TokenBucket(rate=1.0, capacity=capacity)


@pytest.mark.parametrize("window_s", [0, -1.0, math.nan, math.inf])
def test_window_rejects_bad_window(window_s):
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=1, window_s=window_s)


@pytest.mark.parametrize("limit", [0, -1, 2.0, False])
def test_window_rejects_bad_limit(limit):
    with pytest.raises(ValueError):
        SlidingWindowCounter(limit=limit, window_s=1.0)


@pytest.mark.parametrize("cost", [0, -1.0, math.nan])
def test_bucket_rejects_bad_cost(cost):
    with pytest.raises(ValueError):
        TokenBucket(rate=1.0, capacity=1).request(0.0, cost=cost)


def test_non_monotonic_token_bucket_trace_fails_closed():
    with pytest.raises(ValueError):
        simulate_token_bucket([1.0, 0.5], rate=1.0, capacity=1)


def test_non_monotonic_window_trace_fails_closed():
    with pytest.raises(ValueError):
        simulate_sliding_window([2.0, 1.0], limit=5, window_s=1.0)


@pytest.mark.parametrize("stamp", [-0.1, math.nan, math.inf, None, "1.0"])
def test_invalid_timestamps_are_rejected(stamp):
    with pytest.raises(ValueError):
        simulate_sliding_window([stamp], limit=1, window_s=1.0)
    with pytest.raises(ValueError):
        simulate_token_bucket([stamp], rate=1.0, capacity=1)


def test_malformed_token_bucket_entry_is_rejected():
    with pytest.raises(ValueError):
        simulate_token_bucket([(0.0, 1.0, 2.0)], rate=1.0, capacity=1)


def test_decrease_after_a_refused_window_request_is_rejected():
    counter = SlidingWindowCounter(limit=1, window_s=10.0)
    assert counter.request(0.0).allowed
    assert not counter.request(5.0).allowed
    with pytest.raises(ValueError):
        counter.request(3.0)


# ---------- awkward ordinary inputs ----------

def test_empty_token_bucket_trace_has_zero_stats():
    result = simulate_token_bucket([], rate=1.0, capacity=1)
    assert result.decisions == ()
    assert result.total == 0
    assert result.allowed == 0
    assert result.rejection_rate == 0.0


def test_refused_token_bucket_request_does_not_consume_tokens():
    bucket = TokenBucket(rate=1.0, capacity=1)
    assert bucket.request(0.0).allowed
    refused = bucket.request(0.5)
    assert not refused.allowed
    assert refused.retry_after_s == pytest.approx(0.5)
    # Retrying exactly at the advertised time succeeds.
    retry = bucket.request(0.5 + refused.retry_after_s)
    assert retry.allowed
    assert retry.remaining == pytest.approx(0.0)


def test_cost_equal_to_capacity_is_allowed_on_full_bucket():
    decision = TokenBucket(rate=1.0, capacity=3).request(0.0, cost=3.0)
    assert decision.allowed
    assert decision.remaining == pytest.approx(0.0)


def test_failed_timestamp_check_leaves_token_bucket_state_unchanged():
    bucket = TokenBucket(rate=1.0, capacity=2)
    assert bucket.request(5.0).allowed
    with pytest.raises(ValueError):
        bucket.request(1.0)
    decision = bucket.request(5.0)
    assert decision.allowed
    assert decision.remaining == pytest.approx(0.0)


def test_first_and_last_entries_of_a_trace_are_reported_in_order():
    result = simulate_sliding_window([0.0, 1.0, 2.0, 3.0], limit=1, window_s=10.0)
    assert [d.timestamp for d in result.decisions] == [0.0, 1.0, 2.0, 3.0]
    assert result.decisions[0].allowed
    assert not result.decisions[-1].allowed
