import dataclasses

import pytest

from repo_ready.d30a_token_bucket_061 import (
    MILLI,
    AcquireResult,
    BucketRecord,
    MultiKeyTokenBucket,
    TokenBucketPolicy,
    estimate_wait_ms,
)


def make(capacity=5, rate=1, burst=None):
    return MultiKeyTokenBucket(TokenBucketPolicy(capacity, rate, burst))


# --- policy -----------------------------------------------------------------

def test_policy_defaults_burst_to_capacity():
    p = TokenBucketPolicy(capacity=4, refill_per_second=2)
    assert p.burst == 4
    assert p.capacity_milli == 4 * MILLI


def test_policy_accepts_explicit_burst_equal_to_capacity():
    assert TokenBucketPolicy(4, 1, burst=4).burst == 4


def test_policy_accepts_burst_of_one():
    assert TokenBucketPolicy(4, 1, burst=1).burst == 1


def test_policy_rejects_burst_above_capacity():
    with pytest.raises(ValueError, match="burst"):
        TokenBucketPolicy(4, 1, burst=5)


def test_policy_rejects_zero_capacity():
    with pytest.raises(ValueError, match="capacity"):
        TokenBucketPolicy(0, 1)


def test_policy_rejects_zero_refill():
    with pytest.raises(ValueError, match="refill_per_second"):
        TokenBucketPolicy(1, 0)


def test_policy_rejects_zero_burst():
    with pytest.raises(ValueError, match="burst"):
        TokenBucketPolicy(1, 1, burst=0)


def test_policy_rejects_negative_capacity():
    with pytest.raises(ValueError):
        TokenBucketPolicy(-1, 1)


def test_policy_rejects_float_capacity():
    with pytest.raises(TypeError, match="capacity"):
        TokenBucketPolicy(2.0, 1)


def test_policy_rejects_bool_capacity():
    with pytest.raises(TypeError, match="capacity"):
        TokenBucketPolicy(True, 1)


def test_policy_rejects_string_refill():
    with pytest.raises(TypeError, match="refill_per_second"):
        TokenBucketPolicy(1, "1")


def test_policy_rejects_none_capacity():
    with pytest.raises(TypeError):
        TokenBucketPolicy(None, 1)


def test_policy_rejects_bool_burst():
    with pytest.raises(TypeError, match="burst"):
        TokenBucketPolicy(4, 1, burst=True)


def test_policy_is_frozen():
    p = TokenBucketPolicy(1, 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.capacity = 9  # type: ignore[misc]


# --- record -----------------------------------------------------------------

def test_record_valid():
    r = BucketRecord("a", 0, 0)
    assert (r.key, r.level_milli, r.updated_ms) == ("a", 0, 0)


def test_record_rejects_empty_key():
    with pytest.raises(ValueError, match="key"):
        BucketRecord("", 0, 0)


def test_record_rejects_non_str_key():
    with pytest.raises(TypeError, match="key"):
        BucketRecord(["a"], 0, 0)  # type: ignore[arg-type]


def test_record_rejects_negative_level():
    with pytest.raises(ValueError, match="level_milli"):
        BucketRecord("a", -1, 0)


def test_record_rejects_float_level():
    with pytest.raises(TypeError, match="level_milli"):
        BucketRecord("a", 1.5, 0)  # type: ignore[arg-type]


def test_record_rejects_negative_time():
    with pytest.raises(ValueError, match="updated_ms"):
        BucketRecord("a", 0, -1)


def test_record_rejects_bool_time():
    with pytest.raises(TypeError, match="updated_ms"):
        BucketRecord("a", 0, False)


# --- estimate_wait_ms -------------------------------------------------------

def test_estimate_zero_when_covered():
    p = TokenBucketPolicy(3, 1)
    assert estimate_wait_ms(3 * MILLI, 3, p) == 0


def test_estimate_full_deficit_at_rate_one():
    p = TokenBucketPolicy(3, 1)
    assert estimate_wait_ms(0, 1, p) == 1000


def test_estimate_rounds_up_partial_milliseconds():
    p = TokenBucketPolicy(10, 3)
    # deficit 1000 milli-tokens at 3 milli-tokens per ms -> 334 ms
    assert estimate_wait_ms(0, 1, p) == 334


def test_estimate_rejects_level_above_capacity():
    p = TokenBucketPolicy(2, 1)
    with pytest.raises(ValueError, match="capacity"):
        estimate_wait_ms(3 * MILLI, 1, p)


def test_estimate_rejects_cost_above_burst():
    p = TokenBucketPolicy(5, 1, burst=2)
    with pytest.raises(ValueError, match="burst"):
        estimate_wait_ms(5 * MILLI, 3, p)


def test_estimate_rejects_non_policy():
    with pytest.raises(TypeError, match="policy"):
        estimate_wait_ms(0, 1, (1, 1))  # type: ignore[arg-type]


def test_estimate_rejects_float_cost():
    with pytest.raises(TypeError, match="cost"):
        estimate_wait_ms(0, 1.0, TokenBucketPolicy(2, 1))  # type: ignore[arg-type]


def test_estimate_rejects_zero_cost():
    with pytest.raises(ValueError, match="cost"):
        estimate_wait_ms(0, 0, TokenBucketPolicy(2, 1))


# --- limiter construction and keys -----------------------------------------

def test_limiter_rejects_non_policy():
    with pytest.raises(TypeError, match="policy"):
        MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]


def test_limiter_starts_empty():
    m = make()
    assert len(m) == 0
    assert m.keys() == ()


def test_keys_are_sorted_regardless_of_insertion_order():
    m = make()
    for k in ("zeta", "alpha", "mid"):
        m.try_acquire(k, now_ms=0)
    assert m.keys() == ("alpha", "mid", "zeta")


def test_keys_are_case_sensitive():
    m = make()
    m.try_acquire("A", now_ms=0)
    m.try_acquire("a", now_ms=0)
    assert len(m) == 2


# --- acquire ----------------------------------------------------------------

def test_new_key_starts_full_and_takes_one():
    m = make(capacity=3)
    r = m.try_acquire("k", now_ms=0)
    assert r == AcquireResult(key="k", allowed=True, cost=1, remaining=2, retry_after_ms=0)


def test_denies_when_empty_with_retry_hint():
    m = make(capacity=1, rate=2)
    m.try_acquire("k", now_ms=0)
    r = m.try_acquire("k", now_ms=0)
    assert r.allowed is False
    assert r.remaining == 0
    assert r.retry_after_ms == 500


def test_denied_attempt_does_not_consume():
    m = make(capacity=1, rate=1)
    m.try_acquire("k", now_ms=0)
    m.try_acquire("k", now_ms=0)
    m.try_acquire("k", now_ms=0)
    assert m.available("k", now_ms=0) == 0


def test_refill_restores_token_after_wait():
    m = make(capacity=1, rate=1)
    m.try_acquire("k", now_ms=0)
    assert m.try_acquire("k", now_ms=999).allowed is False
    assert m.try_acquire("k", now_ms=1000).allowed is True


def test_fractional_refill_accumulates_exactly():
    m = make(capacity=2, rate=1)
    m.try_acquire("k", cost=2, now_ms=0)
    # 3 refills of 333ms = 999 milli-tokens: not enough yet
    assert m.try_acquire("k", now_ms=999).allowed is False
    assert m.try_acquire("k", now_ms=1000).allowed is True


def test_refill_is_capped_at_capacity():
    m = make(capacity=3, rate=10)
    m.try_acquire("k", now_ms=0)
    assert m.available("k", now_ms=10_000_000) == 3


def test_burst_ceiling_rejects_oversized_cost():
    m = make(capacity=10, rate=1, burst=2)
    with pytest.raises(ValueError, match="burst"):
        m.try_acquire("k", cost=3, now_ms=0)


def test_burst_ceiling_allows_cost_equal_to_burst():
    m = make(capacity=10, rate=1, burst=2)
    assert m.try_acquire("k", cost=2, now_ms=0).allowed is True


def test_cost_greater_than_available_is_denied_with_wait():
    m = make(capacity=4, rate=1)
    m.try_acquire("k", cost=1, now_ms=0)  # 3 left
    r = m.try_acquire("k", cost=4, now_ms=0)
    assert r.allowed is False
    assert r.retry_after_ms == 1000


def test_cost_zero_rejected():
    with pytest.raises(ValueError, match="cost"):
        make().try_acquire("k", cost=0, now_ms=0)


def test_cost_negative_rejected():
    with pytest.raises(ValueError, match="cost"):
        make().try_acquire("k", cost=-1, now_ms=0)


def test_cost_bool_rejected():
    with pytest.raises(TypeError, match="cost"):
        make().try_acquire("k", cost=True, now_ms=0)


def test_cost_float_rejected():
    with pytest.raises(TypeError, match="cost"):
        make().try_acquire("k", cost=1.0, now_ms=0)  # type: ignore[arg-type]


def test_cost_default_is_one():
    m = make(capacity=2)
    assert m.try_acquire("k", now_ms=0).cost == 1


def test_now_ms_is_keyword_only():
    with pytest.raises(TypeError):
        make().try_acquire("k", 1, 0)  # type: ignore[misc]


def test_now_ms_required():
    with pytest.raises(TypeError):
        make().try_acquire("k")  # type: ignore[call-arg]


def test_now_ms_negative_rejected():
    with pytest.raises(ValueError, match="now_ms"):
        make().try_acquire("k", now_ms=-1)


def test_now_ms_float_rejected():
    with pytest.raises(TypeError, match="now_ms"):
        make().try_acquire("k", now_ms=1.0)  # type: ignore[arg-type]


def test_time_moving_backwards_rejected():
    m = make()
    m.try_acquire("k", now_ms=100)
    with pytest.raises(ValueError, match="earlier"):
        m.try_acquire("k", now_ms=99)


def test_backwards_time_is_per_key():
    m = make()
    m.try_acquire("a", now_ms=100)
    # a different key has its own clock, so an earlier time is fine
    assert m.try_acquire("b", now_ms=50).allowed is True


def test_same_time_twice_is_allowed():
    m = make(capacity=2)
    m.try_acquire("k", now_ms=5)
    assert m.try_acquire("k", now_ms=5).remaining == 0


def test_keys_are_isolated():
    m = make(capacity=1)
    assert m.try_acquire("a", now_ms=0).allowed is True
    assert m.try_acquire("a", now_ms=0).allowed is False
    assert m.try_acquire("b", now_ms=0).allowed is True


@pytest.mark.parametrize("bad", [None, 1, b"k", ("k",), ["k"], {"k": 1}])
def test_key_must_be_str(bad):
    with pytest.raises(TypeError, match="key"):
        make().try_acquire(bad, now_ms=0)  # type: ignore[arg-type]


def test_key_must_be_non_empty():
    with pytest.raises(ValueError, match="key"):
        make().try_acquire("", now_ms=0)


def test_rejected_bad_key_does_not_create_bucket():
    m = make()
    with pytest.raises(TypeError):
        m.try_acquire(["x"], now_ms=0)  # type: ignore[arg-type]
    assert len(m) == 0


def test_rejected_bad_cost_does_not_create_bucket():
    m = make(capacity=2, burst=1)
    with pytest.raises(ValueError):
        m.try_acquire("k", cost=2, now_ms=0)
    assert len(m) == 0


# --- available / wait_time --------------------------------------------------

def test_available_on_unknown_key_is_capacity():
    assert make(capacity=7).available("nobody", now_ms=0) == 7


def test_available_does_not_consume():
    m = make(capacity=2)
    m.available("k", now_ms=0)
    assert m.try_acquire("k", now_ms=0).remaining == 1


def test_available_rejects_bad_key():
    with pytest.raises(TypeError):
        make().available(3, now_ms=0)  # type: ignore[arg-type]


def test_wait_time_zero_when_allowed():
    m = make(capacity=2)
    assert m.wait_time_ms("k", now_ms=0) == 0


def test_wait_time_matches_retry_after():
    m = make(capacity=1, rate=4)
    m.try_acquire("k", now_ms=0)
    expected = m.wait_time_ms("k", now_ms=0)
    assert expected == 250
    assert m.try_acquire("k", now_ms=0).retry_after_ms == expected


def test_wait_time_does_not_consume_or_advance():
    m = make(capacity=1, rate=1)
    m.try_acquire("k", now_ms=0)
    m.wait_time_ms("k", now_ms=500)
    # would have been refilled to 0.5 at 500ms, still not enough at 999ms
    assert m.try_acquire("k", now_ms=999).allowed is False


def test_wait_time_uses_cost():
    m = make(capacity=4, rate=1)
    assert m.wait_time_ms("k", cost=4, now_ms=0) == 0
    m.try_acquire("k", cost=4, now_ms=0)
    assert m.wait_time_ms("k", cost=2, now_ms=0) == 2000


def test_wait_time_rejects_cost_above_burst():
    m = make(capacity=5, burst=2)
    with pytest.raises(ValueError, match="burst"):
        m.wait_time_ms("k", cost=3, now_ms=0)


def test_wait_time_rejects_bad_cost_type():
    with pytest.raises(TypeError, match="cost"):
        make().wait_time_ms("k", cost="1", now_ms=0)  # type: ignore[arg-type]


def test_wait_time_rejects_bad_key():
    with pytest.raises(ValueError, match="key"):
        make().wait_time_ms("", now_ms=0)


# --- export / load ----------------------------------------------------------

def test_export_empty():
    assert make().export_records() == ()


def test_export_sorted_by_key():
    m = make(capacity=3)
    m.try_acquire("b", now_ms=10)
    m.try_acquire("a", now_ms=20)
    records = m.export_records()
    assert [r.key for r in records] == ["a", "b"]
    assert records[0] == BucketRecord("a", 2 * MILLI, 20)
    assert records[1] == BucketRecord("b", 2 * MILLI, 10)


def test_export_then_load_round_trip_preserves_behaviour():
    m = make(capacity=2, rate=1)
    m.try_acquire("k", cost=2, now_ms=0)
    snapshot = m.export_records()
    n = make(capacity=2, rate=1)
    n.load_records(snapshot)
    assert n.try_acquire("k", now_ms=500).allowed is False
    assert n.try_acquire("k", now_ms=1000).allowed is True


def test_load_replaces_existing_state():
    m = make()
    m.try_acquire("old", now_ms=0)
    m.load_records([BucketRecord("new", 0, 0)])
    assert m.keys() == ("new",)


def test_load_accepts_empty_iterable():
    m = make()
    m.try_acquire("old", now_ms=0)
    m.load_records([])
    assert len(m) == 0


def test_load_accepts_generator():
    m = make()
    m.load_records(BucketRecord(k, 0, 0) for k in ("x", "y"))
    assert m.keys() == ("x", "y")


def test_load_rejects_non_record_item():
    m = make()
    with pytest.raises(TypeError, match="BucketRecord"):
        m.load_records([("a", 0, 0)])  # type: ignore[list-item]


def test_load_rejects_duplicate_keys():
    m = make()
    with pytest.raises(ValueError, match="duplicate"):
        m.load_records([BucketRecord("a", 0, 0), BucketRecord("a", 1, 0)])


def test_load_rejects_level_above_capacity():
    m = make(capacity=1)
    with pytest.raises(ValueError, match="capacity"):
        m.load_records([BucketRecord("a", 2 * MILLI, 0)])


def test_load_failure_keeps_previous_state():
    m = make()
    m.try_acquire("keep", now_ms=0)
    with pytest.raises(TypeError):
        m.load_records([BucketRecord("a", 0, 0), "bad"])  # type: ignore[list-item]
    assert m.keys() == ("keep",)


@pytest.mark.parametrize("bad", [None, 5, "abc", b"abc", {"a": 1}])
def test_load_rejects_non_iterable_or_mapping(bad):
    with pytest.raises(TypeError, match="records"):
        make().load_records(bad)  # type: ignore[arg-type]


def test_load_rejects_non_iterable_none_message():
    with pytest.raises(TypeError):
        make().load_records(None)  # type: ignore[arg-type]
