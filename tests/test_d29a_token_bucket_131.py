import dataclasses
import unittest
from fractions import Fraction

from repo_ready.d29a_token_bucket_131 import (
    AcquireResult,
    BucketSpec,
    BucketState,
    ReplayResult,
    TokenBucketLimiter,
    replay_requests,
)


def limiter(capacity=3, refill=1, period=1000, overrides=None):
    return TokenBucketLimiter(BucketSpec(capacity, refill, period), overrides)


class TestBucketSpec(unittest.TestCase):
    def test_valid_spec_and_rate(self):
        spec = BucketSpec(capacity=5, refill_tokens=2, refill_period_ms=1000)
        self.assertEqual(spec.rate, Fraction(2, 1000))

    def test_is_frozen(self):
        spec = BucketSpec(1, 1, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.capacity = 2  # type: ignore[misc]

    def test_capacity_below_one_rejected(self):
        with self.assertRaises(ValueError):
            BucketSpec(0, 1, 1)

    def test_refill_tokens_below_one_rejected(self):
        with self.assertRaises(ValueError):
            BucketSpec(1, 0, 1)

    def test_refill_period_below_one_rejected(self):
        with self.assertRaises(ValueError):
            BucketSpec(1, 1, 0)

    def test_float_rejected(self):
        with self.assertRaises(TypeError):
            BucketSpec(1.0, 1, 1)  # type: ignore[arg-type]

    def test_bool_rejected(self):
        with self.assertRaises(TypeError):
            BucketSpec(True, 1, 1)  # type: ignore[arg-type]

    def test_huge_int_accepted_without_overflow(self):
        spec = BucketSpec(10**400, 1, 1)
        self.assertEqual(spec.capacity, 10**400)


class TestAcquire(unittest.TestCase):
    def test_burst_up_to_capacity_then_denied(self):
        lim = limiter(capacity=3)
        results = [lim.try_acquire("a", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results], [2, 1, 0, 0])

    def test_denied_result_reports_retry_after(self):
        lim = limiter(capacity=1, refill=1, period=1000)
        lim.try_acquire("a", 0)
        denied = lim.try_acquire("a", 0)
        self.assertEqual(denied, AcquireResult("a", False, 0, 1000))

    def test_refill_restores_tokens_after_period(self):
        lim = limiter(capacity=1, refill=1, period=1000)
        lim.try_acquire("a", 0)
        self.assertFalse(lim.try_acquire("a", 999).allowed)
        self.assertTrue(lim.try_acquire("a", 1000).allowed)

    def test_refill_never_exceeds_capacity(self):
        lim = limiter(capacity=2, refill=1, period=10)
        lim.try_acquire("a", 0)
        self.assertEqual(lim.available("a", 10_000), 2)

    def test_fractional_refill_accumulates_exactly(self):
        # 1 token per 3 ms: after 2 ms no token, after 3 ms one token.
        lim = limiter(capacity=1, refill=1, period=3)
        lim.try_acquire("a", 0)
        self.assertEqual(lim.try_acquire("a", 2).retry_after_ms, 1)
        self.assertTrue(lim.try_acquire("a", 3).allowed)

    def test_cost_takes_multiple_tokens(self):
        lim = limiter(capacity=5)
        r = lim.try_acquire("a", 0, cost=3)
        self.assertEqual((r.allowed, r.remaining), (True, 2))
        r = lim.try_acquire("a", 0, cost=3)
        self.assertEqual((r.allowed, r.remaining), (False, 2))
        self.assertEqual(r.retry_after_ms, 1000)

    def test_keys_are_independent(self):
        lim = limiter(capacity=1)
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertFalse(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("b", 0).allowed)

    def test_per_key_override_sets_own_ceiling(self):
        lim = limiter(capacity=1, overrides={"vip": BucketSpec(3, 1, 1000)})
        self.assertEqual(lim.available("vip", 0), 3)
        self.assertEqual(lim.available("other", 0), 1)

    def test_result_is_frozen_dataclass(self):
        r = limiter().try_acquire("a", 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.allowed = False  # type: ignore[misc]

    def test_time_zero_and_large_now_accepted(self):
        lim = limiter()
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("a", 10**30).allowed)


class TestWaitAndAvailable(unittest.TestCase):
    def test_wait_zero_when_available(self):
        self.assertEqual(limiter().wait_time_ms("a", 0), 0)

    def test_wait_time_rounds_up(self):
        lim = limiter(capacity=1, refill=1, period=3)
        lim.try_acquire("a", 0)
        self.assertEqual(lim.wait_time_ms("a", 0), 3)
        self.assertEqual(lim.wait_time_ms("a", 1), 2)

    def test_wait_time_for_multiple_tokens(self):
        lim = limiter(capacity=4, refill=2, period=1000)
        lim.try_acquire("a", 0, cost=4)
        self.assertEqual(lim.wait_time_ms("a", 0, cost=3), 1500)

    def test_wait_time_does_not_mutate(self):
        lim = limiter(capacity=1)
        lim.try_acquire("a", 0)
        lim.wait_time_ms("a", 500)
        self.assertEqual(lim.snapshot(), (BucketState("a", 0, 0),))

    def test_available_does_not_mutate(self):
        lim = limiter(capacity=2, refill=1, period=10)
        lim.try_acquire("a", 0)
        self.assertEqual(lim.available("a", 10), 2)
        self.assertEqual(lim.snapshot(), (BucketState("a", 1, 0),))

    def test_wait_for_cost_above_capacity_rejected(self):
        with self.assertRaises(ValueError):
            limiter(capacity=2).wait_time_ms("a", 0, cost=3)


class TestSnapshot(unittest.TestCase):
    def test_empty_limiter_snapshot_is_empty_tuple(self):
        self.assertEqual(limiter().snapshot(), ())

    def test_snapshot_sorted_by_key(self):
        lim = limiter()
        for k in ["zeta", "alpha", "mid"]:
            lim.try_acquire(k, 0)
        self.assertEqual([s.key for s in lim.snapshot()], ["alpha", "mid", "zeta"])


class TestInvalidInput(unittest.TestCase):
    def setUp(self):
        self.lim = limiter(capacity=3)

    def test_key_must_be_str(self):
        with self.assertRaises(TypeError):
            self.lim.try_acquire(["a"], 0)  # type: ignore[arg-type]

    def test_key_must_be_non_empty(self):
        with self.assertRaises(ValueError):
            self.lim.try_acquire("", 0)

    def test_now_must_be_int(self):
        with self.assertRaises(TypeError):
            self.lim.try_acquire("a", 1.0)  # type: ignore[arg-type]

    def test_now_bool_rejected(self):
        with self.assertRaises(TypeError):
            self.lim.try_acquire("a", True)  # type: ignore[arg-type]

    def test_now_negative_rejected(self):
        with self.assertRaises(ValueError):
            self.lim.try_acquire("a", -1)

    def test_cost_must_be_int(self):
        with self.assertRaises(TypeError):
            self.lim.try_acquire("a", 0, cost="1")  # type: ignore[arg-type]

    def test_cost_zero_rejected(self):
        with self.assertRaises(ValueError):
            self.lim.try_acquire("a", 0, cost=0)

    def test_cost_above_capacity_rejected(self):
        with self.assertRaises(ValueError):
            self.lim.try_acquire("a", 0, cost=4)

    def test_time_going_backwards_rejected(self):
        self.lim.try_acquire("a", 100)
        with self.assertRaises(ValueError):
            self.lim.try_acquire("b", 99)

    def test_peek_with_backwards_time_rejected(self):
        self.lim.try_acquire("a", 100)
        with self.assertRaises(ValueError):
            self.lim.available("a", 50)

    def test_rejected_call_does_not_change_state(self):
        self.lim.try_acquire("a", 0)
        before = self.lim.snapshot()
        with self.assertRaises(ValueError):
            self.lim.try_acquire("a", 0, cost=99)
        self.assertEqual(self.lim.snapshot(), before)

    def test_constructor_spec_type_checked(self):
        with self.assertRaises(TypeError):
            TokenBucketLimiter((3, 1, 1))  # type: ignore[arg-type]

    def test_constructor_overrides_type_checked(self):
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(1, 1, 1), overrides=[("a", BucketSpec(1, 1, 1))])  # type: ignore[arg-type]

    def test_constructor_override_value_type_checked(self):
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(1, 1, 1), overrides={"a": (1, 1, 1)})  # type: ignore[dict-item]

    def test_constructor_override_key_checked(self):
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(1, 1, 1), overrides={1: BucketSpec(1, 1, 1)})  # type: ignore[dict-item]


class TestReplay(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self):
        self.assertEqual(replay_requests([], BucketSpec(1, 1, 1)), ())

    def test_processing_order_is_time_then_key_then_position(self):
        records = [
            {"key": "b", "at_ms": 5},
            {"key": "a", "at_ms": 5},
            {"key": "a", "at_ms": 0},
            {"key": "a", "at_ms": 5},
        ]
        out = replay_requests(records, BucketSpec(10, 1, 1000))
        self.assertEqual(
            [(r.at_ms, r.key, r.index) for r in out],
            [(0, "a", 2), (5, "a", 1), (5, "a", 3), (5, "b", 0)],
        )

    def test_replay_matches_direct_calls(self):
        spec = BucketSpec(2, 1, 100)
        records = [{"key": "a", "at_ms": t} for t in (0, 0, 0, 50, 100)]
        out = replay_requests(records, spec)
        direct = TokenBucketLimiter(spec)
        expected = [direct.try_acquire("a", t).allowed for t in (0, 0, 0, 50, 100)]
        self.assertEqual([r.allowed for r in out], expected)
        self.assertIsInstance(out[0], ReplayResult)

    def test_cost_defaults_to_one(self):
        out = replay_requests([{"key": "a", "at_ms": 0}], BucketSpec(1, 1, 1))
        self.assertEqual(out[0].cost, 1)

    def test_overrides_apply(self):
        out = replay_requests(
            [{"key": "v", "at_ms": 0}, {"key": "v", "at_ms": 0}],
            BucketSpec(1, 1, 1000),
            {"v": BucketSpec(2, 1, 1000)},
        )
        self.assertEqual([r.allowed for r in out], [True, True])

    def test_record_must_be_mapping(self):
        with self.assertRaises(TypeError):
            replay_requests([("a", 0)], BucketSpec(1, 1, 1))  # type: ignore[list-item]

    def test_missing_field_rejected(self):
        with self.assertRaises(ValueError):
            replay_requests([{"key": "a"}], BucketSpec(1, 1, 1))

    def test_unknown_field_rejected(self):
        with self.assertRaises(ValueError):
            replay_requests([{"key": "a", "at_ms": 0, "extra": 1}], BucketSpec(1, 1, 1))

    def test_bad_key_type_rejected(self):
        with self.assertRaises(TypeError):
            replay_requests([{"key": ["a"], "at_ms": 0}], BucketSpec(1, 1, 1))

    def test_bad_time_type_rejected(self):
        with self.assertRaises(TypeError):
            replay_requests([{"key": "a", "at_ms": "0"}], BucketSpec(1, 1, 1))

    def test_bad_cost_rejected(self):
        with self.assertRaises(ValueError):
            replay_requests([{"key": "a", "at_ms": 0, "cost": 0}], BucketSpec(1, 1, 1))

    def test_one_bad_record_rejects_whole_batch_before_applying(self):
        with self.assertRaises(ValueError):
            replay_requests(
                [{"key": "a", "at_ms": 0}, {"key": "a"}], BucketSpec(1, 1, 1)
            )

    def test_string_records_rejected(self):
        with self.assertRaises(TypeError):
            replay_requests("abc", BucketSpec(1, 1, 1))  # type: ignore[arg-type]

    def test_non_iterable_records_rejected(self):
        with self.assertRaises(TypeError):
            replay_requests(5, BucketSpec(1, 1, 1))  # type: ignore[arg-type]

    def test_spec_must_be_bucket_spec(self):
        with self.assertRaises(TypeError):
            replay_requests([], {"capacity": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
