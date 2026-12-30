import dataclasses
import unittest

from repo_ready.d30a_token_bucket_041 import (
    AcquireResult,
    BucketConfig,
    KeyBucketSnapshot,
    MultiKeyTokenBucket,
    refill_state,
)


def cfg(**overrides) -> BucketConfig:
    base = dict(capacity=10, refill_amount=2, refill_interval=5)
    base.update(overrides)
    return BucketConfig(**base)


class TestBucketConfig(unittest.TestCase):
    def test_default_max_request_cost_is_capacity(self) -> None:
        self.assertEqual(cfg().effective_max_request_cost, 10)

    def test_explicit_max_request_cost(self) -> None:
        self.assertEqual(cfg(max_request_cost=3).effective_max_request_cost, 3)

    def test_max_request_cost_equal_to_capacity_allowed(self) -> None:
        self.assertEqual(cfg(max_request_cost=10).effective_max_request_cost, 10)

    def test_max_request_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cfg(max_request_cost=11)

    def test_capacity_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            cfg(capacity=0)

    def test_refill_amount_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            cfg(refill_amount=0)

    def test_refill_interval_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            cfg(refill_interval=0)

    def test_max_request_cost_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            cfg(max_request_cost=0)

    def test_rejects_float_capacity(self) -> None:
        with self.assertRaises(TypeError):
            cfg(capacity=10.0)

    def test_rejects_bool_refill_amount(self) -> None:
        with self.assertRaises(TypeError):
            cfg(refill_amount=True)

    def test_rejects_string_refill_interval(self) -> None:
        with self.assertRaises(TypeError):
            cfg(refill_interval="5")

    def test_rejects_non_int_max_request_cost(self) -> None:
        with self.assertRaises(TypeError):
            cfg(max_request_cost=[1])

    def test_is_frozen(self) -> None:
        c = cfg()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            c.capacity = 99  # type: ignore[misc]

    def test_equal_configs_compare_equal(self) -> None:
        self.assertEqual(cfg(), cfg())
        self.assertNotEqual(cfg(), cfg(capacity=11))


class TestRefillState(unittest.TestCase):
    def test_no_whole_interval_no_change(self) -> None:
        self.assertEqual(refill_state(3, 0, 4, cfg()), (3, 0))

    def test_whole_intervals_credit_tokens_and_advance_clock(self) -> None:
        # 12 ticks = 2 intervals -> +4 tokens; clock advances by 10 ticks.
        self.assertEqual(refill_state(3, 0, 12, cfg()), (7, 10))

    def test_partial_interval_carries_over(self) -> None:
        tokens, last = refill_state(0, 0, 7, cfg())
        self.assertEqual((tokens, last), (2, 5))
        # The remaining 2 ticks plus 3 more complete the next interval.
        self.assertEqual(refill_state(tokens, last, 10, cfg()), (4, 10))

    def test_refill_capped_at_capacity(self) -> None:
        self.assertEqual(refill_state(9, 0, 100, cfg()), (10, 100))

    def test_full_bucket_restarts_clock(self) -> None:
        self.assertEqual(refill_state(10, 0, 7, cfg()), (10, 7))

    def test_now_before_last_update_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill_state(1, 10, 5, cfg())

    def test_rejects_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            refill_state(-1, 0, 0, cfg())

    def test_rejects_float_now(self) -> None:
        with self.assertRaises(TypeError):
            refill_state(1, 0, 1.0, cfg())  # type: ignore[arg-type]

    def test_rejects_bool_tokens(self) -> None:
        with self.assertRaises(TypeError):
            refill_state(True, 0, 0, cfg())  # type: ignore[arg-type]

    def test_rejects_huge_now_without_overflow(self) -> None:
        big = 10**30
        self.assertEqual(refill_state(0, 0, big, cfg())[0], 10)


class TestConstruction(unittest.TestCase):
    def test_rejects_non_config(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]

    def test_config_property(self) -> None:
        c = cfg()
        self.assertIs(MultiKeyTokenBucket(c).config, c)

    def test_new_limiter_is_empty(self) -> None:
        self.assertEqual(len(MultiKeyTokenBucket(cfg())), 0)
        self.assertEqual(MultiKeyTokenBucket(cfg()).snapshot(0), ())


class TestTryAcquire(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        self.assertEqual(bucket.available("a", 0), 10)

    def test_allowed_consumes_tokens(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        result = bucket.try_acquire("a", 0, cost=4)
        self.assertEqual(result, AcquireResult("a", True, 4, 6, 0))
        self.assertEqual(bucket.available("a", 0), 6)

    def test_default_cost_is_one(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        self.assertEqual(bucket.try_acquire("a", 0).remaining, 9)

    def test_denied_reports_retry_after_and_keeps_tokens(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.try_acquire("a", 0, cost=10)
        result = bucket.try_acquire("a", 0, cost=1)
        self.assertFalse(result.allowed)
        self.assertEqual(result.remaining, 0)
        # One token needs one full interval (5 ticks) at 2 tokens per interval.
        self.assertEqual(result.retry_after, 5)
        self.assertEqual(bucket.available("a", 0), 0)

    def test_denied_request_still_advances_refill_clock(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(capacity=4, refill_amount=1, refill_interval=10))
        bucket.try_acquire("a", 0, cost=4)
        # Denied at tick 3: clock stays at 0 since no full interval has passed.
        self.assertFalse(bucket.try_acquire("a", 3, cost=1).allowed)
        self.assertEqual(bucket.available("a", 10), 1)

    def test_retry_after_is_exact_moment_tokens_appear(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.try_acquire("a", 0, cost=10)
        wait = bucket.try_acquire("a", 1, cost=3).retry_after
        # Need 3 tokens = 2 intervals from last update at tick 0 -> tick 10.
        self.assertEqual(wait, 9)
        self.assertFalse(bucket.try_acquire("a", 1 + wait - 1, cost=3).allowed)
        self.assertTrue(bucket.try_acquire("a", 1 + wait, cost=3).allowed)

    def test_keys_are_independent(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.try_acquire("a", 0, cost=10)
        self.assertTrue(bucket.try_acquire("b", 0, cost=10).allowed)
        self.assertEqual(len(bucket), 2)

    def test_cost_at_burst_ceiling_allowed(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(max_request_cost=3))
        self.assertTrue(bucket.try_acquire("a", 0, cost=3).allowed)

    def test_cost_above_burst_ceiling_rejected(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(max_request_cost=3))
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 0, cost=4)
        self.assertEqual(len(bucket), 0)

    def test_cost_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(cfg()).try_acquire("a", 0, cost=0)

    def test_negative_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(cfg()).try_acquire("a", 0, cost=-1)

    def test_float_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg()).try_acquire("a", 0, cost=1.0)  # type: ignore[arg-type]

    def test_bool_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg()).try_acquire("a", 0, cost=True)  # type: ignore[arg-type]

    def test_list_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg()).try_acquire("a", 0, cost=[1])  # type: ignore[arg-type]

    def test_huge_cost_rejected_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(cfg()).try_acquire("a", 0, cost=10**400)

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(cfg()).try_acquire("", 0)

    def test_non_str_key_rejected(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        for key in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    bucket.try_acquire(key, 0)  # type: ignore[arg-type]

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(cfg()).try_acquire("a", -1)

    def test_float_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg()).try_acquire("a", 1.5)  # type: ignore[arg-type]

    def test_time_going_backwards_rejected(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 5)

    def test_rejected_input_does_not_create_key(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        with self.assertRaises(ValueError):
            bucket.try_acquire("ghost", 0, cost=0)
        self.assertEqual(len(bucket), 0)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_allowed_now(self) -> None:
        self.assertEqual(MultiKeyTokenBucket(cfg()).wait_time("a", 0, cost=10), 0)

    def test_estimate_matches_acquire_retry(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.try_acquire("a", 0, cost=10)
        estimate = bucket.wait_time("a", 2, cost=5)
        self.assertEqual(estimate, bucket.try_acquire("a", 2, cost=5).retry_after)

    def test_wait_time_does_not_consume(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.wait_time("a", 0, cost=10)
        self.assertEqual(bucket.available("a", 0), 10)

    def test_wait_time_rejects_cost_above_ceiling(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(cfg(max_request_cost=2)).wait_time("a", 0, cost=3)

    def test_wait_time_default_cost_one(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.try_acquire("a", 0, cost=10)
        self.assertEqual(bucket.wait_time("a", 0), 5)

    def test_wait_time_rejects_bad_cost(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg()).wait_time("a", 0, cost="1")  # type: ignore[arg-type]


class TestSnapshot(unittest.TestCase):
    def test_sorted_by_key_regardless_of_insertion(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        for key in ("zeta", "alpha", "mid"):
            bucket.try_acquire(key, 0)
        keys = [s.key for s in bucket.snapshot(0)]
        self.assertEqual(keys, ["alpha", "mid", "zeta"])

    def test_snapshot_applies_refill_without_mutating(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.try_acquire("a", 0, cost=10)
        snap = bucket.snapshot(10)
        self.assertEqual(snap, (KeyBucketSnapshot("a", 4, 10),))
        self.assertEqual(bucket.available("a", 0), 0)

    def test_snapshot_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg()).snapshot("0")  # type: ignore[arg-type]

    def test_snapshot_is_deterministic(self) -> None:
        def run() -> tuple:
            bucket = MultiKeyTokenBucket(cfg())
            bucket.try_acquire("b", 0, cost=7)
            bucket.try_acquire("a", 3, cost=2)
            return bucket.snapshot(20)

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
