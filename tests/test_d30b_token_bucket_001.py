import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_token_bucket_001 import (
    AcquireResult,
    BucketState,
    MultiKeyTokenBucket,
    refill,
    wait_time,
)


class TestRefill(unittest.TestCase):
    def test_refills_linearly_and_caps_at_capacity(self) -> None:
        state = BucketState(capacity=10.0, refill_rate=2.0, tokens=0.0, updated_at=0.0)
        after = refill(state, 3)
        self.assertEqual(after.tokens, 6.0)
        self.assertEqual(after.updated_at, 3.0)
        capped = refill(state, 100)
        self.assertEqual(capped.tokens, 10.0)

    def test_same_time_is_noop(self) -> None:
        state = BucketState(5.0, 1.0, 2.0, 4.0)
        self.assertEqual(refill(state, 4), state)

    def test_rejects_time_going_backwards(self) -> None:
        state = BucketState(5.0, 1.0, 2.0, 4.0)
        with self.assertRaises(ValueError):
            refill(state, 3)

    def test_rejects_invalid_time(self) -> None:
        state = BucketState(5.0, 1.0, 2.0, 0.0)
        for bad in (-1, True, "1", None, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                refill(state, bad)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_enough_tokens(self) -> None:
        state = BucketState(10.0, 2.0, 5.0, 0.0)
        self.assertEqual(wait_time(state, 5, 0), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        state = BucketState(10.0, 2.0, 1.0, 0.0)
        # need 4 tokens, have 1 -> deficit 3 at 2 tokens/s -> 1.5 s
        self.assertEqual(wait_time(state, 4, 0), 1.5)

    def test_accounts_for_elapsed_refill(self) -> None:
        state = BucketState(10.0, 2.0, 1.0, 0.0)
        # after 1 s, tokens = 3; need 4 -> deficit 1 -> 0.5 s
        self.assertEqual(wait_time(state, 4, 1), 0.5)

    def test_rejects_bad_cost(self) -> None:
        state = BucketState(10.0, 2.0, 1.0, 0.0)
        for cost in (0, -1, 11, True, "2"):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                wait_time(state, cost, 0)


class TestBucketStateValidation(unittest.TestCase):
    def test_bucket_state_is_frozen(self) -> None:
        state = BucketState(1.0, 1.0, 1.0, 0.0)
        with self.assertRaises(FrozenInstanceError):
            state.tokens = 0.0  # type: ignore[misc]


class TestMultiKeyTokenBucket(unittest.TestCase):
    def test_burst_then_denied(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=3, refill_rate=1)
        results = [bucket.acquire("api", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual(results[2].tokens, 0.0)
        self.assertEqual(results[3].wait_seconds, 1.0)
        self.assertEqual(results[3].tokens, 0.0)

    def test_refill_restores_access(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=2, refill_rate=1)
        bucket.acquire("k", 0)
        bucket.acquire("k", 0)
        self.assertFalse(bucket.acquire("k", 0.5).allowed)
        result = bucket.acquire("k", 1.0)
        self.assertEqual(result, AcquireResult("k", True, 0.0, 0.0))

    def test_keys_are_independent(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=1, refill_rate=1)
        self.assertTrue(bucket.acquire("a", 0).allowed)
        self.assertFalse(bucket.acquire("a", 0).allowed)
        self.assertTrue(bucket.acquire("b", 0).allowed)

    def test_fractional_costs(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=1, refill_rate=2)
        first = bucket.acquire("k", 0, cost=0.5)
        self.assertTrue(first.allowed)
        self.assertEqual(first.tokens, 0.5)
        second = bucket.acquire("k", 0, cost=0.75)
        self.assertFalse(second.allowed)
        self.assertEqual(second.wait_seconds, 0.125)

    def test_cost_above_capacity_rejected(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=2, refill_rate=1)
        with self.assertRaises(ValueError):
            bucket.acquire("k", 0, cost=3)

    def test_configure_per_key_and_snapshot(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=1, refill_rate=1)
        bucket.configure("vip", capacity=5, refill_rate=2)
        self.assertEqual(bucket.snapshot("vip"), BucketState(5.0, 2.0, 5.0, 0.0))
        self.assertEqual(bucket.wait_time("vip", 0, cost=5), 0.0)
        bucket.acquire("vip", 0, cost=5)
        self.assertEqual(bucket.wait_time("vip", 0, cost=2), 1.0)

    def test_configure_resets_existing_key(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=2, refill_rate=1)
        bucket.acquire("k", 0, cost=2)
        bucket.configure("k", capacity=4, refill_rate=1)
        self.assertEqual(bucket.snapshot("k").tokens, 4.0)

    def test_wait_time_does_not_consume(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=2, refill_rate=1)
        bucket.acquire("k", 0, cost=2)
        self.assertEqual(bucket.wait_time("k", 1, cost=1), 0.0)
        self.assertTrue(bucket.acquire("k", 1).allowed)

    def test_snapshot_unknown_key_raises(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=1, refill_rate=1)
        with self.assertRaises(KeyError):
            bucket.snapshot("missing")

    def test_keys_sorted(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=1, refill_rate=1)
        self.assertEqual(bucket.keys(), [])
        for key in ("zeta", "alpha", "mid"):
            bucket.acquire(key, 0)
        self.assertEqual(bucket.keys(), ["alpha", "mid", "zeta"])

    def test_acquire_many_in_order(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=2, refill_rate=1)
        results = bucket.acquire_many(
            [{"key": "a"}, {"key": "a", "cost": 2}, {"key": "b", "cost": 1}], now=0
        )
        self.assertEqual([r.allowed for r in results], [True, False, True])
        self.assertEqual(results[1].wait_seconds, 1.0)

    def test_acquire_many_empty(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=1, refill_rate=1)
        self.assertEqual(bucket.acquire_many([], now=0), [])

    def test_acquire_many_malformed_records(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=1, refill_rate=1)
        for record in ("a", {"cost": 1}, ["a"]):
            with self.subTest(record=record), self.assertRaises(ValueError):
                bucket.acquire_many([record], now=0)  # type: ignore[list-item]

    def test_rejects_invalid_constructor_arguments(self) -> None:
        for capacity, rate in ((0, 1), (-1, 1), (1, 0), (1, -2), (True, 1), ("1", 1), (1, float("inf"))):
            with self.subTest(capacity=capacity, rate=rate), self.assertRaises(ValueError):
                MultiKeyTokenBucket(capacity, rate)

    def test_rejects_invalid_keys(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=1, refill_rate=1)
        for key in ("", "   ", None, 3):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bucket.acquire(key, 0)  # type: ignore[arg-type]
            with self.subTest(configure_key=key), self.assertRaises(ValueError):
                bucket.configure(key, 1, 1)  # type: ignore[arg-type]

    def test_rejects_invalid_time_and_cost(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=2, refill_rate=1)
        with self.assertRaises(ValueError):
            bucket.acquire("k", -1)
        with self.assertRaises(ValueError):
            bucket.acquire("k", 0, cost=0)
        with self.assertRaises(ValueError):
            bucket.acquire("k", 0, cost=-1)
        with self.assertRaises(ValueError):
            bucket.wait_time("k", "0")  # type: ignore[arg-type]

    def test_time_must_not_go_backwards(self) -> None:
        bucket = MultiKeyTokenBucket(capacity=2, refill_rate=1)
        bucket.acquire("k", 5)
        with self.assertRaises(ValueError):
            bucket.acquire("k", 4)


if __name__ == "__main__":
    unittest.main()
