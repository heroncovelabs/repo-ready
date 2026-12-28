import math
import unittest

from repo_ready.d28f_token_bucket_081 import (
    BucketConfig,
    BucketState,
    Decision,
    Request,
    TokenBucketLimiter,
    refill,
    wait_time,
)


def limiter(capacity: float = 4, refill_rate: float = 2) -> TokenBucketLimiter:
    return TokenBucketLimiter(BucketConfig(capacity=capacity, refill_rate=refill_rate))


class TestBucketConfig(unittest.TestCase):
    def test_normalizes_to_float(self) -> None:
        config = BucketConfig(capacity=3, refill_rate=1)
        self.assertEqual(config, BucketConfig(capacity=3.0, refill_rate=1.0))
        self.assertIsInstance(config.capacity, float)

    def test_rejects_non_numbers(self) -> None:
        for bad in ("3", None, True, [1]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]

    def test_rejects_non_positive_and_non_finite(self) -> None:
        for bad in (0, -1, math.inf, math.nan):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=bad, refill_rate=1)
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=bad)


class TestBucketStateAndRequest(unittest.TestCase):
    def test_state_validation(self) -> None:
        self.assertEqual(BucketState(tokens=0, updated_at=-5).tokens, 0.0)
        with self.assertRaises(ValueError):
            BucketState(tokens=-0.5, updated_at=0)
        with self.assertRaises(ValueError):
            BucketState(tokens=1, updated_at=math.inf)
        with self.assertRaises(TypeError):
            BucketState(tokens="1", updated_at=0)  # type: ignore[arg-type]

    def test_request_defaults_and_validation(self) -> None:
        self.assertEqual(Request("a", 1).cost, 1.0)
        with self.assertRaises(TypeError):
            Request(1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Request("  ", 0)
        with self.assertRaises(ValueError):
            Request("a", 0, cost=0)
        with self.assertRaises(ValueError):
            Request("a", math.nan)


class TestRefill(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BucketConfig(capacity=10, refill_rate=2)

    def test_adds_elapsed_tokens(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=0), self.config, 2.5)
        self.assertEqual(state, BucketState(tokens=6, updated_at=2.5))

    def test_caps_at_capacity(self) -> None:
        state = refill(BucketState(tokens=9, updated_at=0), self.config, 100)
        self.assertEqual(state.tokens, 10.0)

    def test_zero_elapsed_is_unchanged(self) -> None:
        state = BucketState(tokens=3, updated_at=7)
        self.assertEqual(refill(state, self.config, 7), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=3, updated_at=7), self.config, 6.9)

    def test_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            refill(BucketState(tokens=3, updated_at=0), self.config, None)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BucketConfig(capacity=10, refill_rate=4)

    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(wait_time(5, 5, self.config), 0.0)
        self.assertEqual(wait_time(10, 1, self.config), 0.0)

    def test_deficit_over_rate(self) -> None:
        self.assertEqual(wait_time(1, 3, self.config), 0.5)
        self.assertEqual(wait_time(0, 10, self.config), 2.5)

    def test_cost_at_burst_ceiling_is_allowed(self) -> None:
        self.assertEqual(wait_time(10, 10, self.config), 0.0)

    def test_rejects_cost_above_ceiling(self) -> None:
        with self.assertRaises(ValueError):
            wait_time(10, 10.5, self.config)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            wait_time(1, 0, self.config)
        with self.assertRaises(ValueError):
            wait_time(-1, 1, self.config)
        with self.assertRaises(TypeError):
            wait_time(1, "1", self.config)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def test_rejects_non_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]

    def test_new_key_starts_full(self) -> None:
        bucket = limiter()
        self.assertEqual(bucket.available("a", 0), 4.0)
        self.assertEqual(bucket.snapshot(), [])

    def test_burst_then_deny_with_wait(self) -> None:
        bucket = limiter(capacity=3, refill_rate=2)
        decisions = [bucket.try_acquire("a", 0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[-1], Decision("a", False, 0.0, 0.5))

    def test_refills_over_time(self) -> None:
        bucket = limiter(capacity=3, refill_rate=2)
        bucket.try_acquire("a", 0, cost=3)
        self.assertEqual(bucket.available("a", 0.5), 1.0)
        self.assertEqual(bucket.try_acquire("a", 1), Decision("a", True, 1.0, 0.0))
        self.assertEqual(bucket.available("a", 100), 3.0)

    def test_keys_are_independent(self) -> None:
        bucket = limiter(capacity=1, refill_rate=1)
        self.assertTrue(bucket.try_acquire("a", 0).allowed)
        self.assertFalse(bucket.try_acquire("a", 0).allowed)
        self.assertTrue(bucket.try_acquire("b", 0).allowed)

    def test_denied_request_does_not_consume(self) -> None:
        bucket = limiter(capacity=4, refill_rate=1)
        bucket.try_acquire("a", 0, cost=3)
        denied = bucket.try_acquire("a", 0, cost=2)
        self.assertEqual(denied, Decision("a", False, 1.0, 1.0))
        self.assertEqual(bucket.available("a", 0), 1.0)

    def test_estimate_wait(self) -> None:
        bucket = limiter(capacity=4, refill_rate=2)
        self.assertEqual(bucket.estimate_wait("a", 0, cost=4), 0.0)
        bucket.try_acquire("a", 0, cost=4)
        self.assertEqual(bucket.estimate_wait("a", 0, cost=3), 1.5)
        self.assertEqual(bucket.estimate_wait("a", 1, cost=3), 0.5)

    def test_peek_does_not_track_key(self) -> None:
        bucket = limiter()
        bucket.available("a", 0)
        bucket.estimate_wait("a", 0)
        self.assertEqual(bucket.snapshot(), [])

    def test_rejects_time_going_backwards(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 4)

    def test_rejects_invalid_arguments(self) -> None:
        bucket = limiter(capacity=2)
        with self.assertRaises(ValueError):
            bucket.try_acquire("", 0)
        with self.assertRaises(TypeError):
            bucket.try_acquire(None, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 0, cost=-1)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 0, cost=3)
        with self.assertRaises(TypeError):
            bucket.try_acquire("a", "0")  # type: ignore[arg-type]
        self.assertEqual(bucket.snapshot(), [])

    def test_snapshot_sorted_by_key(self) -> None:
        bucket = limiter()
        for key in ("c", "a", "b"):
            bucket.try_acquire(key, 1)
        self.assertEqual(
            bucket.snapshot(),
            [(key, BucketState(tokens=3, updated_at=1)) for key in ("a", "b", "c")],
        )


class TestProcess(unittest.TestCase):
    def test_empty_batch(self) -> None:
        bucket = limiter()
        self.assertEqual(bucket.process([]), [])
        self.assertEqual(bucket.snapshot(), [])

    def test_orders_by_time_then_input_position(self) -> None:
        bucket = limiter(capacity=1, refill_rate=1)
        decisions = bucket.process(
            [
                Request("a", 1, cost=1),
                Request("b", 0),
                Request("a", 0),
                Request("a", 0),
            ]
        )
        self.assertEqual(
            decisions,
            [
                Decision("b", True, 0.0, 0.0),
                Decision("a", True, 0.0, 0.0),
                Decision("a", False, 0.0, 1.0),
                Decision("a", True, 0.0, 0.0),
            ],
        )

    def test_is_deterministic(self) -> None:
        requests = [Request("a", at / 4) for at in range(12)]
        first = limiter(capacity=2, refill_rate=1).process(requests)
        second = limiter(capacity=2, refill_rate=1).process(reversed(requests))
        self.assertEqual(first, second)
        self.assertEqual(sum(d.allowed for d in first), 4)

    def test_rejects_non_request_items(self) -> None:
        bucket = limiter()
        with self.assertRaises(TypeError):
            bucket.process([Request("a", 0), ("a", 0)])  # type: ignore[list-item]
        self.assertEqual(bucket.snapshot(), [])


class TestLoad(unittest.TestCase):
    def test_round_trips_snapshot(self) -> None:
        bucket = limiter()
        bucket.load(
            [
                {"key": "b", "tokens": 1, "updated_at": 10},
                {"key": "a", "tokens": 4, "updated_at": 0},
            ]
        )
        self.assertEqual(
            bucket.snapshot(),
            [
                ("a", BucketState(tokens=4, updated_at=0)),
                ("b", BucketState(tokens=1, updated_at=10)),
            ],
        )
        self.assertEqual(bucket.available("b", 11), 3.0)

    def test_empty_records_clear_state(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", 0)
        bucket.load([])
        self.assertEqual(bucket.snapshot(), [])

    def test_malformed_records_leave_state_untouched(self) -> None:
        good = {"key": "a", "tokens": 1, "updated_at": 0}
        cases = [
            (["not a mapping"], TypeError),
            ([{"key": "a", "tokens": 1}], ValueError),
            ([{"key": 3, "tokens": 1, "updated_at": 0}], TypeError),
            ([{"key": "", "tokens": 1, "updated_at": 0}], ValueError),
            ([{"key": "a", "tokens": "1", "updated_at": 0}], TypeError),
            ([{"key": "a", "tokens": -1, "updated_at": 0}], ValueError),
            ([{"key": "a", "tokens": 5, "updated_at": 0}], ValueError),
            ([{"key": "a", "tokens": 1, "updated_at": math.nan}], ValueError),
            ([good, dict(good)], ValueError),
        ]
        for records, error in cases:
            with self.subTest(records=records):
                bucket = limiter()
                bucket.try_acquire("z", 0)
                before = bucket.snapshot()
                with self.assertRaises(error):
                    bucket.load(records)  # type: ignore[arg-type]
                self.assertEqual(bucket.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
