import math
import unittest

from repo_ready.d28f_token_bucket_101 import (
    BucketConfig,
    BucketState,
    Decision,
    Request,
    TokenBucketLimiter,
    refill,
    time_until_available,
)


def limiter(capacity: float = 4, rate: float = 2, **overrides: BucketConfig) -> TokenBucketLimiter:
    return TokenBucketLimiter(BucketConfig(capacity, rate), overrides or None)


class TestBucketConfig(unittest.TestCase):
    def test_coerces_ints_to_floats(self) -> None:
        config = BucketConfig(5, 1)
        self.assertEqual(config, BucketConfig(5.0, 1.0))
        self.assertIsInstance(config.capacity, float)

    def test_zero_refill_rate_allowed(self) -> None:
        self.assertEqual(BucketConfig(1, 0).refill_rate, 0.0)

    def test_rejects_bad_capacity(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                BucketConfig(bad, 1)
        for bad in (math.inf, math.nan):
            with self.assertRaises(ValueError):
                BucketConfig(bad, 1)

    def test_rejects_negative_refill_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(1, -0.5)

    def test_rejects_non_numbers(self) -> None:
        for bad in (True, "5", None):
            with self.assertRaises(TypeError):
                BucketConfig(bad, 1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                BucketConfig(1, bad)  # type: ignore[arg-type]


class TestModels(unittest.TestCase):
    def test_state_rejects_negative_values(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(-1, 0)
        with self.assertRaises(ValueError):
            BucketState(0, -1)

    def test_request_validation(self) -> None:
        self.assertEqual(Request("a", 1).cost, 1.0)
        with self.assertRaises(ValueError):
            Request("", 0)
        with self.assertRaises(ValueError):
            Request("   ", 0)
        with self.assertRaises(TypeError):
            Request(3, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Request("a", 0, 0)
        with self.assertRaises(ValueError):
            Request("a", -1)


class TestRefill(unittest.TestCase):
    def test_adds_elapsed_tokens(self) -> None:
        state = refill(BucketState(1, 10), BucketConfig(10, 2), 12.5)
        self.assertEqual(state, BucketState(6, 12.5))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(3, 0), BucketConfig(4, 2), 100)
        self.assertEqual(state.tokens, 4.0)

    def test_zero_elapsed_is_identity(self) -> None:
        state = BucketState(1.5, 7)
        self.assertEqual(refill(state, BucketConfig(4, 2), 7), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(1, 10), BucketConfig(4, 2), 9)


class TestTimeUntilAvailable(unittest.TestCase):
    def test_zero_when_enough_tokens(self) -> None:
        config = BucketConfig(4, 2)
        self.assertEqual(time_until_available(4, 4, config), 0.0)
        self.assertEqual(time_until_available(1, 1, config), 0.0)

    def test_deficit_over_rate(self) -> None:
        self.assertEqual(time_until_available(1, 4, BucketConfig(4, 2)), 1.5)

    def test_infinite_without_refill(self) -> None:
        self.assertEqual(time_until_available(0, 1, BucketConfig(4, 0)), math.inf)

    def test_rejects_cost_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            time_until_available(4, 5, BucketConfig(4, 2))

    def test_rejects_bad_inputs(self) -> None:
        config = BucketConfig(4, 2)
        with self.assertRaises(ValueError):
            time_until_available(1, 0, config)
        with self.assertRaises(ValueError):
            time_until_available(-1, 1, config)
        with self.assertRaises(TypeError):
            time_until_available(1, "1", config)  # type: ignore[arg-type]


class TestLimiter(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        self.assertEqual(limiter().available("a", 5), 4.0)

    def test_burst_then_deny(self) -> None:
        bucket = limiter()
        for expected in (3.0, 2.0, 1.0, 0.0):
            decision = bucket.try_acquire("a", 0)
            self.assertEqual(decision, Decision("a", True, expected, 0.0))
        self.assertEqual(bucket.try_acquire("a", 0), Decision("a", False, 0.0, 0.5))

    def test_refill_allows_again(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", 0, cost=4)
        self.assertFalse(bucket.try_acquire("a", 0.25).allowed)
        self.assertEqual(bucket.try_acquire("a", 0.5), Decision("a", True, 0.0, 0.0))
        self.assertEqual(bucket.available("a", 10), 4.0)

    def test_denied_request_consumes_nothing(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", 0, cost=3)
        decision = bucket.try_acquire("a", 0, cost=2)
        self.assertEqual(decision, Decision("a", False, 1.0, 0.5))
        self.assertEqual(bucket.available("a", 0), 1.0)

    def test_wait_time_matches_refill(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", 0, cost=4)
        wait = bucket.wait_time("a", 0, cost=3)
        self.assertEqual(wait, 1.5)
        self.assertTrue(bucket.try_acquire("a", wait, cost=3).allowed)

    def test_wait_time_does_not_consume(self) -> None:
        bucket = limiter()
        self.assertEqual(bucket.wait_time("a", 0, cost=4), 0.0)
        self.assertEqual(bucket.available("a", 0), 4.0)
        self.assertEqual(bucket.snapshot(), [])

    def test_keys_are_independent(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", 0, cost=4)
        self.assertTrue(bucket.try_acquire("b", 0, cost=4).allowed)
        self.assertEqual(bucket.available("a", 0), 0.0)

    def test_overrides_apply_per_key(self) -> None:
        bucket = limiter(vip=BucketConfig(10, 0))
        self.assertEqual(bucket.config_for("vip"), BucketConfig(10, 0))
        self.assertEqual(bucket.config_for("other"), BucketConfig(4, 2))
        bucket.try_acquire("vip", 0, cost=10)
        self.assertEqual(bucket.try_acquire("vip", 100).retry_after, math.inf)

    def test_cost_above_capacity_raises(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("a", 0, cost=5)

    def test_rejects_time_going_backwards(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 4)

    def test_rejects_invalid_arguments(self) -> None:
        bucket = limiter()
        with self.assertRaises(ValueError):
            bucket.try_acquire("", 0)
        with self.assertRaises(TypeError):
            bucket.try_acquire(None, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", -1)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", math.nan)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 0, cost=0)
        self.assertEqual(bucket.snapshot(), [])

    def test_rejects_invalid_construction(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter((4, 2))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketConfig(4, 2), [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketConfig(4, 2), {"a": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(BucketConfig(4, 2), {"": BucketConfig(1, 1)})

    def test_reset(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", 0, cost=4)
        bucket.try_acquire("b", 0, cost=4)
        bucket.reset("a")
        self.assertEqual([key for key, _ in bucket.snapshot()], ["b"])
        bucket.reset("missing")
        bucket.reset()
        self.assertEqual(bucket.snapshot(), [])


class TestProcess(unittest.TestCase):
    def test_empty_batch(self) -> None:
        self.assertEqual(limiter().process([]), [])

    def test_orders_by_time_then_input(self) -> None:
        bucket = limiter(capacity=1, rate=1)
        decisions = bucket.process(
            [Request("a", 1, 1), Request("b", 0), Request("a", 0), Request("c", 0)]
        )
        self.assertEqual([d.key for d in decisions], ["b", "a", "c", "a"])
        self.assertEqual([d.allowed for d in decisions], [True, True, True, True])

    def test_is_deterministic(self) -> None:
        requests = [Request(key, at / 4) for at in range(8) for key in ("y", "x")]
        first = limiter(capacity=2, rate=1).process(requests)
        shuffled = sorted(requests, key=lambda request: -request.at)
        second = limiter(capacity=2, rate=1).process(shuffled)
        self.assertEqual(first, second)

    def test_rejects_malformed_request_before_mutating(self) -> None:
        bucket = limiter()
        with self.assertRaises(TypeError):
            bucket.process([Request("a", 0), {"key": "a", "at": 0}])  # type: ignore[list-item]
        self.assertEqual(bucket.snapshot(), [])


class TestSnapshotAndLoad(unittest.TestCase):
    def test_snapshot_sorted_by_key(self) -> None:
        bucket = limiter()
        for key in ("m", "a", "z"):
            bucket.try_acquire(key, 0)
        self.assertEqual(
            bucket.snapshot(),
            [("a", BucketState(3, 0)), ("m", BucketState(3, 0)), ("z", BucketState(3, 0))],
        )

    def test_load_round_trip(self) -> None:
        bucket = limiter()
        bucket.load(
            [
                {"key": "b", "tokens": 0, "updated_at": 10},
                {"key": "a", "tokens": 4, "updated_at": 0},
            ]
        )
        self.assertEqual(
            bucket.snapshot(), [("a", BucketState(4, 0)), ("b", BucketState(0, 10))]
        )
        self.assertEqual(bucket.wait_time("b", 10, cost=2), 1.0)

    def test_load_empty_clears_state(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", 0)
        bucket.load([])
        self.assertEqual(bucket.snapshot(), [])

    def test_load_rejects_malformed_records_atomically(self) -> None:
        bad_batches = [
            ([{"key": "a", "tokens": 1}], ValueError),
            (["a"], TypeError),
            ([{"key": "", "tokens": 1, "updated_at": 0}], ValueError),
            ([{"key": "a", "tokens": "1", "updated_at": 0}], TypeError),
            ([{"key": "a", "tokens": -1, "updated_at": 0}], ValueError),
            ([{"key": "a", "tokens": 5, "updated_at": 0}], ValueError),
            (
                [
                    {"key": "a", "tokens": 1, "updated_at": 0},
                    {"key": "a", "tokens": 2, "updated_at": 0},
                ],
                ValueError,
            ),
        ]
        for records, error in bad_batches:
            bucket = limiter()
            bucket.try_acquire("keep", 0)
            with self.subTest(records=records):
                with self.assertRaises(error):
                    bucket.load(records)  # type: ignore[arg-type]
                self.assertEqual(bucket.snapshot(), [("keep", BucketState(3, 0))])

    def test_load_respects_override_capacity(self) -> None:
        bucket = limiter(big=BucketConfig(10, 1))
        bucket.load([{"key": "big", "tokens": 10, "updated_at": 0}])
        self.assertEqual(bucket.available("big", 0), 10.0)


if __name__ == "__main__":
    unittest.main()
