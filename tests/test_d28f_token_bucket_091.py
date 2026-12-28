import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_091 import (
    AcquireResult,
    BucketConfig,
    BucketState,
    TokenBucketLimiter,
    config_from_mapping,
)


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_stores_floats(self) -> None:
        config = BucketConfig(capacity=10, refill_rate=2)
        self.assertEqual(config.capacity, 10.0)
        self.assertEqual(config.refill_rate, 2.0)
        self.assertIsInstance(config.capacity, float)

    def test_rejects_non_positive(self) -> None:
        for capacity, rate in ((0, 1), (-1, 1), (1, 0), (1, -0.5)):
            with self.subTest(capacity=capacity, rate=rate), self.assertRaises(ValueError):
                BucketConfig(capacity=capacity, refill_rate=rate)

    def test_rejects_non_numbers_and_bools(self) -> None:
        for bad in ("5", None, True, [1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]

    def test_rejects_non_finite(self) -> None:
        for bad in (float("inf"), float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=bad, refill_rate=1)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=1, refill_rate=bad)

    def test_is_frozen(self) -> None:
        config = BucketConfig(capacity=1, refill_rate=1)
        with self.assertRaises(FrozenInstanceError):
            config.capacity = 2  # type: ignore[misc]


class TestConfigFromMapping(unittest.TestCase):
    def test_builds_config(self) -> None:
        config = config_from_mapping({"capacity": 4, "refill_rate": 1, "extra": "ignored"})
        self.assertEqual(config, BucketConfig(capacity=4, refill_rate=1))

    def test_missing_fields_raise(self) -> None:
        for data in ({}, {"capacity": 4}, {"refill_rate": 1}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                config_from_mapping(data)

    def test_non_mapping_raises(self) -> None:
        for data in ([("capacity", 1)], "capacity", None):
            with self.subTest(data=data), self.assertRaises(ValueError):
                config_from_mapping(data)  # type: ignore[arg-type]


class TestConstructionAndDefaults(unittest.TestCase):
    def test_default_must_be_config_or_none(self) -> None:
        TokenBucketLimiter()
        TokenBucketLimiter(default=BucketConfig(1, 1))
        with self.assertRaises(ValueError):
            TokenBucketLimiter(default={"capacity": 1})  # type: ignore[arg-type]

    def test_unknown_key_without_default_raises_key_error(self) -> None:
        limiter = TokenBucketLimiter()
        with self.assertRaises(KeyError):
            limiter.try_acquire("api", 1, 0)

    def test_configure_rejects_bad_input(self) -> None:
        limiter = TokenBucketLimiter()
        with self.assertRaises(ValueError):
            limiter.configure("api", {"capacity": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            limiter.configure("  ", BucketConfig(1, 1))

    def test_default_applies_to_unconfigured_keys(self) -> None:
        limiter = TokenBucketLimiter(default=BucketConfig(capacity=3, refill_rate=1))
        self.assertEqual(limiter.available("anything", 0), 3.0)


class TestKeyAndTimeValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(default=BucketConfig(capacity=5, refill_rate=1))

    def test_empty_or_blank_key_raises(self) -> None:
        for key in ("", "   ", None, 7):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.limiter.available(key, 0)  # type: ignore[arg-type]

    def test_key_is_stripped(self) -> None:
        state = self.limiter.state("  api  ", 0)
        self.assertEqual(state.key, "api")

    def test_invalid_now_raises(self) -> None:
        for now in ("0", None, True, float("nan")):
            with self.subTest(now=now), self.assertRaises(ValueError):
                self.limiter.available("api", now)  # type: ignore[arg-type]

    def test_time_must_not_go_backwards(self) -> None:
        self.limiter.try_acquire("api", 1, 10)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("api", 1, 9)


class TestCostValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(default=BucketConfig(capacity=5, refill_rate=1))

    def test_non_positive_or_non_numeric_cost_raises(self) -> None:
        for cost in (0, -1, "1", None, True, float("inf")):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                self.limiter.try_acquire("api", cost, 0)  # type: ignore[arg-type]
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                self.limiter.wait_time("api", cost, 0)  # type: ignore[arg-type]

    def test_cost_above_capacity_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("api", 5.5, 0)
        with self.assertRaises(ValueError):
            self.limiter.wait_time("api", 6, 0)

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        result = self.limiter.try_acquire("api", 5, 0)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 0.0)


class TestAcquireAndRefill(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter()
        self.limiter.configure("api", BucketConfig(capacity=3, refill_rate=2))

    def test_burst_up_to_capacity_then_denied(self) -> None:
        results = [self.limiter.try_acquire("api", 1, 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results[:3]], [2.0, 1.0, 0.0])

    def test_denied_request_consumes_nothing(self) -> None:
        self.limiter.try_acquire("api", 2, 0)
        denied = self.limiter.try_acquire("api", 2, 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 1.0)
        self.assertEqual(self.limiter.available("api", 0), 1.0)

    def test_retry_after_is_deficit_over_rate(self) -> None:
        self.limiter.try_acquire("api", 3, 0)
        denied = self.limiter.try_acquire("api", 2, 0)
        self.assertEqual(denied.retry_after, 1.0)  # need 2 tokens at 2/s

    def test_refill_is_continuous_and_clamped(self) -> None:
        self.limiter.try_acquire("api", 3, 0)
        self.assertEqual(self.limiter.available("api", 0.25), 0.5)
        self.assertEqual(self.limiter.available("api", 0.5), 1.0)
        self.assertEqual(self.limiter.available("api", 100), 3.0)

    def test_allowed_after_waiting(self) -> None:
        self.limiter.try_acquire("api", 3, 0)
        self.assertFalse(self.limiter.try_acquire("api", 1, 0.1).allowed)
        self.assertTrue(self.limiter.try_acquire("api", 1, 0.5).allowed)

    def test_result_shape(self) -> None:
        result = self.limiter.try_acquire("api", 1, 0)
        self.assertEqual(
            result,
            AcquireResult(key="api", allowed=True, cost=1.0, remaining=2.0, retry_after=0.0),
        )

    def test_fractional_costs(self) -> None:
        result = self.limiter.try_acquire("api", 0.5, 0)
        self.assertEqual(result.remaining, 2.5)
        self.assertTrue(self.limiter.try_acquire("api", 2.5, 0).allowed)
        self.assertFalse(self.limiter.try_acquire("api", 0.25, 0).allowed)


class TestWaitTime(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter()
        self.limiter.configure("api", BucketConfig(capacity=4, refill_rate=2))

    def test_zero_when_affordable(self) -> None:
        self.assertEqual(self.limiter.wait_time("api", 4, 0), 0.0)
        self.assertEqual(self.limiter.wait_time("api", 1, 0), 0.0)

    def test_deficit_over_rate(self) -> None:
        self.limiter.try_acquire("api", 4, 0)
        self.assertEqual(self.limiter.wait_time("api", 3, 0), 1.5)

    def test_wait_time_does_not_consume(self) -> None:
        self.limiter.try_acquire("api", 4, 0)
        self.limiter.wait_time("api", 2, 0)
        self.assertEqual(self.limiter.available("api", 0), 0.0)

    def test_wait_time_matches_first_allowed_moment(self) -> None:
        self.limiter.try_acquire("api", 4, 0)
        wait = self.limiter.wait_time("api", 3, 0)
        self.assertFalse(self.limiter.try_acquire("api", 3, wait - 0.01).allowed)
        self.assertTrue(self.limiter.try_acquire("api", 3, wait).allowed)

    def test_retry_after_equals_wait_time(self) -> None:
        self.limiter.try_acquire("api", 4, 0)
        wait = self.limiter.wait_time("api", 3, 0)
        self.assertEqual(self.limiter.try_acquire("api", 3, 0).retry_after, wait)


class TestMultiKeyIsolation(unittest.TestCase):
    def test_keys_have_independent_buckets(self) -> None:
        limiter = TokenBucketLimiter(default=BucketConfig(capacity=2, refill_rate=1))
        limiter.try_acquire("a", 2, 0)
        self.assertFalse(limiter.try_acquire("a", 1, 0).allowed)
        self.assertTrue(limiter.try_acquire("b", 2, 0).allowed)

    def test_reconfigure_resets_bucket_to_full(self) -> None:
        limiter = TokenBucketLimiter(default=BucketConfig(capacity=2, refill_rate=1))
        limiter.try_acquire("a", 2, 0)
        limiter.configure("a", BucketConfig(capacity=5, refill_rate=1))
        self.assertEqual(limiter.available("a", 0), 5.0)

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter(default=BucketConfig(capacity=2, refill_rate=1))
        limiter.try_acquire("zeta", 1, 0)
        limiter.try_acquire("alpha", 2, 0)
        states = limiter.snapshot(1)
        self.assertEqual([s.key for s in states], ["alpha", "zeta"])
        self.assertEqual([s.tokens for s in states], [1.0, 2.0])

    def test_snapshot_empty(self) -> None:
        self.assertEqual(TokenBucketLimiter().snapshot(0), [])

    def test_state_snapshot(self) -> None:
        limiter = TokenBucketLimiter(default=BucketConfig(capacity=2, refill_rate=1))
        limiter.try_acquire("a", 1, 0)
        self.assertEqual(
            limiter.state("a", 0.5),
            BucketState(key="a", tokens=1.5, updated_at=0.5),
        )


class TestEdgeCombinations(unittest.TestCase):
    def test_config_from_mapping_rejects_bool_value(self) -> None:
        with self.assertRaises(ValueError):
            config_from_mapping({"capacity": True, "refill_rate": 1})

    def test_snapshot_rejects_invalid_now(self) -> None:
        limiter = TokenBucketLimiter(default=BucketConfig(capacity=2, refill_rate=1))
        limiter.try_acquire("a", 1, 0)
        with self.assertRaises(ValueError):
            limiter.snapshot("later")  # type: ignore[arg-type]

    def test_refused_call_does_not_change_later_results(self) -> None:
        limiter = TokenBucketLimiter(default=BucketConfig(capacity=2, refill_rate=1))
        limiter.try_acquire("a", 2, 0)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", float("inf"), 0.5)
        self.assertAlmostEqual(limiter.available("a", 1), 1.0)

    def test_refill_clamps_then_exact_cost_succeeds(self) -> None:
        limiter = TokenBucketLimiter(default=BucketConfig(capacity=2, refill_rate=1))
        limiter.try_acquire("a", 2, 0)
        self.assertEqual(limiter.available("a", 10), 2.0)
        result = limiter.try_acquire("a", 2, 10)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 0.0)


class TestDeterminism(unittest.TestCase):
    def test_same_sequence_same_outcome(self) -> None:
        def run() -> list[tuple[bool, float]]:
            limiter = TokenBucketLimiter(default=BucketConfig(capacity=3, refill_rate=1))
            events = [(0, 2), (0.5, 2), (1, 1), (2.5, 3), (2.6, 1)]
            out = []
            for now, cost in events:
                r = limiter.try_acquire("k", cost, now)
                out.append((r.allowed, r.remaining))
            return out

        self.assertEqual(run(), run())
        self.assertEqual(
            run(),
            [(True, 1.0), (False, 1.5), (True, 1.0), (False, 2.5), (True, 1.6)],
        )


if __name__ == "__main__":
    unittest.main()
