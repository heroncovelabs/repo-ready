import math
import unittest

from repo_ready.d30a_token_bucket_161 import (
    AcquireResult,
    BucketConfig,
    BucketState,
    TokenBucketError,
    TokenBucketLimiter,
    parse_bucket_configs,
    refill,
    wait_time,
)

BAD_NUMBERS = (True, "1", None, [1], math.nan, math.inf, -math.inf, 10**400)


class TestBucketConfig(unittest.TestCase):
    def test_accepts_ints_and_floats(self) -> None:
        self.assertEqual(BucketConfig(capacity=5, refill_rate=0.5).capacity, 5)

    def test_rejects_non_positive_and_malformed(self) -> None:
        for bad in (0, -1, -0.5, *BAD_NUMBERS):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenBucketError):
                    BucketConfig(capacity=bad, refill_rate=1)
                with self.assertRaises(TokenBucketError):
                    BucketConfig(capacity=1, refill_rate=bad)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=0, refill_rate=1)


class TestBucketState(unittest.TestCase):
    def test_zero_is_allowed(self) -> None:
        self.assertEqual(BucketState(tokens=0, updated_at=0), BucketState(0.0, 0.0))

    def test_rejects_negative_and_malformed(self) -> None:
        for bad in (-1, -0.001, *BAD_NUMBERS):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenBucketError):
                    BucketState(tokens=bad, updated_at=0)
                with self.assertRaises(TokenBucketError):
                    BucketState(tokens=0, updated_at=bad)


class TestRefill(unittest.TestCase):
    config = BucketConfig(capacity=10, refill_rate=2)

    def test_linear_refill(self) -> None:
        state = refill(self.config, BucketState(tokens=1, updated_at=100), 102.5)
        self.assertEqual(state, BucketState(tokens=6.0, updated_at=102.5))

    def test_capped_at_burst_ceiling(self) -> None:
        state = refill(self.config, BucketState(tokens=9, updated_at=0), 1000)
        self.assertEqual(state.tokens, 10)

    def test_exactly_reaching_capacity(self) -> None:
        self.assertEqual(refill(self.config, BucketState(tokens=0, updated_at=0), 5).tokens, 10)

    def test_same_instant_is_unchanged(self) -> None:
        state = BucketState(tokens=3, updated_at=7)
        self.assertEqual(refill(self.config, state, 7), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(TokenBucketError):
            refill(self.config, BucketState(tokens=0, updated_at=5), 4.999)

    def test_rejects_state_above_capacity(self) -> None:
        with self.assertRaises(TokenBucketError):
            refill(self.config, BucketState(tokens=10.5, updated_at=0), 1)

    def test_rejects_malformed_now(self) -> None:
        for bad in (-1, *BAD_NUMBERS):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenBucketError):
                    refill(self.config, BucketState(tokens=0, updated_at=0), bad)


class TestWaitTime(unittest.TestCase):
    config = BucketConfig(capacity=4, refill_rate=0.5)

    def test_zero_when_available(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(tokens=4, updated_at=0), 4, 0), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(tokens=1, updated_at=0), 3, 0), 4.0)

    def test_accounts_for_elapsed_refill(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(tokens=0, updated_at=0), 2, 2), 2.0)

    def test_cost_at_capacity_boundary(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(tokens=0, updated_at=0), 4, 0), 8.0)

    def test_rejects_invalid_cost(self) -> None:
        for bad in (0, -1, 4.0001, *BAD_NUMBERS):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenBucketError):
                    wait_time(self.config, BucketState(tokens=0, updated_at=0), bad, 0)


class TestParseBucketConfigs(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(parse_bucket_configs([]), {})

    def test_sorted_by_key(self) -> None:
        configs = parse_bucket_configs(
            [
                {"key": "b", "capacity": 2, "refill_rate": 1},
                {"key": "a", "capacity": 5, "refill_rate": 0.25},
            ]
        )
        self.assertEqual(list(configs), ["a", "b"])
        self.assertEqual(configs["a"], BucketConfig(capacity=5, refill_rate=0.25))

    def test_rejects_non_mapping_record(self) -> None:
        for bad in (None, ["key", "a"], "key"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TokenBucketError, "record 0"):
                    parse_bucket_configs([bad])

    def test_rejects_missing_and_extra_fields(self) -> None:
        records = (
            {"key": "a", "capacity": 1},
            {"key": "a", "capacity": 1, "refill_rate": 1, "extra": 0},
            {},
        )
        for record in records:
            with self.subTest(record=record):
                with self.assertRaises(TokenBucketError):
                    parse_bucket_configs([record])

    def test_rejects_bad_keys(self) -> None:
        for bad in ("", " ", "a b", " a", "a\n", "a\t", "a\x00", 1, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenBucketError):
                    parse_bucket_configs([{"key": bad, "capacity": 1, "refill_rate": 1}])

    def test_rejects_bad_values_with_record_index(self) -> None:
        records = [
            {"key": "ok", "capacity": 1, "refill_rate": 1},
            {"key": "bad", "capacity": 0, "refill_rate": 1},
        ]
        with self.assertRaisesRegex(TokenBucketError, "record 1"):
            parse_bucket_configs(records)

    def test_rejects_duplicate_keys(self) -> None:
        record = {"key": "a", "capacity": 1, "refill_rate": 1}
        with self.assertRaisesRegex(TokenBucketError, "duplicate"):
            parse_bucket_configs([record, dict(record)])


class TestTokenBucketLimiter(unittest.TestCase):
    def make(self) -> TokenBucketLimiter:
        return TokenBucketLimiter(
            {"api": BucketConfig(capacity=3, refill_rate=1)},
            default=BucketConfig(capacity=1, refill_rate=0.5),
        )

    def test_burst_then_deny(self) -> None:
        limiter = self.make()
        results = [limiter.acquire("api", now=0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual(results[2], AcquireResult(key="api", allowed=True, remaining=0.0, retry_after=0.0))
        self.assertEqual(results[3], AcquireResult(key="api", allowed=False, remaining=0.0, retry_after=1.0))

    def test_refill_allows_again(self) -> None:
        limiter = self.make()
        limiter.acquire("api", now=0, cost=3)
        self.assertFalse(limiter.acquire("api", now=1, cost=2).allowed)
        result = limiter.acquire("api", now=2, cost=2)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 0.0)

    def test_denied_request_consumes_nothing(self) -> None:
        limiter = self.make()
        limiter.acquire("api", now=0, cost=2)
        denied = limiter.acquire("api", now=0, cost=2)
        self.assertEqual((denied.remaining, denied.retry_after), (1.0, 1.0))

    def test_keys_are_independent_and_default_applies(self) -> None:
        limiter = self.make()
        limiter.acquire("api", now=0, cost=3)
        self.assertTrue(limiter.acquire("user:1", now=0).allowed)
        self.assertFalse(limiter.acquire("user:1", now=0).allowed)
        self.assertEqual(limiter.wait_time("user:1", now=0), 2.0)
        self.assertTrue(limiter.acquire("user:2", now=0).allowed)

    def test_unknown_key_without_default(self) -> None:
        limiter = TokenBucketLimiter({"api": BucketConfig(capacity=1, refill_rate=1)})
        with self.assertRaisesRegex(TokenBucketError, "unknown key"):
            limiter.acquire("other", now=0)

    def test_wait_time_does_not_consume(self) -> None:
        limiter = self.make()
        self.assertEqual(limiter.wait_time("api", now=0, cost=3), 0.0)
        self.assertTrue(limiter.acquire("api", now=0, cost=3).allowed)
        self.assertEqual(limiter.wait_time("api", now=0.5, cost=2), 1.5)

    def test_snapshot_sorted_and_refilled(self) -> None:
        limiter = self.make()
        self.assertEqual(limiter.snapshot(now=0), ())
        limiter.acquire("zeta", now=0)
        limiter.acquire("api", now=0, cost=3)
        limiter.acquire("alpha", now=0)
        self.assertEqual(limiter.snapshot(now=1), (("alpha", 0.5), ("api", 1.0), ("zeta", 0.5)))
        self.assertEqual(limiter.snapshot(now=100), (("alpha", 1.0), ("api", 3.0), ("zeta", 1.0)))

    def test_rejects_clock_going_backwards_across_keys(self) -> None:
        limiter = self.make()
        limiter.acquire("api", now=10)
        with self.assertRaises(TokenBucketError):
            limiter.acquire("other", now=9)
        with self.assertRaises(TokenBucketError):
            limiter.snapshot(now=9.5)

    def test_invalid_request_leaves_state_untouched(self) -> None:
        limiter = self.make()
        with self.assertRaises(TokenBucketError):
            limiter.acquire("api", now=50, cost=4)
        self.assertEqual(limiter.snapshot(now=0), ())

    def test_rejects_invalid_arguments(self) -> None:
        limiter = self.make()
        for bad_cost in (0, -1, 3.5, *BAD_NUMBERS):
            with self.subTest(cost=bad_cost):
                with self.assertRaises(TokenBucketError):
                    limiter.acquire("api", now=0, cost=bad_cost)
                with self.assertRaises(TokenBucketError):
                    limiter.wait_time("api", now=0, cost=bad_cost)
        for bad_now in (-1, *BAD_NUMBERS):
            with self.subTest(now=bad_now):
                with self.assertRaises(TokenBucketError):
                    limiter.acquire("api", now=bad_now)
        for bad_key in ("", "a b", "a\n", 5):
            with self.subTest(key=bad_key):
                with self.assertRaises(TokenBucketError):
                    limiter.acquire(bad_key, now=0)

    def test_rejects_invalid_construction(self) -> None:
        good = BucketConfig(capacity=1, refill_rate=1)
        cases = (
            ([("a", good)], None),
            ({"": good}, None),
            ({"a": (1, 1)}, None),
            ({"a": good}, (1, 1)),
        )
        for configs, default in cases:
            with self.subTest(configs=configs, default=default):
                with self.assertRaises(TokenBucketError):
                    TokenBucketLimiter(configs, default=default)

    def test_deterministic_replay(self) -> None:
        script = [("api", 0, 2), ("x", 0.5, 1), ("api", 0.75, 2), ("x", 1, 1), ("api", 3, 3)]

        def run() -> list[AcquireResult]:
            limiter = self.make()
            return [limiter.acquire(key, now=now, cost=cost) for key, now, cost in script]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
