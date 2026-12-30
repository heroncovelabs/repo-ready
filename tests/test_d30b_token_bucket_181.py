import math
import unittest

from repo_ready.d30b_token_bucket_181 import (
    BucketConfig,
    BucketSnapshot,
    Decision,
    TokenBucketLimiter,
    parse_bucket_configs,
    refill,
    wait_seconds,
)

BAD_NUMBERS = (True, False, "1", None, [1], math.nan, math.inf, -math.inf, 10**400)


def make_limiter() -> TokenBucketLimiter:
    return TokenBucketLimiter(
        {
            "search": BucketConfig(capacity=2, refill_per_second=0.5),
            "api": BucketConfig(capacity=10, refill_per_second=2),
        }
    )


class TestBucketConfig(unittest.TestCase):
    def test_accepts_ints_and_floats(self) -> None:
        config = BucketConfig(capacity=5, refill_per_second=0.25)
        self.assertEqual((config.capacity, config.refill_per_second), (5, 0.25))

    def test_rejects_invalid_values(self) -> None:
        for value in (*BAD_NUMBERS, 0, 0.0, -0.0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=value, refill_per_second=1)
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_per_second=value)


class TestRefill(unittest.TestCase):
    def test_adds_rate_times_elapsed(self) -> None:
        self.assertEqual(refill(1, 10, 2, 1.5), 4.0)

    def test_caps_at_capacity(self) -> None:
        self.assertEqual(refill(9, 10, 2, 100), 10.0)

    def test_zero_elapsed_and_boundaries(self) -> None:
        self.assertEqual(refill(0, 10, 2, 0), 0.0)
        self.assertEqual(refill(10, 10, 2, 0), 10.0)
        self.assertEqual(refill(0, 10, 2, 5), 10.0)

    def test_rejects_invalid_input(self) -> None:
        for value in BAD_NUMBERS + (-1,):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    refill(value, 10, 2, 1)
                with self.assertRaises(ValueError):
                    refill(1, 10, 2, value)
        with self.assertRaises(ValueError):
            refill(11, 10, 2, 1)
        with self.assertRaises(ValueError):
            refill(1, 0, 2, 1)
        with self.assertRaises(ValueError):
            refill(1, 10, 0, 1)


class TestWaitSeconds(unittest.TestCase):
    def test_deficit_over_rate(self) -> None:
        self.assertEqual(wait_seconds(1, 4, 2), 1.5)

    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(wait_seconds(4, 4, 2), 0.0)
        self.assertEqual(wait_seconds(5, 4, 2), 0.0)

    def test_never_rounds_below_exact_wait(self) -> None:
        wait = wait_seconds(0, 1, 3)
        self.assertGreaterEqual(wait * 3, 1)

    def test_rejects_invalid_input(self) -> None:
        for value in BAD_NUMBERS:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    wait_seconds(value, 1, 1)
        for value in BAD_NUMBERS + (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    wait_seconds(0, value, 1)
                with self.assertRaises(ValueError):
                    wait_seconds(0, 1, value)


class TestParseBucketConfigs(unittest.TestCase):
    def test_builds_sorted_configs(self) -> None:
        configs = parse_bucket_configs(
            [
                {"key": "zeta", "capacity": 3, "refill_per_second": 1},
                {"key": "alpha", "capacity": 1.5, "refill_per_second": 0.5},
            ]
        )
        self.assertEqual(list(configs), ["alpha", "zeta"])
        self.assertEqual(configs["alpha"], BucketConfig(1.5, 0.5))

    def test_empty_input(self) -> None:
        self.assertEqual(parse_bucket_configs([]), {})
        self.assertEqual(parse_bucket_configs(iter(())), {})

    def test_rejects_malformed_records(self) -> None:
        good = {"key": "api", "capacity": 1, "refill_per_second": 1}
        malformed = [
            "api",
            None,
            ["api", 1, 1],
            {"key": "api", "capacity": 1},
            {**good, "burst": 2},
            {**good, "key": ""},
            {**good, "key": " api"},
            {**good, "key": "api\n"},
            {**good, "key": "a b"},
            {**good, "key": "x" * 129},
            {**good, "key": 7},
            {**good, "capacity": 0},
            {**good, "capacity": "1"},
            {**good, "refill_per_second": -1},
            {**good, "refill_per_second": math.nan},
        ]
        for record in malformed:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    parse_bucket_configs([record])

    def test_rejects_duplicate_keys(self) -> None:
        record = {"key": "api", "capacity": 1, "refill_per_second": 1}
        with self.assertRaises(ValueError):
            parse_bucket_configs([record, dict(record)])

    def test_rejects_non_iterable_records(self) -> None:
        for records in (None, 5, "api", b"api", {"key": "api"}):
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    parse_bucket_configs(records)

    def test_accepts_longest_key(self) -> None:
        key = "k" * 128
        configs = parse_bucket_configs([{"key": key, "capacity": 1, "refill_per_second": 1}])
        self.assertEqual(list(configs), [key])


class TestTokenBucketLimiter(unittest.TestCase):
    def test_starts_full_with_sorted_keys(self) -> None:
        limiter = make_limiter()
        self.assertEqual(limiter.keys, ("api", "search"))
        self.assertEqual(
            limiter.snapshot(0),
            (BucketSnapshot("api", 10.0, 10.0), BucketSnapshot("search", 2.0, 2.0)),
        )

    def test_empty_limiter(self) -> None:
        limiter = TokenBucketLimiter({})
        self.assertEqual(limiter.keys, ())
        self.assertEqual(limiter.snapshot(5), ())

    def test_burst_then_deny_with_wait(self) -> None:
        limiter = make_limiter()
        self.assertEqual(limiter.acquire("search", 0), Decision("search", True, 1.0, 0.0))
        self.assertEqual(limiter.acquire("search", 0), Decision("search", True, 0.0, 0.0))
        self.assertEqual(limiter.acquire("search", 0), Decision("search", False, 0.0, 2.0))
        self.assertEqual(limiter.acquire("search", 1), Decision("search", False, 0.5, 1.0))
        self.assertEqual(limiter.acquire("search", 2), Decision("search", True, 0.0, 0.0))

    def test_denied_acquire_does_not_consume(self) -> None:
        limiter = make_limiter()
        limiter.acquire("api", 0, cost=9)
        self.assertFalse(limiter.acquire("api", 0, cost=5).allowed)
        self.assertEqual(limiter.tokens("api", 0), 1.0)

    def test_refill_is_capped_at_burst_ceiling(self) -> None:
        limiter = make_limiter()
        limiter.acquire("api", 0, cost=10)
        self.assertEqual(limiter.tokens("api", 2), 4.0)
        self.assertEqual(limiter.tokens("api", 1000), 10.0)

    def test_keys_are_independent(self) -> None:
        limiter = make_limiter()
        limiter.acquire("search", 0, cost=2)
        self.assertTrue(limiter.acquire("api", 0, cost=10).allowed)
        self.assertEqual(limiter.tokens("search", 0), 0.0)

    def test_wait_time_matches_acquire(self) -> None:
        limiter = make_limiter()
        limiter.acquire("api", 0, cost=10)
        self.assertEqual(limiter.wait_time("api", 0, cost=3), 1.5)
        self.assertEqual(limiter.wait_time("api", 1.5, cost=3), 0.0)
        self.assertTrue(limiter.acquire("api", 1.5, cost=3).allowed)

    def test_waiting_reported_time_always_succeeds(self) -> None:
        limiter = TokenBucketLimiter({"slow": BucketConfig(1, 0.3)}, start=0.1)
        limiter.acquire("slow", 0.1)
        wait = limiter.acquire("slow", 0.1).wait_seconds
        self.assertGreater(wait, 0)
        self.assertTrue(limiter.acquire("slow", 0.1 + wait).allowed)

    def test_fractional_and_full_capacity_costs(self) -> None:
        limiter = make_limiter()
        self.assertEqual(limiter.acquire("api", 0, cost=0.5).tokens_remaining, 9.5)
        self.assertTrue(limiter.acquire("search", 0, cost=2).allowed)

    def test_custom_start_time(self) -> None:
        limiter = TokenBucketLimiter({"api": BucketConfig(4, 1)}, start=100)
        limiter.acquire("api", 100, cost=4)
        self.assertEqual(limiter.tokens("api", 102), 2.0)
        with self.assertRaises(ValueError):
            limiter.tokens("api", 99)

    def test_deterministic_replay(self) -> None:
        calls = [("api", 0, 4), ("search", 0.5, 1), ("api", 0.5, 7), ("search", 1, 2), ("api", 3, 6)]

        def replay() -> list[Decision]:
            limiter = make_limiter()
            return [limiter.acquire(key, now, cost) for key, now, cost in calls]

        self.assertEqual(replay(), replay())

    def test_rejects_time_going_backwards_without_state_change(self) -> None:
        limiter = make_limiter()
        limiter.acquire("api", 5, cost=10)
        with self.assertRaises(ValueError):
            limiter.acquire("api", 4)
        self.assertEqual(limiter.tokens("api", 5), 0.0)

    def test_rejects_unknown_and_malformed_keys(self) -> None:
        limiter = make_limiter()
        for key in ("missing", "", "API ", None, 3):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    limiter.acquire(key, 0)
                with self.assertRaises(ValueError):
                    limiter.wait_time(key, 0)
                with self.assertRaises(ValueError):
                    limiter.tokens(key, 0)

    def test_rejects_invalid_cost(self) -> None:
        limiter = make_limiter()
        for cost in (*BAD_NUMBERS, 0, -1, 2.0000001, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    limiter.acquire("search", 0, cost=cost)
                with self.assertRaises(ValueError):
                    limiter.wait_time("search", 0, cost=cost)

    def test_rejects_invalid_now(self) -> None:
        limiter = make_limiter()
        for now in BAD_NUMBERS + (-1,):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    limiter.acquire("api", now)
                with self.assertRaises(ValueError):
                    limiter.snapshot(now)

    def test_rejects_invalid_construction(self) -> None:
        config = BucketConfig(1, 1)
        for configs in (None, [("api", config)], {"api": (1, 1)}, {"": config}, {5: config}):
            with self.subTest(configs=configs):
                with self.assertRaises(ValueError):
                    TokenBucketLimiter(configs)
        for start in BAD_NUMBERS + (-1,):
            with self.subTest(start=start):
                with self.assertRaises(ValueError):
                    TokenBucketLimiter({"api": config}, start=start)


if __name__ == "__main__":
    unittest.main()
