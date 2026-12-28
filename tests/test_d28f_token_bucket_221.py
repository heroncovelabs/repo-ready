import math
import unittest

from repo_ready.d28f_token_bucket_221 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill,
    simulate,
    wait_time,
)


class TestBucketConfig(unittest.TestCase):
    def test_accepts_positive_numbers(self) -> None:
        config = BucketConfig(capacity=5, refill_rate=0.5)
        self.assertEqual((config.capacity, config.refill_rate), (5, 0.5))

    def test_rejects_non_positive(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -0.5)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, refill_rate=rate)

    def test_rejects_non_finite(self) -> None:
        for bad in [math.inf, -math.inf, math.nan]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=bad, refill_rate=1)
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=bad)

    def test_rejects_wrong_types(self) -> None:
        for bad in [True, "1", None, [1]]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]


class TestBucketState(unittest.TestCase):
    def test_rejects_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-0.1, updated_at=0)

    def test_rejects_bad_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=1, updated_at=math.nan)
        with self.assertRaises(TypeError):
            BucketState(tokens=1, updated_at="0")  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    config = BucketConfig(capacity=10, refill_rate=2)

    def test_adds_tokens_proportional_to_elapsed_time(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=0), self.config, 1.5)
        self.assertEqual(state, BucketState(tokens=4, updated_at=1.5))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=9, updated_at=0), self.config, 100)
        self.assertEqual(state.tokens, 10)

    def test_zero_elapsed_is_identity(self) -> None:
        state = BucketState(tokens=3, updated_at=5)
        self.assertEqual(refill(state, self.config, 5), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=0, updated_at=5), self.config, 4)

    def test_rejects_bad_now(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        with self.assertRaises(ValueError):
            refill(state, self.config, math.inf)
        with self.assertRaises(TypeError):
            refill(state, self.config, None)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    config = BucketConfig(capacity=4, refill_rate=0.5)

    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(wait_time(BucketState(tokens=2, updated_at=0), self.config, 2), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        self.assertEqual(wait_time(BucketState(tokens=1, updated_at=0), self.config, 3), 4.0)

    def test_default_cost_is_one(self) -> None:
        self.assertEqual(wait_time(BucketState(tokens=0, updated_at=0), self.config), 2.0)

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        self.assertEqual(wait_time(BucketState(tokens=0, updated_at=0), self.config, 4), 8.0)

    def test_rejects_invalid_cost(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        for bad in [0, -1, 4.5, math.nan]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    wait_time(state, self.config, bad)
        with self.assertRaises(TypeError):
            wait_time(state, self.config, True)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def make(self) -> TokenBucketLimiter:
        return TokenBucketLimiter(
            BucketConfig(capacity=2, refill_rate=1),
            overrides={"vip": BucketConfig(capacity=5, refill_rate=4)},
        )

    def test_new_key_starts_full(self) -> None:
        limiter = self.make()
        self.assertEqual(limiter.peek("a", 10), BucketState(tokens=2, updated_at=10))
        self.assertEqual(limiter.snapshot(10), [])

    def test_burst_then_deny_with_wait_estimate(self) -> None:
        limiter = self.make()
        self.assertTrue(limiter.try_acquire("a", 0).allowed)
        self.assertTrue(limiter.try_acquire("a", 0).allowed)
        denied = limiter.try_acquire("a", 0)
        self.assertEqual(
            denied,
            Decision(key="a", at=0, cost=1, allowed=False, tokens_remaining=0, wait_seconds=1.0),
        )
        self.assertTrue(limiter.try_acquire("a", denied.wait_seconds).allowed)

    def test_wait_time_is_exact_for_fractional_rates(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=0.3))
        limiter.try_acquire("k", 0)
        wait = limiter.wait_time("k", 0)
        self.assertAlmostEqual(wait, 1 / 0.3)
        self.assertFalse(limiter.try_acquire("k", wait / 2).allowed)
        self.assertTrue(limiter.try_acquire("k", wait).allowed)

    def test_denied_request_does_not_consume(self) -> None:
        limiter = self.make()
        limiter.try_acquire("a", 0, cost=2)
        denied = limiter.try_acquire("a", 0.5, cost=2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens_remaining, 0.5)
        self.assertEqual(denied.wait_seconds, 1.5)

    def test_keys_are_independent_and_use_overrides(self) -> None:
        limiter = self.make()
        limiter.try_acquire("a", 0, cost=2)
        self.assertTrue(limiter.try_acquire("b", 0, cost=2).allowed)
        self.assertEqual(limiter.config_for("vip").capacity, 5)
        self.assertEqual(limiter.try_acquire("vip", 0, cost=5).tokens_remaining, 0)
        self.assertEqual(limiter.wait_time("vip", 0, cost=2), 0.5)

    def test_peek_and_wait_time_do_not_mutate(self) -> None:
        limiter = self.make()
        limiter.try_acquire("a", 0, cost=2)
        limiter.peek("a", 1)
        limiter.wait_time("a", 1)
        self.assertEqual(limiter.snapshot(0), [("a", BucketState(tokens=0, updated_at=0))])

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = self.make()
        for key in ["zeta", "alpha", "mid"]:
            limiter.try_acquire(key, 0)
        self.assertEqual([key for key, _ in limiter.snapshot(1)], ["alpha", "mid", "zeta"])
        self.assertTrue(all(state.tokens == 2 for _, state in limiter.snapshot(1)))

    def test_rejects_time_going_backwards(self) -> None:
        limiter = self.make()
        limiter.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 4)

    def test_rejects_invalid_keys(self) -> None:
        limiter = self.make()
        with self.assertRaises(ValueError):
            limiter.try_acquire("", 0)
        with self.assertRaises(ValueError):
            limiter.try_acquire("   ", 0)
        with self.assertRaises(TypeError):
            limiter.try_acquire(1, 0)  # type: ignore[arg-type]

    def test_rejects_cost_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            self.make().try_acquire("a", 0, cost=3)

    def test_rejects_invalid_constructor_args(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketConfig(1, 1), {"a": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(BucketConfig(1, 1), {"": BucketConfig(1, 1)})


class TestSimulate(unittest.TestCase):
    def make(self) -> TokenBucketLimiter:
        return TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))

    def test_empty_requests(self) -> None:
        self.assertEqual(simulate(self.make(), []), [])

    def test_orders_by_time_then_input_order(self) -> None:
        decisions = simulate(
            self.make(),
            [
                {"key": "b", "at": 1},
                {"key": "a", "at": 0, "cost": 2},
                {"key": "a", "at": 1},
                {"key": "c", "at": 0},
            ],
        )
        self.assertEqual(
            [(d.key, d.at, d.allowed) for d in decisions],
            [("a", 0, True), ("c", 0, True), ("b", 1, True), ("a", 1, True)],
        )

    def test_is_deterministic(self) -> None:
        requests = [{"key": "k", "at": t / 4} for t in range(12)]
        self.assertEqual(simulate(self.make(), requests), simulate(self.make(), requests))

    def test_malformed_records_name_index_and_leave_limiter_untouched(self) -> None:
        cases = [
            ([{"key": "a", "at": 0}, "oops"], TypeError),
            ([{"key": "a"}], ValueError),
            ([{"at": 0}], ValueError),
            ([{"key": "a", "at": 0, "extra": 1}], ValueError),
            ([{"key": "", "at": 0}], ValueError),
            ([{"key": 7, "at": 0}], TypeError),
            ([{"key": "a", "at": "0"}], TypeError),
            ([{"key": "a", "at": math.nan}], ValueError),
            ([{"key": "a", "at": 0, "cost": 0}], ValueError),
            ([{"key": "a", "at": 0, "cost": 3}], ValueError),
        ]
        for requests, error in cases:
            with self.subTest(requests=requests):
                limiter = self.make()
                with self.assertRaisesRegex(error, r"request \d"):
                    simulate(limiter, requests)
                self.assertEqual(limiter.snapshot(0), [])


if __name__ == "__main__":
    unittest.main()
