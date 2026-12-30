import math
import unittest

from repo_ready.d30a_token_bucket_101 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    process_requests,
    refill,
    wait_time,
)

BAD_NUMBERS = (True, "1", None, math.nan, math.inf, -math.inf, [1], 10**400)


class TestBucketConfig(unittest.TestCase):
    def test_accepts_and_normalises_numbers(self) -> None:
        config = BucketConfig(capacity=5, refill_rate=0.5)
        self.assertEqual(config.capacity, 5.0)
        self.assertIsInstance(config.capacity, float)
        self.assertEqual(config.refill_rate, 0.5)

    def test_rejects_invalid_values(self) -> None:
        for bad in BAD_NUMBERS + (0, -1, -0.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=bad, refill_rate=1)
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=bad)


class TestBucketState(unittest.TestCase):
    def test_accepts_zero_boundaries(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        self.assertEqual((state.tokens, state.updated_at), (0.0, 0.0))

    def test_rejects_invalid_values(self) -> None:
        for bad in BAD_NUMBERS + (-1, -0.001):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketState(tokens=bad, updated_at=0)
                with self.assertRaises(ValueError):
                    BucketState(tokens=0, updated_at=bad)


class TestRefill(unittest.TestCase):
    config = BucketConfig(capacity=10, refill_rate=2)

    def test_adds_tokens_linearly(self) -> None:
        state = refill(self.config, BucketState(tokens=1, updated_at=3), 5.5)
        self.assertEqual(state, BucketState(tokens=6, updated_at=5.5))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(self.config, BucketState(tokens=9, updated_at=0), 100)
        self.assertEqual(state.tokens, 10.0)

    def test_zero_elapsed_is_identity(self) -> None:
        state = BucketState(tokens=4, updated_at=7)
        self.assertEqual(refill(self.config, state, 7), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(self.config, BucketState(tokens=1, updated_at=5), 4.999)

    def test_rejects_tokens_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            refill(self.config, BucketState(tokens=11, updated_at=0), 1)

    def test_rejects_invalid_now(self) -> None:
        for bad in BAD_NUMBERS + (-1,):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    refill(self.config, BucketState(tokens=0, updated_at=0), bad)


class TestWaitTime(unittest.TestCase):
    config = BucketConfig(capacity=4, refill_rate=0.5)

    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(tokens=1, updated_at=0), 0), 0.0)

    def test_exact_boundary_is_zero(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(tokens=3, updated_at=0), 0, 3), 0.0)

    def test_estimates_deficit_over_rate(self) -> None:
        state = BucketState(tokens=0.5, updated_at=0)
        self.assertEqual(wait_time(self.config, state, 0, 2), 3.0)
        self.assertEqual(wait_time(self.config, state, 1, 2), 2.0)

    def test_full_capacity_cost_is_allowed(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(tokens=0, updated_at=0), 0, 4), 8.0)

    def test_rejects_cost_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            wait_time(self.config, BucketState(tokens=4, updated_at=0), 0, 4.5)

    def test_rejects_invalid_cost(self) -> None:
        for bad in BAD_NUMBERS + (0, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    wait_time(self.config, BucketState(tokens=4, updated_at=0), 0, bad)


class TestTokenBucketLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(
            BucketConfig(capacity=2, refill_rate=1),
            overrides={"vip": BucketConfig(capacity=5, refill_rate=0.25)},
        )

    def test_new_key_starts_full_and_burst_is_capped(self) -> None:
        first = self.limiter.try_acquire("a", 0)
        second = self.limiter.try_acquire("a", 0)
        third = self.limiter.try_acquire("a", 0)
        self.assertEqual(first, Decision("a", 0.0, 1.0, True, 1.0, 0.0))
        self.assertEqual(second, Decision("a", 0.0, 1.0, True, 0.0, 0.0))
        self.assertEqual(third, Decision("a", 0.0, 1.0, False, 0.0, 1.0))

    def test_denied_request_consumes_nothing(self) -> None:
        self.limiter.try_acquire("a", 0, 2)
        denied = self.limiter.try_acquire("a", 0.5, 2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.5)
        self.assertEqual(denied.retry_after, 1.5)
        self.assertTrue(self.limiter.try_acquire("a", 2, 2).allowed)

    def test_keys_are_independent(self) -> None:
        self.limiter.try_acquire("a", 0, 2)
        self.assertEqual(self.limiter.available("a", 0), 0.0)
        self.assertEqual(self.limiter.available("b", 0), 2.0)

    def test_overrides_apply_per_key(self) -> None:
        self.assertEqual(self.limiter.config_for("vip").capacity, 5.0)
        self.assertEqual(self.limiter.config_for("other").capacity, 2.0)
        decision = self.limiter.try_acquire("vip", 0, 5)
        self.assertTrue(decision.allowed)
        self.assertEqual(self.limiter.wait_time("vip", 0, 1), 4.0)

    def test_refill_never_exceeds_ceiling(self) -> None:
        self.limiter.try_acquire("a", 0, 2)
        self.assertEqual(self.limiter.available("a", 1000), 2.0)

    def test_read_only_queries_do_not_mutate(self) -> None:
        self.limiter.available("a", 5)
        self.limiter.wait_time("a", 5)
        self.assertEqual(self.limiter.snapshot(), ())

    def test_snapshot_is_sorted_by_key(self) -> None:
        for key in ("zeta", "alpha", "mid"):
            self.limiter.try_acquire(key, 1)
        self.assertEqual([key for key, _ in self.limiter.snapshot()], ["alpha", "mid", "zeta"])
        self.assertEqual(self.limiter.snapshot()[0][1], BucketState(tokens=1, updated_at=1))

    def test_rejects_time_going_backwards_per_key(self) -> None:
        self.limiter.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("a", 4)
        self.assertTrue(self.limiter.try_acquire("b", 4).allowed)

    def test_rejects_invalid_keys(self) -> None:
        for bad in ("", " ", " a", "a\n", None, 1, b"a"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire(bad, 0)

    def test_rejects_invalid_cost_and_now(self) -> None:
        for bad in BAD_NUMBERS + (-1,):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire("a", bad)
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire("a", 0, bad)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("a", 0, 0)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("a", 0, 3)
        self.assertEqual(self.limiter.snapshot(), ())

    def test_rejects_invalid_construction(self) -> None:
        default = BucketConfig(capacity=1, refill_rate=1)
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})
        with self.assertRaises(ValueError):
            TokenBucketLimiter(default, overrides=[("a", default)])
        with self.assertRaises(ValueError):
            TokenBucketLimiter(default, overrides={"": default})
        with self.assertRaises(ValueError):
            TokenBucketLimiter(default, overrides={"a": (1, 1)})


class TestProcessRequests(unittest.TestCase):
    def make_limiter(self) -> TokenBucketLimiter:
        return TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=1))

    def test_empty_input(self) -> None:
        self.assertEqual(process_requests(self.make_limiter(), []), [])

    def test_sorts_by_time_and_keeps_ties_stable(self) -> None:
        records = [
            {"key": "a", "at": 2},
            {"key": "b", "at": 0},
            {"key": "a", "at": 0},
            {"key": "a", "at": 0.5},
        ]
        decisions = process_requests(self.make_limiter(), records)
        self.assertEqual(
            [(d.key, d.at, d.allowed) for d in decisions],
            [("b", 0.0, True), ("a", 0.0, True), ("a", 0.5, False), ("a", 2.0, True)],
        )
        self.assertEqual(decisions[2].retry_after, 0.5)

    def test_is_deterministic(self) -> None:
        records = [{"key": k, "at": t, "cost": 0.5} for k in ("x", "y") for t in (0, 0.25, 0.5, 3)]
        self.assertEqual(
            process_requests(self.make_limiter(), records),
            process_requests(self.make_limiter(), records),
        )

    def test_malformed_records_are_rejected_before_any_apply(self) -> None:
        bad_records = (
            ["not a mapping"],
            [{"at": 0}],
            [{"key": "a"}],
            [{"key": "a", "at": 0, "extra": 1}],
            [{"key": "", "at": 0}],
            [{"key": "a", "at": -1}],
            [{"key": "a", "at": "0"}],
            [{"key": "a", "at": 0, "cost": 0}],
            [{"key": "a", "at": 0, "cost": True}],
            [{"key": "a", "at": 0, "cost": math.nan}],
            [{"key": "a", "at": 0, "cost": 1.5}],
        )
        for records in bad_records:
            with self.subTest(records=records):
                limiter = self.make_limiter()
                with self.assertRaises(ValueError):
                    process_requests(limiter, [{"key": "ok", "at": 0}] + records)
                self.assertEqual(limiter.snapshot(), ())

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1"):
            process_requests(self.make_limiter(), [{"key": "a", "at": 0}, {"key": "a", "at": -2}])


if __name__ == "__main__":
    unittest.main()
