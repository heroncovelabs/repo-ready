import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_token_bucket_191 import (
    BucketConfig,
    Decision,
    TokenBucketLimiter,
    replay_requests,
)

HUGE = 10**400


class TestBucketConfig(unittest.TestCase):
    def test_stores_floats(self) -> None:
        cfg = BucketConfig(capacity=5, refill_per_second=2)
        self.assertEqual(cfg.capacity, 5.0)
        self.assertIsInstance(cfg.capacity, float)
        self.assertEqual(cfg.refill_per_second, 2.0)

    def test_zero_refill_is_allowed(self) -> None:
        self.assertEqual(BucketConfig(1, 0).refill_per_second, 0.0)

    def test_capacity_must_be_positive(self) -> None:
        for bad in (0, -1, 0.0, -0.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=bad, refill_per_second=1)

    def test_refill_must_not_be_negative(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, refill_per_second=-0.1)

    def test_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=True, refill_per_second=1)
        with self.assertRaises(TypeError):
            BucketConfig(capacity=1, refill_per_second=False)

    def test_rejects_non_numbers(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity="5", refill_per_second=1)
        with self.assertRaises(TypeError):
            BucketConfig(capacity=None, refill_per_second=1)
        with self.assertRaises(TypeError):
            BucketConfig(capacity=[1], refill_per_second=1)

    def test_rejects_nan_and_infinity(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=bad, refill_per_second=1)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=1, refill_per_second=bad)

    def test_rejects_integer_too_large_for_float(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=HUGE, refill_per_second=1)

    def test_is_frozen(self) -> None:
        cfg = BucketConfig(1, 1)
        with self.assertRaises(FrozenInstanceError):
            cfg.capacity = 2  # type: ignore[misc]


class TestLimiterConstruction(unittest.TestCase):
    def test_requires_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter((1, 1))  # type: ignore[arg-type]

    def test_starts_empty(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(3, 1))
        self.assertEqual(limiter.keys(), ())
        self.assertEqual(limiter.config, BucketConfig(3, 1))


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full_and_burst_is_capped(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=3, refill_per_second=1))
        results = [limiter.acquire("a", 0).allowed for _ in range(4)]
        self.assertEqual(results, [True, True, True, False])

    def test_decision_fields(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        first = limiter.acquire("k", 0, cost=2)
        self.assertEqual(
            first, Decision(key="k", allowed=True, cost=2.0, tokens_remaining=0.0, retry_after=0.0)
        )
        denied = limiter.acquire("k", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens_remaining, 0.0)
        self.assertEqual(denied.retry_after, 1.0)

    def test_linear_refill(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=10, refill_per_second=2))
        limiter.acquire("k", 0, cost=10)
        self.assertEqual(limiter.tokens("k", 0.5), 1.0)
        d = limiter.acquire("k", 1.5, cost=3)
        self.assertTrue(d.allowed)
        self.assertEqual(d.tokens_remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=4, refill_per_second=100))
        limiter.acquire("k", 0, cost=4)
        self.assertEqual(limiter.tokens("k", 1000), 4.0)

    def test_denied_request_still_records_refill(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=4, refill_per_second=1))
        limiter.acquire("k", 0, cost=4)
        self.assertFalse(limiter.acquire("k", 1, cost=2).allowed)
        self.assertEqual(limiter.tokens("k", 1), 1.0)
        self.assertTrue(limiter.acquire("k", 2, cost=2).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 0))
        self.assertTrue(limiter.acquire("a", 0).allowed)
        self.assertFalse(limiter.acquire("a", 0).allowed)
        self.assertTrue(limiter.acquire("b", 0).allowed)
        self.assertEqual(limiter.keys(), ("a", "b"))

    def test_zero_refill_never_recovers(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 0))
        limiter.acquire("k", 0)
        d = limiter.acquire("k", 10**6)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after, math.inf)

    def test_fractional_cost(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 1))
        self.assertTrue(limiter.acquire("k", 0, cost=0.5).allowed)
        self.assertTrue(limiter.acquire("k", 0, cost=0.5).allowed)
        self.assertFalse(limiter.acquire("k", 0, cost=0.5).allowed)

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(5, 1))
        self.assertTrue(limiter.acquire("k", 0, cost=5).allowed)

    def test_repeated_identical_calls_are_deterministic(self) -> None:
        def run() -> list[Decision]:
            limiter = TokenBucketLimiter(BucketConfig(2, 0.5))
            return [limiter.acquire("k", t * 0.7, cost=1) for t in range(8)]

        self.assertEqual(run(), run())


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        self.assertEqual(limiter.wait_time("k", 0), 0.0)

    def test_estimates_time_until_cost_available(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=4, refill_per_second=2))
        limiter.acquire("k", 0, cost=4)
        self.assertEqual(limiter.wait_time("k", 0, cost=3), 1.5)
        self.assertEqual(limiter.wait_time("k", 1, cost=3), 0.5)

    def test_matches_acquire_retry_after(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 0.25))
        limiter.acquire("k", 0, cost=2)
        expected = limiter.wait_time("k", 0, cost=1)
        self.assertEqual(limiter.acquire("k", 0).retry_after, expected)
        self.assertTrue(limiter.acquire("k", expected, cost=1).allowed)

    def test_infinite_when_no_refill(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 0))
        limiter.acquire("k", 0)
        self.assertEqual(limiter.wait_time("k", 5), math.inf)

    def test_does_not_mutate_state(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        limiter.acquire("k", 0, cost=2)
        limiter.wait_time("k", 1)
        self.assertEqual(limiter.tokens("k", 1), 1.0)
        self.assertEqual(limiter.keys(), ("k",))

    def test_wait_for_unknown_key_is_zero(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        self.assertEqual(limiter.wait_time("new", 0), 0.0)
        self.assertEqual(limiter.keys(), ())

    def test_cost_above_capacity_is_error(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        with self.assertRaises(ValueError):
            limiter.wait_time("k", 0, cost=3)
        with self.assertRaises(ValueError):
            limiter.acquire("k", 0, cost=3)


class TestTokensAndKeys(unittest.TestCase):
    def test_tokens_for_unknown_key_is_capacity(self) -> None:
        self.assertEqual(TokenBucketLimiter(BucketConfig(7, 1)).tokens("x", 0), 7.0)

    def test_keys_sorted(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 1))
        for key in ("zeta", "alpha", "mid"):
            limiter.acquire(key, 0)
        self.assertEqual(limiter.keys(), ("alpha", "mid", "zeta"))


class TestTimeValidation(unittest.TestCase):
    def test_time_going_backwards_is_error(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        limiter.acquire("k", 5)
        with self.assertRaises(ValueError):
            limiter.acquire("k", 4)
        with self.assertRaises(ValueError):
            limiter.tokens("k", 4)
        with self.assertRaises(ValueError):
            limiter.wait_time("k", 4)

    def test_other_keys_may_have_earlier_time(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        limiter.acquire("a", 10)
        self.assertTrue(limiter.acquire("b", 0).allowed)

    def test_rejects_bool_now(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        with self.assertRaises(TypeError):
            limiter.acquire("k", True)

    def test_rejects_non_numeric_now(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        for bad in ("1", None, [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                limiter.acquire("k", bad)

    def test_rejects_nan_and_infinite_now(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        for bad in (math.nan, math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                limiter.acquire("k", bad)

    def test_rejects_huge_integer_now(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        with self.assertRaises(ValueError):
            limiter.acquire("k", HUGE)
        with self.assertRaises(ValueError):
            limiter.tokens("k", HUGE)

    def test_negative_time_is_allowed_as_origin(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 1))
        self.assertTrue(limiter.acquire("k", -5).allowed)


class TestKeyValidation(unittest.TestCase):
    def test_rejects_empty_key(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 1))
        with self.assertRaises(ValueError):
            limiter.acquire("", 0)

    def test_rejects_non_string_keys(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 1))
        for bad in (None, 1, b"k", ["k"], ("k",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                limiter.acquire(bad, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.tokens(["k"], 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.wait_time(None, 0)  # type: ignore[arg-type]


class TestCostValidation(unittest.TestCase):
    def test_rejects_zero_and_negative_cost(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        for bad in (0, -1, -0.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                limiter.acquire("k", 0, cost=bad)

    def test_rejects_bool_and_non_numeric_cost(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        for bad in (True, "1", None, [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                limiter.acquire("k", 0, cost=bad)

    def test_rejects_nan_and_huge_cost(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        with self.assertRaises(ValueError):
            limiter.acquire("k", 0, cost=math.nan)
        with self.assertRaises(ValueError):
            limiter.acquire("k", 0, cost=HUGE)

    def test_invalid_cost_does_not_change_state(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(2, 1))
        with self.assertRaises(ValueError):
            limiter.acquire("k", 0, cost=0)
        self.assertEqual(limiter.keys(), ())


class TestReplayRequests(unittest.TestCase):
    CFG = BucketConfig(capacity=2, refill_per_second=1)

    def test_basic_replay(self) -> None:
        records = [
            {"key": "a", "at": 0},
            {"key": "a", "at": 0},
            {"key": "a", "at": 0},
            {"key": "a", "at": 1, "cost": 1},
        ]
        decisions = replay_requests(self.CFG, records)
        self.assertEqual([d.allowed for d in decisions], [True, True, False, True])

    def test_empty_input_returns_empty_tuple(self) -> None:
        self.assertEqual(replay_requests(self.CFG, []), ())
        self.assertEqual(replay_requests(self.CFG, iter(())), ())

    def test_orders_by_time_then_key_then_position(self) -> None:
        records = [
            {"key": "b", "at": 0},
            {"key": "a", "at": 0},
            {"key": "a", "at": 0},
            {"key": "c", "at": -1},
        ]
        decisions = replay_requests(BucketConfig(1, 0), records)
        self.assertEqual([(d.key, d.allowed) for d in decisions],
                         [("c", True), ("a", True), ("a", False), ("b", True)])

    def test_same_records_in_any_input_order_give_same_result(self) -> None:
        records = [
            {"key": "a", "at": 0.5},
            {"key": "b", "at": 0.5},
            {"key": "a", "at": 0.5},
            {"key": "a", "at": 2},
        ]
        forward = replay_requests(BucketConfig(1, 0.5), records)
        backward = replay_requests(BucketConfig(1, 0.5), list(reversed(records)))
        self.assertEqual(
            [(d.key, d.allowed, d.tokens_remaining) for d in forward],
            [(d.key, d.allowed, d.tokens_remaining) for d in backward],
        )

    def test_accepts_generator(self) -> None:
        gen = ({"key": "a", "at": i} for i in range(2))
        self.assertEqual(len(replay_requests(self.CFG, gen)), 2)

    def test_rejects_non_config(self) -> None:
        with self.assertRaises(TypeError):
            replay_requests({"capacity": 1}, [])  # type: ignore[arg-type]

    def test_rejects_non_iterable_requests(self) -> None:
        with self.assertRaises(TypeError):
            replay_requests(self.CFG, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay_requests(self.CFG, {"key": "a", "at": 0})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay_requests(self.CFG, "ab")  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self) -> None:
        for bad in (["a", 0], ("a", 0), "a", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                replay_requests(self.CFG, [{"key": "a", "at": 0}, bad])

    def test_rejects_missing_fields(self) -> None:
        with self.assertRaises(ValueError):
            replay_requests(self.CFG, [{"at": 0}])
        with self.assertRaises(ValueError):
            replay_requests(self.CFG, [{"key": "a"}])

    def test_rejects_unknown_fields(self) -> None:
        with self.assertRaises(ValueError):
            replay_requests(self.CFG, [{"key": "a", "at": 0, "weight": 2}])

    def test_rejects_bad_field_values(self) -> None:
        bad_records = [
            {"key": "", "at": 0},
            {"key": 1, "at": 0},
            {"key": "a", "at": True},
            {"key": "a", "at": math.nan},
            {"key": "a", "at": HUGE},
            {"key": "a", "at": 0, "cost": None},
            {"key": "a", "at": 0, "cost": 0},
            {"key": "a", "at": 0, "cost": 3},
        ]
        for record in bad_records:
            with self.subTest(record=record), self.assertRaises((TypeError, ValueError)):
                replay_requests(self.CFG, [record])

    def test_validation_failure_aborts_whole_batch(self) -> None:
        records = [{"key": "a", "at": 0}, {"key": "a", "at": "later"}]
        with self.assertRaises(TypeError):
            replay_requests(self.CFG, records)

    def test_record_mapping_not_mutated(self) -> None:
        record = {"key": "a", "at": 0}
        replay_requests(self.CFG, [record])
        self.assertEqual(record, {"key": "a", "at": 0})


if __name__ == "__main__":
    unittest.main()
