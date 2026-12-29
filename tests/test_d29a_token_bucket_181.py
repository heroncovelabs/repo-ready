import unittest

from repo_ready.d29a_token_bucket_181 import (
    AcquireResult,
    BucketState,
    TokenBucketConfig,
    TokenBucketLimiter,
)


def _limiter(capacity: int = 3, amount: int = 1, period: int = 1) -> TokenBucketLimiter:
    return TokenBucketLimiter(
        TokenBucketConfig(capacity=capacity, refill_amount=amount, refill_period=period)
    )


class TestConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        cfg = TokenBucketConfig(capacity=5)
        self.assertEqual((cfg.capacity, cfg.refill_amount, cfg.refill_period), (5, 1, 1))

    def test_capacity_units(self) -> None:
        self.assertEqual(TokenBucketConfig(capacity=4, refill_period=3).capacity_units, 12)

    def test_rejects_non_int(self) -> None:
        for value in ("3", 3.0, None, True, [3]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    TokenBucketConfig(capacity=value)  # type: ignore[arg-type]

    def test_rejects_out_of_range(self) -> None:
        for kwargs in (
            {"capacity": 0},
            {"capacity": -1},
            {"capacity": 1, "refill_amount": 0},
            {"capacity": 1, "refill_period": 0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TokenBucketConfig(**kwargs)

    def test_refill_amount_rejects_bool_and_float(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=1, refill_amount=True)
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=1, refill_period=1.0)


class TestBucketState(unittest.TestCase):
    def test_valid_state(self) -> None:
        state = BucketState(key="a", units=0, updated_at=0)
        self.assertEqual(state.key, "a")

    def test_rejects_bad_key(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(key=1, units=0, updated_at=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BucketState(key="", units=0, updated_at=0)

    def test_rejects_bad_numbers(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(key="a", units=-1, updated_at=0)
        with self.assertRaises(ValueError):
            BucketState(key="a", units=0, updated_at=-1)
        with self.assertRaises(TypeError):
            BucketState(key="a", units=None, updated_at=0)  # type: ignore[arg-type]


class TestLimiterConstruction(unittest.TestCase):
    def test_rejects_non_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]

    def test_from_states_rejects_non_iterable(self) -> None:
        cfg = TokenBucketConfig(capacity=2)
        with self.assertRaises(TypeError):
            TokenBucketLimiter.from_states(cfg, 5)  # type: ignore[arg-type]

    def test_from_states_rejects_non_records(self) -> None:
        cfg = TokenBucketConfig(capacity=2)
        for bad in (("a", 0, 0), None, {"key": "a"}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    TokenBucketLimiter.from_states(cfg, [bad])  # type: ignore[list-item]

    def test_from_states_rejects_units_over_capacity(self) -> None:
        cfg = TokenBucketConfig(capacity=2, refill_period=2)
        with self.assertRaises(ValueError):
            TokenBucketLimiter.from_states(cfg, [BucketState("a", 5, 0)])

    def test_from_states_rejects_duplicates(self) -> None:
        cfg = TokenBucketConfig(capacity=2)
        with self.assertRaises(ValueError):
            TokenBucketLimiter.from_states(
                cfg, [BucketState("a", 1, 0), BucketState("a", 2, 0)]
            )

    def test_from_states_restores_and_accepts_empty(self) -> None:
        cfg = TokenBucketConfig(capacity=2)
        empty = TokenBucketLimiter.from_states(cfg, [])
        self.assertEqual(empty.snapshot(), ())
        restored = TokenBucketLimiter.from_states(cfg, [BucketState("a", 1, 4)])
        self.assertEqual(restored.snapshot(), (BucketState("a", 1, 4),))
        self.assertEqual(restored.available("a", 4), 1)


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        lim = _limiter(capacity=3)
        self.assertEqual(lim.available("k", 0), 3)

    def test_burst_then_deny(self) -> None:
        lim = _limiter(capacity=3)
        results = [lim.acquire("k", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results], [2, 1, 0, 0])
        self.assertEqual(results[3].retry_after, 1)
        self.assertIsInstance(results[0], AcquireResult)

    def test_refill_after_wait(self) -> None:
        lim = _limiter(capacity=2, amount=1, period=1)
        lim.acquire("k", 0)
        lim.acquire("k", 0)
        self.assertFalse(lim.acquire("k", 0).allowed)
        self.assertTrue(lim.acquire("k", 1).allowed)

    def test_partial_refill_is_exact(self) -> None:
        # 1 token every 3 ticks: one token is spent at t=0, then 2 ticks is not enough.
        lim = _limiter(capacity=1, amount=1, period=3)
        self.assertTrue(lim.acquire("k", 0).allowed)
        denied = lim.acquire("k", 2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 1)
        self.assertTrue(lim.acquire("k", 3).allowed)

    def test_fractional_units_accumulate(self) -> None:
        # 2 tokens every 3 ticks => one token per 1.5 ticks.
        lim = _limiter(capacity=4, amount=2, period=3)
        for _ in range(4):
            lim.acquire("k", 0)
        self.assertEqual(lim.available("k", 1), 0)
        self.assertEqual(lim.available("k", 2), 1)
        self.assertEqual(lim.available("k", 3), 2)

    def test_refill_is_capped_at_capacity(self) -> None:
        lim = _limiter(capacity=2)
        lim.acquire("k", 0)
        self.assertEqual(lim.available("k", 10**9), 2)

    def test_cost_multi_token(self) -> None:
        lim = _limiter(capacity=5)
        result = lim.acquire("k", 0, cost=3)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 2)
        denied = lim.acquire("k", 0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 1)

    def test_denied_request_does_not_consume(self) -> None:
        lim = _limiter(capacity=2)
        lim.acquire("k", 0)
        self.assertFalse(lim.acquire("k", 0, cost=2).allowed)
        self.assertEqual(lim.available("k", 0), 1)

    def test_keys_are_independent(self) -> None:
        lim = _limiter(capacity=1)
        self.assertTrue(lim.acquire("a", 0).allowed)
        self.assertFalse(lim.acquire("a", 0).allowed)
        self.assertTrue(lim.acquire("b", 0).allowed)

    def test_result_contains_key(self) -> None:
        self.assertEqual(_limiter().acquire("zz", 0).key, "zz")


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        lim = _limiter(capacity=2)
        self.assertEqual(lim.wait_time("k", 0), 0)
        self.assertEqual(lim.wait_time("k", 0, cost=2), 0)

    def test_estimate_matches_acquire(self) -> None:
        lim = _limiter(capacity=3, amount=1, period=4)
        lim.acquire("k", 0, cost=3)
        wait = lim.wait_time("k", 0, cost=2)
        self.assertEqual(wait, 8)
        self.assertFalse(lim.acquire("k", wait - 1, cost=2).allowed)
        self.assertTrue(lim.acquire("k", wait, cost=2).allowed)

    def test_does_not_mutate(self) -> None:
        lim = _limiter(capacity=1)
        lim.acquire("k", 0)
        before = lim.snapshot()
        lim.wait_time("k", 5)
        self.assertEqual(lim.snapshot(), before)

    def test_cost_above_capacity_rejected(self) -> None:
        lim = _limiter(capacity=2)
        with self.assertRaises(ValueError):
            lim.wait_time("k", 0, cost=3)
        with self.assertRaises(ValueError):
            lim.acquire("k", 0, cost=3)

    def test_cost_validation(self) -> None:
        lim = _limiter()
        for cost in (0, -1):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    lim.acquire("k", 0, cost=cost)
        for cost in (1.0, True, "1", None):
            with self.subTest(cost=cost):
                with self.assertRaises(TypeError):
                    lim.wait_time("k", 0, cost=cost)  # type: ignore[arg-type]


class TestInputValidation(unittest.TestCase):
    def test_bad_key_types(self) -> None:
        lim = _limiter()
        for key in (None, 1, b"k", ["k"], ("k",)):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    lim.acquire(key, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lim.available("", 0)

    def test_bad_now(self) -> None:
        lim = _limiter()
        for now in (-1, 1.5, "0", None, True):
            with self.subTest(now=now):
                with self.assertRaises((TypeError, ValueError)):
                    lim.available("k", now)  # type: ignore[arg-type]

    def test_huge_now_is_exact_int(self) -> None:
        lim = _limiter(capacity=1)
        lim.acquire("k", 0)
        self.assertTrue(lim.acquire("k", 10**30).allowed)

    def test_time_must_not_go_backwards(self) -> None:
        lim = _limiter(capacity=1)
        lim.acquire("k", 10)
        with self.assertRaises(ValueError):
            lim.acquire("k", 9)
        with self.assertRaises(ValueError):
            lim.wait_time("k", 9)


class TestSnapshot(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(_limiter().snapshot(), ())

    def test_sorted_by_key(self) -> None:
        lim = _limiter()
        for key in ("c", "a", "b"):
            lim.acquire(key, 0)
        self.assertEqual([s.key for s in lim.snapshot()], ["a", "b", "c"])

    def test_round_trip(self) -> None:
        lim = _limiter(capacity=3)
        lim.acquire("x", 0, cost=2)
        lim.acquire("y", 1)
        restored = TokenBucketLimiter.from_states(lim.config, lim.snapshot())
        self.assertEqual(restored.snapshot(), lim.snapshot())
        self.assertEqual(restored.available("x", 2), lim.available("x", 2))

    def test_deterministic_across_insertion_orders(self) -> None:
        a = _limiter(capacity=2)
        b = _limiter(capacity=2)
        for key in ("p", "q", "r"):
            a.acquire(key, 0)
        for key in ("r", "q", "p"):
            b.acquire(key, 0)
        self.assertEqual(a.snapshot(), b.snapshot())


if __name__ == "__main__":
    unittest.main()
