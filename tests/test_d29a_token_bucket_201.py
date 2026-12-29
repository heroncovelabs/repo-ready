import dataclasses
import unittest

from repo_ready.d29a_token_bucket_201 import (
    VARIANT,
    AcquireResult,
    BucketConfig,
    BucketState,
    Request,
    TokenBucketLimiter,
    replay,
)


def make_limiter(capacity: int = 3, rate: float = 1.0, burst: int | None = None) -> TokenBucketLimiter:
    return TokenBucketLimiter(BucketConfig(capacity, rate, burst))


class TestBucketConfig(unittest.TestCase):
    def test_defaults_burst_to_capacity(self) -> None:
        cfg = BucketConfig(5, 2)
        self.assertEqual(cfg.burst_limit, 5)
        self.assertEqual(cfg.refill_per_second, 2.0)
        self.assertIsInstance(cfg.refill_per_second, float)

    def test_explicit_burst_kept(self) -> None:
        self.assertEqual(BucketConfig(5, 1.5, 2).burst_limit, 2)

    def test_burst_equal_capacity_allowed(self) -> None:
        self.assertEqual(BucketConfig(4, 1, 4).burst_limit, 4)

    def test_rejects_bool_capacity(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(True, 1)

    def test_rejects_float_capacity(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(3.0, 1)

    def test_rejects_zero_and_negative_capacity(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketConfig(value, 1)

    def test_rejects_non_numeric_rate(self) -> None:
        for value in ("1", None, [1], True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketConfig(3, value)  # type: ignore[arg-type]

    def test_rejects_non_positive_or_non_finite_rate(self) -> None:
        for value in (0, -0.5, float("nan"), float("inf"), float("-inf"), 1e301):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketConfig(3, value)

    def test_huge_int_rate_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(3, 10**400)

    def test_huge_int_capacity_is_rejected_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(3, 1, 10**400)

    def test_burst_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(3, 1, 4)

    def test_burst_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(3, 1, 0)

    def test_burst_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(3, 1, "2")  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        cfg = BucketConfig(3, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.capacity = 9  # type: ignore[misc]


class TestRequest(unittest.TestCase):
    def test_defaults_cost_to_one(self) -> None:
        req = Request("a", 0)
        self.assertEqual(req.cost, 1)
        self.assertIsInstance(req.now, float)

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Request("", 0)

    def test_rejects_non_str_key(self) -> None:
        for value in (["a"], 1, None, b"a"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    Request(value, 0)  # type: ignore[arg-type]

    def test_rejects_bad_time(self) -> None:
        with self.assertRaises(ValueError):
            Request("a", -1)
        with self.assertRaises(ValueError):
            Request("a", float("nan"))
        with self.assertRaises(TypeError):
            Request("a", True)

    def test_rejects_zero_cost(self) -> None:
        with self.assertRaises(ValueError):
            Request("a", 0, 0)

    def test_rejects_float_cost(self) -> None:
        with self.assertRaises(TypeError):
            Request("a", 0, 1.0)  # type: ignore[arg-type]


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        lim = make_limiter(capacity=3)
        self.assertEqual(lim.peek("k", 0), 3.0)

    def test_allows_until_empty_then_denies(self) -> None:
        lim = make_limiter(capacity=2, rate=1)
        self.assertTrue(lim.acquire("k", 0).allowed)
        self.assertTrue(lim.acquire("k", 0).allowed)
        denied = lim.acquire("k", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)
        self.assertEqual(denied.retry_after, 1.0)

    def test_result_type_and_key(self) -> None:
        result = make_limiter().acquire("k", 0)
        self.assertIsInstance(result, AcquireResult)
        self.assertEqual(result.key, "k")
        self.assertEqual(result.retry_after, 0.0)

    def test_denied_request_takes_no_tokens(self) -> None:
        lim = make_limiter(capacity=1, rate=1)
        lim.acquire("k", 0)
        lim.acquire("k", 0, cost=1)
        self.assertEqual(lim.peek("k", 0.5), 0.5)

    def test_refill_math(self) -> None:
        lim = make_limiter(capacity=10, rate=2)
        for _ in range(10):
            lim.acquire("k", 0)
        self.assertEqual(lim.peek("k", 1.5), 3.0)

    def test_refill_capped_at_capacity(self) -> None:
        lim = make_limiter(capacity=4, rate=1)
        lim.acquire("k", 0)
        self.assertEqual(lim.peek("k", 1000), 4.0)

    def test_fractional_refill_accumulates(self) -> None:
        lim = make_limiter(capacity=2, rate=0.5)
        lim.acquire("k", 0, cost=2)
        self.assertFalse(lim.acquire("k", 1).allowed)
        self.assertTrue(lim.acquire("k", 2).allowed)

    def test_multi_cost(self) -> None:
        lim = make_limiter(capacity=5, rate=1)
        self.assertTrue(lim.acquire("k", 0, cost=5).allowed)
        denied = lim.acquire("k", 0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 2.0)

    def test_burst_limit_rejects_oversized_cost(self) -> None:
        lim = make_limiter(capacity=5, rate=1, burst=2)
        with self.assertRaises(ValueError):
            lim.acquire("k", 0, cost=3)

    def test_keys_are_independent(self) -> None:
        lim = make_limiter(capacity=1, rate=1)
        self.assertTrue(lim.acquire("a", 0).allowed)
        self.assertFalse(lim.acquire("a", 0).allowed)
        self.assertTrue(lim.acquire("b", 0).allowed)

    def test_per_key_config_overrides_default(self) -> None:
        lim = make_limiter(capacity=1, rate=1)
        lim.configure("big", BucketConfig(5, 1))
        self.assertEqual(lim.peek("big", 0), 5.0)
        self.assertEqual(lim.peek("small", 0), 1.0)

    def test_configure_after_use_rejected(self) -> None:
        lim = make_limiter()
        lim.acquire("k", 0)
        with self.assertRaises(ValueError):
            lim.configure("k", BucketConfig(9, 9))

    def test_configure_validates_arguments(self) -> None:
        lim = make_limiter()
        with self.assertRaises(ValueError):
            lim.configure("", BucketConfig(1, 1))
        with self.assertRaises(TypeError):
            lim.configure("k", {"capacity": 1})  # type: ignore[arg-type]

    def test_backwards_time_rejected(self) -> None:
        lim = make_limiter()
        lim.acquire("k", 5)
        with self.assertRaises(ValueError):
            lim.acquire("k", 4)

    def test_backwards_time_is_per_key(self) -> None:
        lim = make_limiter()
        lim.acquire("a", 5)
        self.assertTrue(lim.acquire("b", 1).allowed)

    def test_same_time_is_allowed(self) -> None:
        lim = make_limiter(capacity=1, rate=1)
        lim.acquire("k", 3)
        self.assertFalse(lim.acquire("k", 3).allowed)

    def test_invalid_key_rejected_before_state_change(self) -> None:
        lim = make_limiter()
        with self.assertRaises(TypeError):
            lim.acquire(["k"], 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lim.acquire("", 0)
        self.assertEqual(lim.snapshot(), ())

    def test_invalid_now_rejected(self) -> None:
        lim = make_limiter()
        for value in (-1, float("nan"), float("inf"), "1", None, False):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    lim.acquire("k", value)  # type: ignore[arg-type]

    def test_huge_int_now_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            make_limiter().acquire("k", 10**400)

    def test_invalid_cost_rejected(self) -> None:
        lim = make_limiter()
        for value in (0, -1, 1.0, True, "1", None):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    lim.acquire("k", 0, cost=value)  # type: ignore[arg-type]
        self.assertEqual(lim.snapshot(), ())

    def test_huge_int_cost_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            make_limiter(capacity=3).acquire("k", 0, cost=10**400)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(make_limiter().wait_time("k", 0), 0.0)

    def test_estimates_time_to_refill(self) -> None:
        lim = make_limiter(capacity=2, rate=0.5)
        lim.acquire("k", 0, cost=2)
        self.assertEqual(lim.wait_time("k", 0), 2.0)
        self.assertEqual(lim.wait_time("k", 1), 1.0)

    def test_wait_time_for_cost(self) -> None:
        lim = make_limiter(capacity=4, rate=2)
        lim.acquire("k", 0, cost=4)
        self.assertEqual(lim.wait_time("k", 0, cost=3), 1.5)

    def test_wait_time_matches_acquire_retry_after(self) -> None:
        lim = make_limiter(capacity=3, rate=0.25)
        lim.acquire("k", 0, cost=3)
        expected = lim.wait_time("k", 1, cost=2)
        result = lim.acquire("k", 1, cost=2)
        self.assertFalse(result.allowed)
        self.assertEqual(result.retry_after, expected)

    def test_does_not_mutate_state(self) -> None:
        lim = make_limiter(capacity=1, rate=1)
        lim.acquire("k", 0)
        before = lim.snapshot()
        lim.wait_time("k", 10)
        self.assertEqual(lim.snapshot(), before)

    def test_wait_time_rejects_cost_above_burst(self) -> None:
        lim = make_limiter(capacity=5, rate=1, burst=2)
        with self.assertRaises(ValueError):
            lim.wait_time("k", 0, cost=3)

    def test_wait_time_rejects_backwards_time(self) -> None:
        lim = make_limiter()
        lim.acquire("k", 10)
        with self.assertRaises(ValueError):
            lim.wait_time("k", 9)


class TestPeekAndSnapshot(unittest.TestCase):
    def test_peek_does_not_create_key(self) -> None:
        lim = make_limiter()
        lim.peek("k", 0)
        self.assertEqual(lim.snapshot(), ())

    def test_peek_rejects_bad_key(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().peek(("k",), 0)  # type: ignore[arg-type]

    def test_snapshot_sorted_by_key(self) -> None:
        lim = make_limiter(capacity=3, rate=1)
        for key in ("zeta", "alpha", "mid"):
            lim.acquire(key, 0)
        keys = [state.key for state in lim.snapshot()]
        self.assertEqual(keys, ["alpha", "mid", "zeta"])
        self.assertIsInstance(lim.snapshot()[0], BucketState)

    def test_snapshot_values(self) -> None:
        lim = make_limiter(capacity=3, rate=1)
        lim.acquire("k", 2)
        (state,) = lim.snapshot()
        self.assertEqual(state, BucketState(key="k", tokens=2.0, updated_at=2.0))

    def test_default_config_must_be_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]


class TestReplay(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(replay(BucketConfig(1, 1), []), ())

    def test_results_in_input_order(self) -> None:
        cfg = BucketConfig(1, 1)
        reqs = [Request("a", 0), Request("b", 0), Request("a", 0.5), Request("a", 1)]
        results = replay(cfg, reqs)
        self.assertEqual([r.key for r in results], ["a", "b", "a", "a"])
        self.assertEqual([r.allowed for r in results], [True, True, False, True])

    def test_is_deterministic(self) -> None:
        cfg = BucketConfig(2, 0.5)
        reqs = [Request("x", t / 3) for t in range(20)]
        self.assertEqual(replay(cfg, reqs), replay(cfg, list(reqs)))

    def test_rejects_non_request_record(self) -> None:
        cfg = BucketConfig(1, 1)
        for bad in (("a", 0, 1), {"key": "a"}, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    replay(cfg, [Request("a", 0), bad])  # type: ignore[list-item]

    def test_rejects_non_iterable_requests(self) -> None:
        cfg = BucketConfig(1, 1)
        for bad in (None, 5, "ab", b"ab", {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    replay(cfg, bad)  # type: ignore[arg-type]

    def test_rejects_non_config(self) -> None:
        with self.assertRaises(TypeError):
            replay(None, [])  # type: ignore[arg-type]

    def test_backwards_time_inside_replay_rejected(self) -> None:
        cfg = BucketConfig(1, 1)
        with self.assertRaises(ValueError):
            replay(cfg, [Request("a", 5), Request("a", 4)])

    def test_variant_constant(self) -> None:
        self.assertEqual(VARIANT, "d29a-201")


if __name__ == "__main__":
    unittest.main()
