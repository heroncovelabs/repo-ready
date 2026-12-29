import dataclasses
import unittest

from repo_ready.d29a_token_bucket_121 import (
    AcquireResult,
    BucketConfig,
    BucketState,
    TokenBucketLimiter,
    refill,
    wait_time_seconds,
)

CFG = BucketConfig(rate_per_second=2.0, burst=4)


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_is_stored(self) -> None:
        cfg = BucketConfig(rate_per_second=3, burst=5)
        self.assertEqual(cfg.rate_per_second, 3.0)
        self.assertIsInstance(cfg.rate_per_second, float)
        self.assertEqual(cfg.burst, 5)

    def test_rate_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=0, burst=1)

    def test_rate_must_be_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=-1.0, burst=1)

    def test_rate_must_be_finite(self) -> None:
        for rate in (float("inf"), float("nan")):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(rate_per_second=rate, burst=1)

    def test_rate_too_large_for_float_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=10 ** 400, burst=1)

    def test_rate_rejects_bool_and_strings(self) -> None:
        for rate in (True, "2", None, [2]):
            with self.subTest(rate=rate):
                with self.assertRaises(TypeError):
                    BucketConfig(rate_per_second=rate, burst=1)

    def test_burst_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=1.0, burst=0)

    def test_burst_rejects_bool_float_and_str(self) -> None:
        for burst in (True, 2.0, "2", None):
            with self.subTest(burst=burst):
                with self.assertRaises(TypeError):
                    BucketConfig(rate_per_second=1.0, burst=burst)

    def test_config_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            CFG.burst = 9  # type: ignore[misc]


class TestRefill(unittest.TestCase):
    def test_refill_adds_elapsed_times_rate(self) -> None:
        state = refill(BucketState(tokens=0.0, updated_at=0), CFG, 1.5)
        self.assertEqual(state.tokens, 3.0)
        self.assertEqual(state.updated_at, 1.5)

    def test_refill_caps_at_burst(self) -> None:
        state = refill(BucketState(tokens=3.0, updated_at=0), CFG, 100)
        self.assertEqual(state.tokens, 4.0)

    def test_refill_with_zero_elapsed_is_identity(self) -> None:
        state = refill(BucketState(tokens=1.25, updated_at=7), CFG, 7)
        self.assertEqual(state, BucketState(tokens=1.25, updated_at=7.0))

    def test_refill_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1.0, updated_at=10), CFG, 9.5)

    def test_refill_rejects_bad_now(self) -> None:
        state = BucketState(tokens=1.0, updated_at=0)
        for now in (True, "1", None, float("nan"), float("inf")):
            with self.subTest(now=now):
                with self.assertRaises((TypeError, ValueError)):
                    refill(state, CFG, now)

    def test_refill_huge_int_now_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1.0, updated_at=0), CFG, 10 ** 400)

    def test_refill_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            refill({"tokens": 1}, CFG, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(BucketState(tokens=1.0, updated_at=0), None, 1)  # type: ignore[arg-type]


class TestWaitTimeSeconds(unittest.TestCase):
    def test_zero_wait_when_enough_tokens(self) -> None:
        self.assertEqual(wait_time_seconds(2.0, CFG, 2), 0.0)

    def test_wait_is_deficit_over_rate(self) -> None:
        self.assertEqual(wait_time_seconds(0.5, CFG, 2), 0.75)

    def test_cost_above_burst_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            wait_time_seconds(4.0, CFG, 5)

    def test_rejects_bad_cost(self) -> None:
        for cost in (0, -1, True, 1.0, "1", None):
            with self.subTest(cost=cost):
                with self.assertRaises((TypeError, ValueError)):
                    wait_time_seconds(1.0, CFG, cost)

    def test_rejects_non_finite_tokens(self) -> None:
        with self.assertRaises(ValueError):
            wait_time_seconds(float("nan"), CFG, 1)

    def test_rejects_wrong_config_type(self) -> None:
        with self.assertRaises(TypeError):
            wait_time_seconds(1.0, (2.0, 4), 1)  # type: ignore[arg-type]


class TestLimiterConstruction(unittest.TestCase):
    def test_default_config_must_be_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"rate_per_second": 1, "burst": 1})  # type: ignore[arg-type]

    def test_start_must_be_real(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(CFG, start="0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CFG, start=float("nan"))

    def test_new_bucket_starts_full(self) -> None:
        lim = TokenBucketLimiter(CFG)
        self.assertEqual(lim.tokens_available("a", 0), 4.0)


class TestAcquire(unittest.TestCase):
    def test_burst_allows_initial_requests_then_denies(self) -> None:
        lim = TokenBucketLimiter(CFG)
        results = [lim.acquire("k", 1, 0) for _ in range(5)]
        self.assertEqual([r.allowed for r in results], [True, True, True, True, False])
        self.assertEqual(results[3].remaining, 0.0)

    def test_denied_result_has_retry_after(self) -> None:
        lim = TokenBucketLimiter(CFG)
        for _ in range(4):
            lim.acquire("k", 1, 0)
        denied = lim.acquire("k", 1, 0)
        self.assertEqual(denied, AcquireResult(allowed=False, remaining=0.0, retry_after=0.5))

    def test_allowed_result_is_exact(self) -> None:
        lim = TokenBucketLimiter(CFG)
        self.assertEqual(
            lim.acquire("k", 3, 0), AcquireResult(allowed=True, remaining=1.0, retry_after=0.0)
        )

    def test_refill_restores_access_after_wait(self) -> None:
        lim = TokenBucketLimiter(CFG)
        for _ in range(4):
            lim.acquire("k", 1, 0)
        self.assertFalse(lim.acquire("k", 1, 0).allowed)
        self.assertTrue(lim.acquire("k", 1, 0.5).allowed)

    def test_denied_request_still_advances_refill_time(self) -> None:
        lim = TokenBucketLimiter(CFG)
        lim.acquire("k", 4, 0)
        self.assertFalse(lim.acquire("k", 1, 0.25).allowed)
        self.assertEqual(lim.tokens_available("k", 0.25), 0.5)

    def test_cost_above_burst_is_value_error(self) -> None:
        lim = TokenBucketLimiter(CFG)
        with self.assertRaises(ValueError):
            lim.acquire("k", 5, 0)

    def test_time_backwards_is_value_error(self) -> None:
        lim = TokenBucketLimiter(CFG)
        lim.acquire("k", 1, 10)
        with self.assertRaises(ValueError):
            lim.acquire("k", 1, 9)

    def test_now_is_required(self) -> None:
        lim = TokenBucketLimiter(CFG)
        with self.assertRaises(TypeError):
            lim.acquire("k", 1)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            lim.acquire("k", 1, None)

    def test_huge_int_now_is_value_error(self) -> None:
        lim = TokenBucketLimiter(CFG)
        with self.assertRaises(ValueError):
            lim.acquire("k", 1, 10 ** 400)

    def test_bool_now_is_type_error(self) -> None:
        lim = TokenBucketLimiter(CFG)
        with self.assertRaises(TypeError):
            lim.acquire("k", 1, True)

    def test_bool_and_float_cost_are_type_errors(self) -> None:
        lim = TokenBucketLimiter(CFG)
        for cost in (True, 1.0, "1", None):
            with self.subTest(cost=cost):
                with self.assertRaises(TypeError):
                    lim.acquire("k", cost, 0)

    def test_zero_and_negative_cost_are_value_errors(self) -> None:
        lim = TokenBucketLimiter(CFG)
        for cost in (0, -2):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    lim.acquire("k", cost, 0)


class TestKeys(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        lim = TokenBucketLimiter(CFG)
        for _ in range(4):
            lim.acquire("a", 1, 0)
        self.assertFalse(lim.acquire("a", 1, 0).allowed)
        self.assertTrue(lim.acquire("b", 1, 0).allowed)

    def test_key_validation(self) -> None:
        lim = TokenBucketLimiter(CFG)
        for key in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    lim.acquire(key, 1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lim.acquire("", 1, 0)

    def test_unhashable_key_rejected_cleanly(self) -> None:
        lim = TokenBucketLimiter(CFG)
        with self.assertRaises(TypeError):
            lim.tokens_available(["x"], 0)  # type: ignore[arg-type]

    def test_configure_overrides_default_and_resets_bucket(self) -> None:
        lim = TokenBucketLimiter(CFG)
        lim.acquire("a", 4, 0)
        lim.configure("a", BucketConfig(rate_per_second=1.0, burst=2))
        self.assertEqual(lim.config_for("a").burst, 2)
        self.assertEqual(lim.tokens_available("a", 0), 2.0)
        self.assertEqual(lim.config_for("b"), CFG)

    def test_configure_rejects_wrong_type(self) -> None:
        lim = TokenBucketLimiter(CFG)
        with self.assertRaises(TypeError):
            lim.configure("a", {"burst": 1})  # type: ignore[arg-type]

    def test_keys_are_sorted_and_deterministic(self) -> None:
        lim = TokenBucketLimiter(CFG)
        lim.acquire("zeta", 1, 0)
        lim.configure("alpha", CFG)
        lim.acquire("mid", 1, 0)
        self.assertEqual(lim.keys(), ("alpha", "mid", "zeta"))
        self.assertEqual(list(lim.snapshot().keys()), ["mid", "zeta"])

    def test_empty_limiter_has_no_keys(self) -> None:
        self.assertEqual(TokenBucketLimiter(CFG).keys(), ())
        self.assertEqual(dict(TokenBucketLimiter(CFG).snapshot()), {})


class TestWaitTimeAndTokens(unittest.TestCase):
    def test_wait_time_zero_when_available(self) -> None:
        lim = TokenBucketLimiter(CFG)
        self.assertEqual(lim.wait_time("k", 4, 0), 0.0)

    def test_wait_time_after_drain(self) -> None:
        lim = TokenBucketLimiter(CFG)
        lim.acquire("k", 4, 0)
        self.assertEqual(lim.wait_time("k", 3, 0), 1.5)
        self.assertEqual(lim.wait_time("k", 3, 1.0), 0.5)

    def test_wait_time_does_not_consume(self) -> None:
        lim = TokenBucketLimiter(CFG)
        lim.wait_time("k", 1, 0)
        self.assertEqual(lim.tokens_available("k", 0), 4.0)
        self.assertEqual(lim.keys(), ())

    def test_wait_time_cost_above_burst_is_value_error(self) -> None:
        lim = TokenBucketLimiter(CFG)
        with self.assertRaises(ValueError):
            lim.wait_time("k", 5, 0)

    def test_wait_time_rejects_bad_cost(self) -> None:
        lim = TokenBucketLimiter(CFG)
        with self.assertRaises(TypeError):
            lim.wait_time("k", 1.5, 0)
        with self.assertRaises(ValueError):
            lim.wait_time("k", 0, 0)

    def test_tokens_available_caps_at_burst(self) -> None:
        lim = TokenBucketLimiter(CFG)
        lim.acquire("k", 4, 0)
        self.assertEqual(lim.tokens_available("k", 1000), 4.0)

    def test_tokens_available_rejects_time_before_last_update(self) -> None:
        lim = TokenBucketLimiter(CFG)
        lim.acquire("k", 1, 5)
        with self.assertRaises(ValueError):
            lim.tokens_available("k", 4)

    def test_start_time_is_lower_bound(self) -> None:
        lim = TokenBucketLimiter(CFG, start=100)
        with self.assertRaises(ValueError):
            lim.acquire("k", 1, 99)
        self.assertTrue(lim.acquire("k", 1, 100).allowed)


class TestSnapshot(unittest.TestCase):
    def test_snapshot_reflects_state_and_is_copy(self) -> None:
        lim = TokenBucketLimiter(CFG)
        lim.acquire("k", 1, 2)
        snap = lim.snapshot()
        self.assertEqual(snap["k"], BucketState(tokens=3.0, updated_at=2.0))
        with self.assertRaises(TypeError):
            snap["k"] = None  # type: ignore[index]

    def test_determinism_across_instances(self) -> None:
        def run() -> list:
            lim = TokenBucketLimiter(CFG)
            out = []
            for t in (0, 0, 0.1, 0.3, 1.0, 1.0, 2.5):
                out.append(lim.acquire("k", 1, t))
            return out

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
