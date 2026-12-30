import dataclasses
import unittest

from repo_ready.d30b_token_bucket_071 import (
    VARIANT,
    BucketPolicy,
    Decision,
    TokenBucketLimiter,
    TokenBucketState,
)


def limiter(rate: float = 1.0, burst: int = 3, overrides=None) -> TokenBucketLimiter:
    return TokenBucketLimiter(BucketPolicy(rate, burst), overrides)


class TestPolicy(unittest.TestCase):
    def test_variant_constant(self) -> None:
        self.assertEqual(VARIANT, "d30b-071")

    def test_normalises_int_rate_to_float(self) -> None:
        policy = BucketPolicy(2, 5)
        self.assertIsInstance(policy.rate_per_second, float)
        self.assertEqual(policy.rate_per_second, 2.0)

    def test_rejects_zero_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(0, 1)

    def test_rejects_negative_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(-0.5, 1)

    def test_rejects_nan_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(float("nan"), 1)

    def test_rejects_infinite_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(float("inf"), 1)

    def test_rejects_too_large_int_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(10**400, 1)

    def test_rejects_bool_rate(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(True, 1)

    def test_rejects_string_rate(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy("1", 1)

    def test_rejects_zero_burst(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(1.0, 0)

    def test_rejects_float_burst(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(1.0, 2.0)

    def test_rejects_bool_burst(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(1.0, True)

    def test_policy_is_frozen(self) -> None:
        policy = BucketPolicy(1.0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.burst = 5  # type: ignore[misc]


class TestConstruction(unittest.TestCase):
    def test_default_policy_must_be_bucket_policy(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"rate_per_second": 1, "burst": 1})  # type: ignore[arg-type]

    def test_overrides_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketPolicy(1, 1), [("a", BucketPolicy(1, 1))])  # type: ignore[arg-type]

    def test_empty_list_overrides_is_an_error_not_none(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketPolicy(1, 1), [])  # type: ignore[arg-type]

    def test_override_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketPolicy(1, 1), {7: BucketPolicy(1, 1)})  # type: ignore[dict-item]

    def test_override_key_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(BucketPolicy(1, 1), {"  ": BucketPolicy(1, 1)})

    def test_override_value_must_be_policy(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketPolicy(1, 1), {"a": (1, 1)})  # type: ignore[dict-item]

    def test_none_overrides_is_allowed(self) -> None:
        self.assertEqual(limiter().policy_for("x"), BucketPolicy(1.0, 3))


class TestKeyValidation(unittest.TestCase):
    def test_key_must_be_str(self) -> None:
        bucket = limiter()
        for bad in (None, 1, b"k", ["k"], ("k",)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    bucket.acquire(bad, 0)  # type: ignore[arg-type]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("", 0)

    def test_whitespace_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire(" \t", 0)

    def test_policy_for_validates_key(self) -> None:
        with self.assertRaises(TypeError):
            limiter().policy_for(None)  # type: ignore[arg-type]


class TestTimeValidation(unittest.TestCase):
    def test_now_must_be_number(self) -> None:
        for bad in (None, "0", [0], True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    limiter().acquire("k", bad)  # type: ignore[arg-type]

    def test_now_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("k", float("nan"))

    def test_now_infinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().peek("k", float("-inf"))

    def test_now_too_large_int_rejected_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("k", 10**400)

    def test_time_going_backwards_rejected(self) -> None:
        bucket = limiter()
        bucket.acquire("k", 10)
        with self.assertRaises(ValueError):
            bucket.acquire("k", 9.5)

    def test_backwards_time_rejected_for_peek_and_wait(self) -> None:
        bucket = limiter()
        bucket.acquire("k", 10)
        with self.assertRaises(ValueError):
            bucket.peek("k", 5)
        with self.assertRaises(ValueError):
            bucket.wait_time("k", 5)

    def test_other_keys_have_independent_clocks(self) -> None:
        bucket = limiter()
        bucket.acquire("a", 100)
        self.assertTrue(bucket.acquire("b", 1).allowed)


class TestCostValidation(unittest.TestCase):
    def test_cost_must_be_int(self) -> None:
        for bad in (1.0, "1", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    limiter().acquire("k", 0, cost=bad)  # type: ignore[arg-type]

    def test_cost_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("k", 0, cost=0)

    def test_negative_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().wait_time("k", 0, cost=-1)

    def test_cost_above_burst_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter(burst=3).acquire("k", 0, cost=4)

    def test_cost_equal_to_burst_allowed(self) -> None:
        self.assertTrue(limiter(burst=3).acquire("k", 0, cost=3).allowed)


class TestAcquire(unittest.TestCase):
    def test_returns_decision(self) -> None:
        decision = limiter().acquire("k", 0)
        self.assertEqual(
            decision, Decision(key="k", allowed=True, tokens_after=2.0, retry_after=0.0)
        )

    def test_burst_ceiling_then_refusal(self) -> None:
        bucket = limiter(rate=1.0, burst=3)
        results = [bucket.acquire("k", 0).allowed for _ in range(4)]
        self.assertEqual(results, [True, True, True, False])

    def test_refused_request_does_not_deduct(self) -> None:
        bucket = limiter(rate=1.0, burst=1)
        bucket.acquire("k", 0)
        refused = bucket.acquire("k", 0.5)
        self.assertFalse(refused.allowed)
        self.assertAlmostEqual(refused.tokens_after, 0.5)
        self.assertAlmostEqual(bucket.peek("k", 1.0), 1.0)

    def test_multi_token_cost(self) -> None:
        bucket = limiter(rate=1.0, burst=5)
        self.assertTrue(bucket.acquire("k", 0, cost=4).allowed)
        self.assertFalse(bucket.acquire("k", 0, cost=2).allowed)
        self.assertTrue(bucket.acquire("k", 0, cost=1).allowed)

    def test_key_is_returned_on_decision(self) -> None:
        self.assertEqual(limiter().acquire("svc-a", 0).key, "svc-a")


class TestRefillMath(unittest.TestCase):
    def test_refill_is_linear(self) -> None:
        bucket = limiter(rate=2.0, burst=10)
        for _ in range(10):
            bucket.acquire("k", 0)
        self.assertAlmostEqual(bucket.peek("k", 0.25), 0.5)
        self.assertAlmostEqual(bucket.peek("k", 1.0), 2.0)

    def test_refill_caps_at_burst(self) -> None:
        bucket = limiter(rate=5.0, burst=3)
        bucket.acquire("k", 0)
        self.assertEqual(bucket.peek("k", 1000.0), 3.0)

    def test_new_key_starts_full(self) -> None:
        self.assertEqual(limiter(burst=4).peek("fresh", 50), 4.0)

    def test_peek_does_not_mutate(self) -> None:
        bucket = limiter(rate=1.0, burst=2)
        bucket.acquire("k", 0)
        bucket.peek("k", 0.5)
        self.assertEqual(bucket.states()[0].updated_at, 0.0)
        self.assertAlmostEqual(bucket.states()[0].tokens, 1.0)

    def test_acquire_after_refill_succeeds(self) -> None:
        bucket = limiter(rate=1.0, burst=1)
        self.assertTrue(bucket.acquire("k", 0).allowed)
        self.assertFalse(bucket.acquire("k", 0.999).allowed)
        self.assertTrue(bucket.acquire("k", 1.0).allowed)

    def test_fractional_rate(self) -> None:
        bucket = limiter(rate=0.5, burst=1)
        bucket.acquire("k", 0)
        self.assertFalse(bucket.acquire("k", 1.0).allowed)
        self.assertTrue(bucket.acquire("k", 2.0).allowed)

    def test_repeated_calls_are_deterministic(self) -> None:
        def run() -> list[tuple[bool, float]]:
            bucket = limiter(rate=0.3, burst=2)
            out = []
            for t in (0, 0.1, 0.2, 1.7, 1.7, 3.0, 9.0):
                d = bucket.acquire("k", t)
                out.append((d.allowed, round(d.tokens_after, 12)))
            return out

        self.assertEqual(run(), run())


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(limiter().wait_time("k", 0), 0.0)

    def test_estimate_for_empty_bucket(self) -> None:
        bucket = limiter(rate=2.0, burst=2)
        bucket.acquire("k", 0)
        bucket.acquire("k", 0)
        self.assertAlmostEqual(bucket.wait_time("k", 0), 0.5)

    def test_estimate_for_multi_token_cost(self) -> None:
        bucket = limiter(rate=2.0, burst=4)
        bucket.acquire("k", 0, cost=4)
        self.assertAlmostEqual(bucket.wait_time("k", 0, cost=3), 1.5)

    def test_estimate_shrinks_with_time(self) -> None:
        bucket = limiter(rate=1.0, burst=1)
        bucket.acquire("k", 0)
        self.assertAlmostEqual(bucket.wait_time("k", 0.25), 0.75)

    def test_wait_time_is_non_mutating(self) -> None:
        bucket = limiter(rate=1.0, burst=1)
        bucket.acquire("k", 0)
        bucket.wait_time("k", 0.5)
        self.assertEqual(bucket.states()[0].updated_at, 0.0)

    def test_retry_after_matches_wait_time(self) -> None:
        bucket = limiter(rate=4.0, burst=2)
        bucket.acquire("k", 0, cost=2)
        expected = bucket.wait_time("k", 0, cost=2)
        decision = bucket.acquire("k", 0, cost=2)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after, expected)
        self.assertAlmostEqual(decision.retry_after, 0.5)

    def test_waiting_retry_after_then_succeeds(self) -> None:
        bucket = limiter(rate=3.0, burst=1)
        bucket.acquire("k", 0)
        decision = bucket.acquire("k", 0)
        self.assertTrue(bucket.acquire("k", decision.retry_after).allowed)


class TestMultiKey(unittest.TestCase):
    def test_keys_are_isolated(self) -> None:
        bucket = limiter(rate=1.0, burst=1)
        self.assertTrue(bucket.acquire("a", 0).allowed)
        self.assertFalse(bucket.acquire("a", 0).allowed)
        self.assertTrue(bucket.acquire("b", 0).allowed)

    def test_override_policy_applies_to_key_only(self) -> None:
        bucket = limiter(
            rate=1.0, burst=1, overrides={"vip": BucketPolicy(10.0, 5)}
        )
        self.assertEqual(bucket.policy_for("vip"), BucketPolicy(10.0, 5))
        self.assertEqual(bucket.policy_for("other"), BucketPolicy(1.0, 1))
        self.assertEqual(sum(bucket.acquire("vip", 0).allowed for _ in range(7)), 5)
        self.assertEqual(sum(bucket.acquire("other", 0).allowed for _ in range(7)), 1)

    def test_override_cost_checked_against_override_burst(self) -> None:
        bucket = limiter(burst=1, overrides={"big": BucketPolicy(1.0, 10)})
        self.assertTrue(bucket.acquire("big", 0, cost=10).allowed)
        with self.assertRaises(ValueError):
            bucket.acquire("small", 0, cost=2)

    def test_states_sorted_by_key(self) -> None:
        bucket = limiter()
        for key in ("zeta", "alpha", "mid"):
            bucket.acquire(key, 0)
        self.assertEqual(bucket.keys(), ("alpha", "mid", "zeta"))
        self.assertEqual(
            [s.key for s in bucket.states()], ["alpha", "mid", "zeta"]
        )

    def test_states_are_typed_records(self) -> None:
        bucket = limiter(rate=1.0, burst=2)
        bucket.acquire("k", 3.0)
        (state,) = bucket.states()
        self.assertEqual(state, TokenBucketState(key="k", tokens=1.0, updated_at=3.0))

    def test_no_keys_initially(self) -> None:
        bucket = limiter()
        self.assertEqual(bucket.keys(), ())
        self.assertEqual(bucket.states(), ())

    def test_peek_does_not_register_key(self) -> None:
        bucket = limiter()
        bucket.peek("ghost", 0)
        bucket.wait_time("ghost", 0)
        self.assertEqual(bucket.keys(), ())


class TestBoundaries(unittest.TestCase):
    def test_exact_token_boundary_is_allowed(self) -> None:
        bucket = limiter(rate=1.0, burst=1)
        bucket.acquire("k", 0)
        self.assertTrue(bucket.acquire("k", 1).allowed)

    def test_int_now_accepted(self) -> None:
        bucket = limiter(rate=1.0, burst=1)
        bucket.acquire("k", 0)
        self.assertTrue(bucket.acquire("k", 2).allowed)

    def test_tiny_rate_produces_large_wait(self) -> None:
        bucket = limiter(rate=1e-6, burst=1)
        bucket.acquire("k", 0)
        self.assertAlmostEqual(bucket.wait_time("k", 0), 1e6)

    def test_same_timestamp_is_allowed(self) -> None:
        bucket = limiter(rate=1.0, burst=2)
        bucket.acquire("k", 5)
        self.assertTrue(bucket.acquire("k", 5).allowed)
        self.assertFalse(bucket.acquire("k", 5).allowed)


if __name__ == "__main__":
    unittest.main()
