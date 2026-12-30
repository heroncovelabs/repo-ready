import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction

from repo_ready.d30b_token_bucket_031 import (
    AcquireResult,
    BucketPolicy,
    BucketSnapshot,
    TokenBucketError,
    TokenBucketLimiter,
    policy_from_mapping,
    wait_time_ms,
)

# 2 tokens every 1000 ms, burst ceiling 4.
POLICY = BucketPolicy(capacity=4, refill_tokens=2, refill_period_ms=1000)


def record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {"capacity": 4, "refill_tokens": 2, "refill_period_ms": 1000}
    base.update(overrides)
    return base


class TestBucketPolicy(unittest.TestCase):
    def test_valid_policy_is_frozen(self) -> None:
        self.assertEqual(POLICY.capacity, 4)
        with self.assertRaises(FrozenInstanceError):
            POLICY.capacity = 5  # type: ignore[misc]

    def test_minimum_values_accepted(self) -> None:
        policy = BucketPolicy(capacity=1, refill_tokens=1, refill_period_ms=1)
        self.assertEqual(policy.capacity, 1)

    def test_zero_capacity_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketPolicy(capacity=0, refill_tokens=1, refill_period_ms=1)

    def test_zero_refill_tokens_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketPolicy(capacity=1, refill_tokens=0, refill_period_ms=1)

    def test_zero_refill_period_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketPolicy(capacity=1, refill_tokens=1, refill_period_ms=0)

    def test_negative_capacity_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketPolicy(capacity=-3, refill_tokens=1, refill_period_ms=1)

    def test_bool_capacity_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=True, refill_tokens=1, refill_period_ms=1)

    def test_float_refill_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=4, refill_tokens=1.5, refill_period_ms=1000)  # type: ignore[arg-type]

    def test_string_period_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=4, refill_tokens=1, refill_period_ms="1000")  # type: ignore[arg-type]

    def test_huge_integer_accepted_without_overflow(self) -> None:
        big = 10**400
        policy = BucketPolicy(capacity=big, refill_tokens=big, refill_period_ms=big)
        self.assertEqual(policy.capacity, big)


class TestPolicyFromMapping(unittest.TestCase):
    def test_builds_policy_from_record(self) -> None:
        self.assertEqual(policy_from_mapping(record()), POLICY)

    def test_non_mapping_rejected_as_type_error(self) -> None:
        for bad in (None, [], "capacity", 4):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                policy_from_mapping(bad)

    def test_missing_field_rejected(self) -> None:
        bad = record()
        del bad["refill_tokens"]
        with self.assertRaises(TokenBucketError) as ctx:
            policy_from_mapping(bad)
        self.assertIn("refill_tokens", str(ctx.exception))

    def test_unexpected_field_rejected(self) -> None:
        with self.assertRaises(TokenBucketError) as ctx:
            policy_from_mapping(record(color="red"))
        self.assertIn("color", str(ctx.exception))

    def test_non_string_extra_key_rejected_cleanly(self) -> None:
        bad = record()
        bad[7] = "x"  # type: ignore[index]
        with self.assertRaises(TokenBucketError):
            policy_from_mapping(bad)

    def test_invalid_value_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            policy_from_mapping(record(capacity=0))


class TestWaitTimeFunction(unittest.TestCase):
    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(wait_time_ms(POLICY, Fraction(3), 3), 0)

    def test_rounds_up_to_whole_milliseconds(self) -> None:
        # Deficit 1 token at 2 tokens/1000 ms is exactly 500 ms.
        self.assertEqual(wait_time_ms(POLICY, Fraction(0), 1), 500)
        # Deficit 1/3 token needs 166.67 ms, rounded up to 167.
        self.assertEqual(wait_time_ms(POLICY, Fraction(2, 3), 1), 167)

    def test_fractional_tokens_supported(self) -> None:
        # Deficit 1/2 token at 2 tokens/1000 ms is 250 ms.
        self.assertEqual(wait_time_ms(POLICY, Fraction(7, 2), 4), 250)

    def test_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            wait_time_ms(POLICY, Fraction(0), 5)

    def test_tokens_out_of_range_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            wait_time_ms(POLICY, Fraction(-1), 1)
        with self.assertRaises(TokenBucketError):
            wait_time_ms(POLICY, Fraction(5), 1)

    def test_tokens_must_be_fraction(self) -> None:
        with self.assertRaises(TypeError):
            wait_time_ms(POLICY, 1.0, 1)  # type: ignore[arg-type]

    def test_policy_must_be_bucket_policy(self) -> None:
        with self.assertRaises(TypeError):
            wait_time_ms(record(), Fraction(0), 1)  # type: ignore[arg-type]

    def test_cost_must_be_positive_int(self) -> None:
        with self.assertRaises(TokenBucketError):
            wait_time_ms(POLICY, Fraction(0), 0)
        with self.assertRaises(TypeError):
            wait_time_ms(POLICY, Fraction(0), 1.0)  # type: ignore[arg-type]


class TestLimiterConstruction(unittest.TestCase):
    def test_keys_sorted_and_buckets_start_full(self) -> None:
        limiter = TokenBucketLimiter({"zeta": POLICY, "alpha": POLICY})
        self.assertEqual(limiter.keys, ("alpha", "zeta"))
        self.assertEqual(limiter.available("alpha", 0), Fraction(4))

    def test_empty_mapping_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            TokenBucketLimiter({})

    def test_non_mapping_rejected_as_type_error(self) -> None:
        for bad in ([("a", POLICY)], None, "a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TokenBucketLimiter(bad)  # type: ignore[arg-type]

    def test_non_policy_value_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"a": record()})  # type: ignore[dict-item]

    def test_non_string_key_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({1: POLICY})  # type: ignore[dict-item]

    def test_blank_or_padded_key_rejected(self) -> None:
        for bad in ("", "  ", " a", "a "):
            with self.subTest(key=bad), self.assertRaises(TokenBucketError):
                TokenBucketLimiter({bad: POLICY})


class TestTryAcquire(unittest.TestCase):
    def test_spends_tokens_when_available(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        result = limiter.try_acquire("api", 0, cost=3)
        self.assertEqual(
            result,
            AcquireResult(
                key="api", allowed=True, cost=3, tokens_left=Fraction(1), retry_after_ms=0
            ),
        )

    def test_default_cost_is_one(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        self.assertEqual(limiter.try_acquire("api", 0).tokens_left, Fraction(3))

    def test_burst_ceiling_denies_and_reports_retry(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        for _ in range(4):
            self.assertTrue(limiter.try_acquire("api", 0).allowed)
        denied = limiter.try_acquire("api", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_ms, 500)
        self.assertEqual(denied.tokens_left, Fraction(0))

    def test_denied_request_spends_nothing(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 0, cost=4)
        limiter.try_acquire("api", 0, cost=1)
        self.assertEqual(limiter.available("api", 0), Fraction(0))

    def test_denied_request_still_records_refill(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 0, cost=4)
        limiter.try_acquire("api", 250, cost=1)  # denied, but refill to 0.5 is kept
        self.assertEqual(limiter.available("api", 250), Fraction(1, 2))
        self.assertEqual(limiter.try_acquire("api", 500, cost=1).tokens_left, Fraction(0))

    def test_cost_above_capacity_rejected(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        with self.assertRaises(TokenBucketError):
            limiter.try_acquire("api", 0, cost=5)

    def test_invalid_cost_rejected(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        with self.assertRaises(TokenBucketError):
            limiter.try_acquire("api", 0, cost=0)
        with self.assertRaises(TypeError):
            limiter.try_acquire("api", 0, cost=True)

    def test_invalid_rejection_does_not_change_state(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 0, cost=2)
        with self.assertRaises(TokenBucketError):
            limiter.try_acquire("api", 1000, cost=9)
        self.assertEqual(limiter.available("api", 1000), Fraction(4))


class TestRefillMath(unittest.TestCase):
    def test_refill_is_linear_and_exact(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 0, cost=4)
        self.assertEqual(limiter.available("api", 1), Fraction(2, 1000))
        self.assertEqual(limiter.available("api", 1500), Fraction(3))

    def test_refill_caps_at_capacity(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 0, cost=1)
        self.assertEqual(limiter.available("api", 10**9), Fraction(4))

    def test_fractional_remainder_carries_over(self) -> None:
        policy = BucketPolicy(capacity=10, refill_tokens=1, refill_period_ms=3)
        limiter = TokenBucketLimiter({"k": policy})
        limiter.try_acquire("k", 0, cost=10)
        self.assertFalse(limiter.try_acquire("k", 2, cost=1).allowed)
        self.assertEqual(limiter.available("k", 2), Fraction(2, 3))
        # The 2/3 carried over plus 1/3 more makes exactly one whole token at t=3.
        self.assertEqual(limiter.available("k", 3), Fraction(1))
        self.assertTrue(limiter.try_acquire("k", 3, cost=1).allowed)
        self.assertEqual(limiter.available("k", 3), Fraction(0))

    def test_wait_time_estimate_matches_acquire(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 0, cost=4)
        estimate = limiter.wait_time_ms("api", 0, cost=3)
        self.assertEqual(estimate, 1500)
        self.assertFalse(limiter.try_acquire("api", estimate - 1, cost=3).allowed)
        self.assertTrue(limiter.try_acquire("api", estimate, cost=3).allowed)

    def test_wait_time_is_zero_when_available(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        self.assertEqual(limiter.wait_time_ms("api", 0, cost=4), 0)

    def test_wait_time_does_not_change_state(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 0, cost=4)
        limiter.wait_time_ms("api", 2000, cost=1)
        self.assertEqual(limiter.available("api", 0), Fraction(0))

    def test_huge_elapsed_time_is_exact(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 0, cost=4)
        self.assertEqual(limiter.available("api", 10**30), Fraction(4))


class TestMultiKeyIsolation(unittest.TestCase):
    def test_keys_do_not_share_tokens(self) -> None:
        limiter = TokenBucketLimiter({"a": POLICY, "b": POLICY})
        limiter.try_acquire("a", 0, cost=4)
        self.assertFalse(limiter.try_acquire("a", 0).allowed)
        self.assertTrue(limiter.try_acquire("b", 0, cost=4).allowed)

    def test_different_policies_per_key(self) -> None:
        slow = BucketPolicy(capacity=1, refill_tokens=1, refill_period_ms=1000)
        limiter = TokenBucketLimiter({"fast": POLICY, "slow": slow})
        limiter.try_acquire("slow", 0)
        self.assertEqual(limiter.wait_time_ms("slow", 0), 1000)
        self.assertEqual(limiter.wait_time_ms("fast", 0), 0)

    def test_unknown_key_rejected(self) -> None:
        limiter = TokenBucketLimiter({"a": POLICY})
        with self.assertRaises(TokenBucketError):
            limiter.try_acquire("missing", 0)
        with self.assertRaises(TokenBucketError):
            limiter.available("missing", 0)
        with self.assertRaises(TokenBucketError):
            limiter.wait_time_ms("missing", 0)

    def test_non_string_key_rejected_as_type_error(self) -> None:
        limiter = TokenBucketLimiter({"a": POLICY})
        with self.assertRaises(TypeError):
            limiter.try_acquire(["a"], 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.available(None, 0)  # type: ignore[arg-type]

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter({"c": POLICY, "a": POLICY, "b": POLICY})
        limiter.try_acquire("b", 0, cost=2)
        snap = limiter.snapshot(0)
        self.assertEqual([s.key for s in snap], ["a", "b", "c"])
        self.assertEqual(snap[1], BucketSnapshot(key="b", tokens=Fraction(2), capacity=4))
        self.assertEqual(snap[0].tokens, Fraction(4))


class TestTimeValidation(unittest.TestCase):
    def test_time_going_backwards_rejected(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 1000, cost=1)
        with self.assertRaises(TokenBucketError):
            limiter.try_acquire("api", 999, cost=1)
        with self.assertRaises(TokenBucketError):
            limiter.available("api", 0)

    def test_equal_time_is_allowed(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        limiter.try_acquire("api", 1000, cost=1)
        self.assertTrue(limiter.try_acquire("api", 1000, cost=1).allowed)

    def test_negative_time_rejected(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        with self.assertRaises(TokenBucketError):
            limiter.try_acquire("api", -1)

    def test_non_int_time_rejected_as_type_error(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        for bad in (1.0, "1", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                limiter.try_acquire("api", bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.snapshot(1.5)  # type: ignore[arg-type]

    def test_snapshot_rejects_negative_time(self) -> None:
        limiter = TokenBucketLimiter({"api": POLICY})
        with self.assertRaises(TokenBucketError):
            limiter.snapshot(-5)


if __name__ == "__main__":
    unittest.main()
