import dataclasses
import math
import unittest

from repo_ready.pg_ddl_serializable_retry_policy import (
    DEADLOCK_DETECTED,
    RETRYABLE_SQLSTATES,
    SERIALIZATION_FAILURE,
    RetryDelay,
    RetryPolicy,
    RetryPolicyError,
    backoff_schedule,
    is_retryable,
    normalize_sqlstate,
)


class TestSqlstate(unittest.TestCase):
    def test_normalizes_case_and_whitespace(self) -> None:
        self.assertEqual(normalize_sqlstate(" 40p01 "), "40P01")
        self.assertEqual(normalize_sqlstate("40001"), "40001")

    def test_rejects_malformed_codes(self) -> None:
        for bad in ("", "4000", "400011", "40-01", "40 01", "４0001"):
            with self.subTest(bad=bad), self.assertRaises(RetryPolicyError):
                normalize_sqlstate(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(RetryPolicyError):
            normalize_sqlstate(40001)  # type: ignore[arg-type]

    def test_retryable_codes(self) -> None:
        self.assertEqual(set(RETRYABLE_SQLSTATES), {SERIALIZATION_FAILURE, DEADLOCK_DETECTED})
        self.assertTrue(is_retryable("40001"))
        self.assertTrue(is_retryable("40p01"))
        for code in ("23505", "40002", "40003", "57014", "XX000"):
            with self.subTest(code=code):
                self.assertFalse(is_retryable(code))


class TestRetryPolicy(unittest.TestCase):
    def test_defaults_are_valid_and_frozen(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.max_retries, 5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.max_retries = 1  # type: ignore[misc]

    def test_coerces_numbers_to_float(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=4, multiplier=3, jitter_ratio=0)
        self.assertIsInstance(policy.base_delay_s, float)
        self.assertIsInstance(policy.multiplier, float)
        self.assertIsInstance(policy.jitter_ratio, float)

    def test_rejects_invalid_settings(self) -> None:
        cases = [
            {"base_delay_s": 0},
            {"base_delay_s": -1},
            {"base_delay_s": math.nan},
            {"base_delay_s": "0.1"},
            {"base_delay_s": True},
            {"base_delay_s": 1.0, "max_delay_s": 0.5},
            {"max_delay_s": math.inf},
            {"multiplier": 0.5},
            {"jitter_ratio": -0.1},
            {"jitter_ratio": 1.5},
            {"max_retries": -1},
            {"max_retries": 2.0},
            {"max_retries": True},
            {"max_total_delay_s": 0},
            {"max_total_delay_s": math.nan},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(RetryPolicyError):
                RetryPolicy(**kwargs)

    def test_ceiling_grows_exponentially_then_caps(self) -> None:
        policy = RetryPolicy(base_delay_s=0.1, max_delay_s=1.0, multiplier=2.0)
        ceilings = [policy.ceiling(n) for n in range(1, 7)]
        for got, want in zip(ceilings, [0.1, 0.2, 0.4, 0.8, 1.0, 1.0]):
            self.assertAlmostEqual(got, want)

    def test_ceiling_handles_huge_retry_numbers(self) -> None:
        policy = RetryPolicy(base_delay_s=0.1, max_delay_s=5.0, multiplier=10.0)
        self.assertEqual(policy.ceiling(10_000), 5.0)

    def test_constant_multiplier_keeps_base(self) -> None:
        policy = RetryPolicy(base_delay_s=0.3, max_delay_s=1.0, multiplier=1.0)
        self.assertEqual(policy.ceiling(50), 0.3)

    def test_ceiling_rejects_invalid_retry(self) -> None:
        policy = RetryPolicy()
        for bad in (0, -1, 1.0, True):
            with self.subTest(bad=bad), self.assertRaises(RetryPolicyError):
                policy.ceiling(bad)  # type: ignore[arg-type]


class TestBackoffSchedule(unittest.TestCase):
    def test_no_jitter_is_pure_exponential(self) -> None:
        policy = RetryPolicy(base_delay_s=0.1, max_delay_s=0.5, max_retries=4, jitter_ratio=0)
        schedule = backoff_schedule("40001", policy, seed=7)
        self.assertEqual(
            schedule,
            (
                RetryDelay(1, 0.1, 0.1, 0.1),
                RetryDelay(2, 0.2, 0.2, 0.3),
                RetryDelay(3, 0.4, 0.4, 0.7),
                RetryDelay(4, 0.5, 0.5, 1.2),
            ),
        )

    def test_same_seed_is_deterministic(self) -> None:
        policy = RetryPolicy(max_retries=8)
        first = backoff_schedule("40P01", policy, seed=42)
        second = backoff_schedule("40p01", policy, seed=42)
        self.assertEqual(first, second)
        self.assertNotEqual(first, backoff_schedule("40P01", policy, seed=43))

    def test_both_retryable_codes_share_schedule(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(
            backoff_schedule(SERIALIZATION_FAILURE, policy, seed=1),
            backoff_schedule(DEADLOCK_DETECTED, policy, seed=1),
        )

    def test_jittered_delays_stay_within_bounds(self) -> None:
        policy = RetryPolicy(base_delay_s=0.05, max_delay_s=2.0, max_retries=12, jitter_ratio=0.5)
        for seed in range(25):
            schedule = backoff_schedule("40001", policy, seed=seed)
            self.assertEqual(len(schedule), 12)
            total = 0.0
            for entry in schedule:
                with self.subTest(seed=seed, retry=entry.retry):
                    self.assertLessEqual(entry.delay_s, entry.ceiling_s)
                    self.assertGreaterEqual(entry.delay_s, round(entry.ceiling_s * 0.5, 6))
                    self.assertLessEqual(entry.ceiling_s, 2.0)
                    total = round(total + entry.delay_s, 6)
                    self.assertEqual(entry.cumulative_s, total)

    def test_full_jitter_never_negative(self) -> None:
        policy = RetryPolicy(max_retries=20, jitter_ratio=1.0)
        for seed in range(10):
            for entry in backoff_schedule("40001", policy, seed=seed):
                self.assertGreaterEqual(entry.delay_s, 0.0)
                self.assertLessEqual(entry.delay_s, entry.ceiling_s)

    def test_total_budget_truncates_schedule(self) -> None:
        policy = RetryPolicy(
            base_delay_s=0.1,
            max_delay_s=1.0,
            max_retries=10,
            jitter_ratio=0,
            max_total_delay_s=1.0,
        )
        schedule = backoff_schedule("40001", policy, seed=0)
        self.assertEqual([entry.retry for entry in schedule], [1, 2, 3])
        self.assertAlmostEqual(schedule[-1].cumulative_s, 0.7)

    def test_budget_smaller_than_first_delay_yields_empty(self) -> None:
        policy = RetryPolicy(base_delay_s=0.5, jitter_ratio=0, max_total_delay_s=0.1)
        self.assertEqual(backoff_schedule("40001", policy, seed=0), ())

    def test_zero_retries_yields_empty(self) -> None:
        self.assertEqual(backoff_schedule("40001", RetryPolicy(max_retries=0), seed=0), ())

    def test_non_retryable_code_yields_empty(self) -> None:
        self.assertEqual(backoff_schedule("23505", RetryPolicy(), seed=0), ())

    def test_rejects_invalid_arguments(self) -> None:
        policy = RetryPolicy()
        with self.assertRaises(RetryPolicyError):
            backoff_schedule("bad", policy, seed=0)
        with self.assertRaises(RetryPolicyError):
            backoff_schedule("40001", object(), seed=0)  # type: ignore[arg-type]
        for bad_seed in (None, 1.5, "1", True):
            with self.subTest(seed=bad_seed), self.assertRaises(RetryPolicyError):
                backoff_schedule("40001", policy, seed=bad_seed)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
