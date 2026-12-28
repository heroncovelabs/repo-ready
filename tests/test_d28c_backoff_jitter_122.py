import dataclasses
import math
import unittest

from repo_ready.d28c_backoff_jitter_122 import (
    BackoffConfigError,
    BackoffPolicy,
    BackoffSchedule,
    compute_schedule,
    policy_from_mapping,
)


class TestSchedule(unittest.TestCase):
    def test_without_jitter_is_capped_exponential(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=10, max_attempts=6, jitter=False)
        schedule = compute_schedule(policy, seed=0)
        self.assertEqual(schedule.delays, (2.0, 4.0, 8.0, 10.0, 10.0, 10.0))
        self.assertFalse(schedule.truncated)
        self.assertEqual(schedule.total, 44.0)

    def test_same_seed_is_deterministic(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=30, max_attempts=10)
        first = compute_schedule(policy, seed=42)
        self.assertEqual(first, compute_schedule(policy, seed=42))
        self.assertNotEqual(first, compute_schedule(policy, seed=43))
        self.assertEqual(len(first.delays), 10)

    def test_jittered_delays_stay_within_bounds(self) -> None:
        policy = BackoffPolicy(base_delay=0.25, max_delay=5, multiplier=3, max_attempts=50)
        for seed in range(20):
            delays = compute_schedule(policy, seed).delays
            previous = policy.base_delay
            for delay in delays:
                self.assertGreaterEqual(delay, policy.base_delay)
                self.assertLessEqual(delay, min(policy.max_delay, previous * policy.multiplier))
                previous = delay

    def test_zero_attempts_gives_empty_schedule(self) -> None:
        schedule = compute_schedule(BackoffPolicy(1, 2, max_attempts=0), seed=1)
        self.assertEqual(schedule, BackoffSchedule((), truncated=False))
        self.assertEqual(schedule.total, 0.0)

    def test_base_equal_to_max_gives_constant_delays(self) -> None:
        schedule = compute_schedule(BackoffPolicy(3, 3, max_attempts=4), seed=7)
        self.assertEqual(schedule.delays, (3.0, 3.0, 3.0, 3.0))

    def test_multiplier_one_keeps_base_delay(self) -> None:
        schedule = compute_schedule(BackoffPolicy(2, 100, multiplier=1, max_attempts=3), seed=5)
        self.assertEqual(schedule.delays, (2.0, 2.0, 2.0))

    def test_result_is_frozen(self) -> None:
        schedule = compute_schedule(BackoffPolicy(1, 2), seed=0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.truncated = True  # type: ignore[misc]


class TestTotalTimeout(unittest.TestCase):
    def test_last_delay_shortened_to_budget(self) -> None:
        policy = BackoffPolicy(1, 10, max_attempts=6, total_timeout=11, jitter=False)
        schedule = compute_schedule(policy, seed=0)
        self.assertEqual(schedule.delays, (2.0, 4.0, 5.0))
        self.assertTrue(schedule.truncated)
        self.assertEqual(schedule.total, 11.0)

    def test_budget_exactly_reached_is_not_truncated(self) -> None:
        policy = BackoffPolicy(1, 10, max_attempts=3, total_timeout=14, jitter=False)
        schedule = compute_schedule(policy, seed=0)
        self.assertEqual(schedule.delays, (2.0, 4.0, 8.0))
        self.assertFalse(schedule.truncated)

    def test_budget_exhausted_without_zero_delay(self) -> None:
        policy = BackoffPolicy(1, 10, max_attempts=5, total_timeout=6, jitter=False)
        schedule = compute_schedule(policy, seed=0)
        self.assertEqual(schedule.delays, (2.0, 4.0))
        self.assertTrue(schedule.truncated)

    def test_zero_timeout_gives_empty_truncated_schedule(self) -> None:
        schedule = compute_schedule(BackoffPolicy(1, 10, total_timeout=0), seed=0)
        self.assertEqual(schedule, BackoffSchedule((), truncated=True))

    def test_jittered_total_never_exceeds_budget(self) -> None:
        policy = BackoffPolicy(0.1, 4, max_attempts=100, total_timeout=9.5)
        for seed in range(20):
            schedule = compute_schedule(policy, seed)
            self.assertTrue(schedule.truncated)
            self.assertTrue(math.isclose(schedule.total, 9.5) or schedule.total < 9.5)
            self.assertTrue(all(delay > 0 for delay in schedule.delays))


class TestPolicyValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **kwargs: object) -> None:
        params: dict[str, object] = {"base_delay": 1, "max_delay": 10}
        params.update(kwargs)
        with self.assertRaises(BackoffConfigError) as ctx:
            BackoffPolicy(**params)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_numbers_are_normalised_to_float(self) -> None:
        policy = BackoffPolicy(1, 10, multiplier=3, total_timeout=60)
        self.assertEqual(
            (policy.base_delay, policy.max_delay, policy.multiplier, policy.total_timeout),
            (1.0, 10.0, 3.0, 60.0),
        )
        self.assertIsInstance(policy.base_delay, float)

    def test_invalid_types(self) -> None:
        self.assert_invalid("base_delay must be a number", base_delay="1")
        self.assert_invalid("max_delay must be a number", max_delay=None)
        self.assert_invalid("multiplier must be a number", multiplier=True)
        self.assert_invalid("max_attempts must be an integer", max_attempts=2.0)
        self.assert_invalid("max_attempts must be an integer", max_attempts=False)
        self.assert_invalid("total_timeout must be a number", total_timeout="5")
        self.assert_invalid("jitter must be a boolean", jitter=1)

    def test_non_finite_values(self) -> None:
        self.assert_invalid("base_delay must be finite", base_delay=math.nan)
        self.assert_invalid("max_delay must be finite", max_delay=math.inf)
        self.assert_invalid("total_timeout must be finite", total_timeout=math.inf)

    def test_out_of_range_values(self) -> None:
        self.assert_invalid("base_delay must be positive", base_delay=0)
        self.assert_invalid("base_delay must be positive", base_delay=-1)
        self.assert_invalid("max_delay must be >= base_delay", max_delay=0.5)
        self.assert_invalid("multiplier must be >= 1", multiplier=0.99)
        self.assert_invalid("max_attempts must be >= 0", max_attempts=-1)
        self.assert_invalid("total_timeout must be >= 0", total_timeout=-0.1)

    def test_invalid_seed(self) -> None:
        policy = BackoffPolicy(1, 10)
        for seed in (None, 1.5, "1", True):
            with self.assertRaises(BackoffConfigError) as ctx:
                compute_schedule(policy, seed)  # type: ignore[arg-type]
            self.assertEqual(str(ctx.exception), "seed must be an integer")

    def test_invalid_policy_argument(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            compute_schedule({"base_delay": 1, "max_delay": 2}, seed=0)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "policy must be a BackoffPolicy")


class TestPolicyFromMapping(unittest.TestCase):
    def test_minimal_record_uses_defaults(self) -> None:
        policy = policy_from_mapping({"base_delay": 0.5, "max_delay": 8})
        self.assertEqual(policy, BackoffPolicy(0.5, 8.0))

    def test_full_record(self) -> None:
        record = {
            "base_delay": 1,
            "max_delay": 20,
            "multiplier": 1.5,
            "max_attempts": 3,
            "total_timeout": 30,
            "jitter": False,
        }
        self.assertEqual(
            policy_from_mapping(record),
            BackoffPolicy(1, 20, multiplier=1.5, max_attempts=3, total_timeout=30, jitter=False),
        )

    def test_empty_record_reports_missing_keys(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            policy_from_mapping({})
        self.assertEqual(str(ctx.exception), "missing policy keys: base_delay, max_delay")

    def test_unknown_keys_reported_sorted(self) -> None:
        record = {"base_delay": 1, "max_delay": 2, "zeta": 1, "alpha": 2, 3: "x"}
        with self.assertRaises(BackoffConfigError) as ctx:
            policy_from_mapping(record)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "unknown policy keys: 3, alpha, zeta")

    def test_malformed_values_rejected(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            policy_from_mapping({"base_delay": "fast", "max_delay": 2})
        self.assertEqual(str(ctx.exception), "base_delay must be a number")

    def test_non_mapping_rejected(self) -> None:
        for record in (None, [("base_delay", 1)], "base_delay=1"):
            with self.assertRaises(BackoffConfigError) as ctx:
                policy_from_mapping(record)  # type: ignore[arg-type]
            self.assertEqual(str(ctx.exception), "record must be a mapping")


if __name__ == "__main__":
    unittest.main()
