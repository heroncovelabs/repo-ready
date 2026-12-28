import dataclasses
import math
import random
import unittest

from repo_ready.d28c_backoff_jitter_082 import (
    BackoffConfigError,
    BackoffPolicy,
    BackoffSchedule,
    compute_schedule,
    policy_from_mapping,
)


class TestComputeSchedule(unittest.TestCase):
    def test_same_seed_is_deterministic(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=10.0, max_attempts=8, seed=42)
        self.assertEqual(compute_schedule(policy), compute_schedule(policy))

    def test_different_seeds_differ(self) -> None:
        a = compute_schedule(BackoffPolicy(max_attempts=6, seed=1))
        b = compute_schedule(BackoffPolicy(max_attempts=6, seed=2))
        self.assertNotEqual(a.delays, b.delays)

    def test_does_not_touch_global_random_state(self) -> None:
        random.seed(7)
        expected = random.random()
        random.seed(7)
        compute_schedule(BackoffPolicy(max_attempts=10, seed=3))
        self.assertEqual(random.random(), expected)

    def test_delays_follow_decorrelated_jitter_bounds(self) -> None:
        policy = BackoffPolicy(base_delay=0.2, max_delay=5.0, multiplier=3.0, max_attempts=20, seed=9)
        schedule = compute_schedule(policy)
        self.assertEqual(len(schedule.delays), 20)
        self.assertFalse(schedule.truncated)
        previous = policy.base_delay
        for delay in schedule.delays:
            self.assertGreaterEqual(delay, policy.base_delay)
            self.assertLessEqual(delay, min(policy.max_delay, previous * policy.multiplier))
            previous = delay

    def test_matches_reference_draws(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=4.0, multiplier=2.0, max_attempts=4, seed=5)
        rng = random.Random(5)
        expected, previous = [], 1.0
        for _ in range(4):
            previous = min(4.0, rng.uniform(1.0, previous * 2.0))
            expected.append(previous)
        self.assertEqual(compute_schedule(policy).delays, tuple(expected))

    def test_multiplier_one_gives_constant_delays(self) -> None:
        schedule = compute_schedule(BackoffPolicy(base_delay=2, max_delay=2, multiplier=1, max_attempts=3))
        self.assertEqual(schedule, BackoffSchedule((2.0, 2.0, 2.0), truncated=False))
        self.assertTrue(all(isinstance(d, float) for d in schedule.delays))

    def test_cap_equal_to_base_pins_every_delay(self) -> None:
        schedule = compute_schedule(BackoffPolicy(base_delay=1.5, max_delay=1.5, max_attempts=5, seed=11))
        self.assertEqual(schedule.delays, (1.5,) * 5)

    def test_zero_attempts_is_empty(self) -> None:
        schedule = compute_schedule(BackoffPolicy(max_attempts=0))
        self.assertEqual(schedule, BackoffSchedule((), truncated=False))
        self.assertEqual(schedule.total, 0.0)

    def test_total_property_sums_delays(self) -> None:
        schedule = compute_schedule(BackoffPolicy(max_attempts=7, seed=4))
        self.assertEqual(schedule.total, math.fsum(schedule.delays))

    def test_result_is_frozen(self) -> None:
        schedule = compute_schedule(BackoffPolicy(max_attempts=1))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.truncated = True  # type: ignore[misc]

    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(BackoffConfigError):
            compute_schedule({"max_attempts": 2})  # type: ignore[arg-type]


class TestTotalTimeout(unittest.TestCase):
    def constant(self, attempts: int, timeout: float) -> BackoffSchedule:
        return compute_schedule(
            BackoffPolicy(base_delay=2, max_delay=2, multiplier=1, max_attempts=attempts, total_timeout=timeout)
        )

    def test_last_delay_trimmed_to_budget(self) -> None:
        self.assertEqual(self.constant(5, 5.0), BackoffSchedule((2.0, 2.0, 1.0), truncated=True))

    def test_exact_fit_on_last_attempt_is_not_truncated(self) -> None:
        self.assertEqual(self.constant(3, 6.0), BackoffSchedule((2.0, 2.0, 2.0), truncated=False))

    def test_budget_exhausted_with_attempts_left(self) -> None:
        self.assertEqual(self.constant(4, 6.0), BackoffSchedule((2.0, 2.0, 2.0), truncated=True))

    def test_zero_timeout_yields_no_delays(self) -> None:
        self.assertEqual(self.constant(3, 0), BackoffSchedule((), truncated=True))

    def test_zero_timeout_with_zero_attempts_not_truncated(self) -> None:
        self.assertEqual(self.constant(0, 0), BackoffSchedule((), truncated=False))

    def test_generous_timeout_leaves_schedule_unchanged(self) -> None:
        base = BackoffPolicy(max_attempts=6, seed=8)
        capped = dataclasses.replace(base, total_timeout=1e9)
        self.assertEqual(compute_schedule(base), compute_schedule(capped))

    def test_total_never_exceeds_timeout(self) -> None:
        for seed in range(25):
            policy = BackoffPolicy(base_delay=0.3, max_delay=4.0, max_attempts=12, total_timeout=7.5, seed=seed)
            schedule = compute_schedule(policy)
            self.assertLessEqual(schedule.total, 7.5 + 1e-9)


class TestPolicyValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **kwargs: object) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            BackoffPolicy(**kwargs)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_defaults_are_valid(self) -> None:
        policy = BackoffPolicy()
        self.assertEqual(policy.max_attempts, 5)
        self.assertIsNone(policy.total_timeout)

    def test_non_positive_base_delay(self) -> None:
        self.assert_invalid("base_delay must be positive", base_delay=0)
        self.assert_invalid("base_delay must be positive", base_delay=-1.0)

    def test_max_delay_below_base(self) -> None:
        self.assert_invalid("max_delay must be >= base_delay", base_delay=2.0, max_delay=1.0)

    def test_multiplier_below_one(self) -> None:
        self.assert_invalid("multiplier must be >= 1", multiplier=0.99)

    def test_negative_attempts(self) -> None:
        self.assert_invalid("max_attempts must be >= 0", max_attempts=-1)

    def test_negative_timeout(self) -> None:
        self.assert_invalid("total_timeout must be >= 0", total_timeout=-0.1)

    def test_non_finite_numbers(self) -> None:
        self.assert_invalid("base_delay must be finite", base_delay=math.nan)
        self.assert_invalid("max_delay must be finite", max_delay=math.inf)
        self.assert_invalid("total_timeout must be finite", total_timeout=math.inf)

    def test_wrong_types(self) -> None:
        self.assert_invalid("base_delay must be a number", base_delay="1")
        self.assert_invalid("multiplier must be a number", multiplier=True)
        self.assert_invalid("max_attempts must be an integer", max_attempts=2.0)
        self.assert_invalid("max_attempts must be an integer", max_attempts=False)
        self.assert_invalid("seed must be an integer", seed="abc")
        self.assert_invalid("total_timeout must be a number", total_timeout="5")


class TestPolicyFromMapping(unittest.TestCase):
    def test_empty_mapping_uses_defaults(self) -> None:
        self.assertEqual(policy_from_mapping({}), BackoffPolicy())

    def test_full_record(self) -> None:
        record = {
            "base_delay": 0.25,
            "max_delay": 8,
            "multiplier": 2.5,
            "max_attempts": 4,
            "total_timeout": 12,
            "seed": 99,
        }
        self.assertEqual(policy_from_mapping(record), BackoffPolicy(**record))  # type: ignore[arg-type]

    def test_unknown_keys_sorted_in_message(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            policy_from_mapping({"zeta": 1, "alpha": 2, "seed": 1})
        self.assertEqual(str(ctx.exception), "unknown policy keys: alpha, zeta")

    def test_malformed_values_rejected(self) -> None:
        with self.assertRaises(BackoffConfigError):
            policy_from_mapping({"max_attempts": "3"})

    def test_non_mapping_rejected(self) -> None:
        for bad in (None, [("seed", 1)], "seed=1"):
            with self.subTest(bad=bad), self.assertRaises(BackoffConfigError):
                policy_from_mapping(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
