import dataclasses
import math
import unittest

from repo_ready.d28c_backoff_jitter_142 import (
    BackoffConfigError,
    BackoffPolicy,
    BackoffSchedule,
    BackoffStep,
    compute_schedule,
    policy_from_mapping,
)


class TestSchedule(unittest.TestCase):
    def test_same_seed_is_deterministic(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=30.0, max_attempts=8)
        first = compute_schedule(policy, seed=142)
        self.assertEqual(first, compute_schedule(policy, seed=142))
        self.assertEqual(len(first.steps), 8)
        self.assertFalse(first.truncated)

    def test_different_seeds_differ(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=30.0, max_attempts=8)
        self.assertNotEqual(
            compute_schedule(policy, seed=1).delays, compute_schedule(policy, seed=2).delays
        )

    def test_delays_within_decorrelated_bounds(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=20.0, multiplier=3.0, max_attempts=50)
        for seed in range(20):
            previous = policy.base_delay
            for delay in compute_schedule(policy, seed).delays:
                self.assertGreaterEqual(delay, policy.base_delay)
                self.assertLessEqual(delay, min(policy.max_delay, previous * policy.multiplier))
                previous = delay

    def test_steps_are_ordered_with_cumulative_elapsed(self) -> None:
        schedule = compute_schedule(BackoffPolicy(0.1, 5.0, max_attempts=6), seed=7)
        self.assertEqual([s.attempt for s in schedule.steps], [1, 2, 3, 4, 5, 6])
        running = 0.0
        for step in schedule.steps:
            running += step.delay
            self.assertTrue(math.isclose(step.elapsed, running))
        self.assertEqual(schedule.total_delay, schedule.steps[-1].elapsed)

    def test_delays_reach_cap(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=2.0, multiplier=10.0, max_attempts=30)
        delays = compute_schedule(policy, seed=3).delays
        self.assertIn(2.0, delays)
        self.assertLessEqual(max(delays), 2.0)

    def test_multiplier_one_gives_constant_base(self) -> None:
        policy = BackoffPolicy(base_delay=0.25, max_delay=1.0, multiplier=1.0, max_attempts=4)
        self.assertEqual(compute_schedule(policy, seed=0).delays, (0.25,) * 4)

    def test_base_equals_max(self) -> None:
        policy = BackoffPolicy(base_delay=2, max_delay=2, max_attempts=3)
        self.assertEqual(compute_schedule(policy, seed=9).delays, (2.0, 2.0, 2.0))

    def test_zero_attempts_is_empty(self) -> None:
        schedule = compute_schedule(BackoffPolicy(1.0, 2.0, max_attempts=0), seed=0)
        self.assertEqual(schedule, BackoffSchedule((), truncated=False))
        self.assertEqual(schedule.delays, ())
        self.assertEqual(schedule.total_delay, 0.0)

    def test_results_are_frozen(self) -> None:
        schedule = compute_schedule(BackoffPolicy(1.0, 2.0, max_attempts=1), seed=0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.truncated = True  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.steps[0].delay = 0.0  # type: ignore[misc]


class TestTotalTimeout(unittest.TestCase):
    def test_timeout_clips_final_delay(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=10, total_timeout=3.5)
        schedule = compute_schedule(policy, seed=0)
        self.assertEqual(schedule.delays, (1.0, 1.0, 1.0, 0.5))
        self.assertEqual(schedule.steps[-1], BackoffStep(4, 0.5, 3.5))
        self.assertEqual(schedule.total_delay, 3.5)
        self.assertTrue(schedule.truncated)

    def test_timeout_never_exceeded(self) -> None:
        policy = BackoffPolicy(base_delay=0.3, max_delay=10.0, max_attempts=40, total_timeout=12.0)
        for seed in range(20):
            schedule = compute_schedule(policy, seed)
            self.assertLessEqual(schedule.total_delay, 12.0)
            self.assertTrue(all(delay > 0 for delay in schedule.delays))

    def test_timeout_exactly_met_on_last_attempt_is_not_truncated(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=3, total_timeout=3.0)
        schedule = compute_schedule(policy, seed=0)
        self.assertEqual(schedule.delays, (1.0, 1.0, 1.0))
        self.assertFalse(schedule.truncated)

    def test_generous_timeout_matches_uncapped(self) -> None:
        capped = BackoffPolicy(0.5, 4.0, max_attempts=5, total_timeout=1000.0)
        uncapped = BackoffPolicy(0.5, 4.0, max_attempts=5)
        self.assertEqual(compute_schedule(capped, 11), compute_schedule(uncapped, 11))

    def test_zero_timeout_is_empty_and_truncated(self) -> None:
        policy = BackoffPolicy(1.0, 2.0, max_attempts=3, total_timeout=0)
        self.assertEqual(compute_schedule(policy, seed=0), BackoffSchedule((), truncated=True))


class TestValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **overrides: object) -> None:
        kwargs: dict[str, object] = {"base_delay": 1.0, "max_delay": 10.0}
        kwargs.update(overrides)
        with self.assertRaises(BackoffConfigError) as ctx:
            BackoffPolicy(**kwargs)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_positive_base(self) -> None:
        self.assert_invalid("base_delay must be positive", base_delay=0)
        self.assert_invalid("base_delay must be positive", base_delay=-1.0)

    def test_max_below_base(self) -> None:
        self.assert_invalid("max_delay must be >= base_delay", max_delay=0.5)

    def test_multiplier_below_one(self) -> None:
        self.assert_invalid("multiplier must be >= 1", multiplier=0.99)

    def test_negative_attempts(self) -> None:
        self.assert_invalid("max_attempts must be >= 0", max_attempts=-1)

    def test_negative_timeout(self) -> None:
        self.assert_invalid("total_timeout must be >= 0", total_timeout=-0.1)

    def test_wrong_types(self) -> None:
        self.assert_invalid("base_delay must be a number", base_delay="1")
        self.assert_invalid("max_delay must be a number", max_delay=None)
        self.assert_invalid("multiplier must be a number", multiplier=True)
        self.assert_invalid("max_attempts must be an integer", max_attempts=2.0)
        self.assert_invalid("max_attempts must be an integer", max_attempts=False)
        self.assert_invalid("total_timeout must be a number", total_timeout="5")

    def test_non_finite(self) -> None:
        self.assert_invalid("base_delay must be finite", base_delay=math.nan)
        self.assert_invalid("max_delay must be finite", max_delay=math.inf)
        self.assert_invalid("total_timeout must be finite", total_timeout=math.inf)

    def test_numbers_are_normalised_to_float(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=4, multiplier=2, total_timeout=9)
        self.assertEqual(
            [type(v) for v in (policy.base_delay, policy.max_delay, policy.multiplier)],
            [float, float, float],
        )
        self.assertIsInstance(policy.total_timeout, float)

    def test_invalid_seed(self) -> None:
        policy = BackoffPolicy(1.0, 2.0)
        for seed in (1.5, "142", None, True):
            with self.assertRaises(BackoffConfigError):
                compute_schedule(policy, seed)  # type: ignore[arg-type]

    def test_invalid_policy_object(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            compute_schedule({"base_delay": 1.0}, seed=0)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "policy must be a BackoffPolicy")


class TestPolicyFromMapping(unittest.TestCase):
    def test_full_record(self) -> None:
        record = {
            "base_delay": 0.5,
            "max_delay": 8,
            "multiplier": 2,
            "max_attempts": 4,
            "total_timeout": 10,
        }
        self.assertEqual(
            policy_from_mapping(record),
            BackoffPolicy(0.5, 8.0, multiplier=2.0, max_attempts=4, total_timeout=10.0),
        )

    def test_defaults_apply(self) -> None:
        self.assertEqual(
            policy_from_mapping({"base_delay": 1, "max_delay": 2}), BackoffPolicy(1.0, 2.0)
        )

    def test_empty_record(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            policy_from_mapping({})
        self.assertEqual(str(ctx.exception), "missing policy fields: base_delay, max_delay")

    def test_unknown_fields_sorted(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            policy_from_mapping({"base_delay": 1, "max_delay": 2, "zeta": 1, "alpha": 0})
        self.assertEqual(str(ctx.exception), "unknown policy fields: alpha, zeta")

    def test_non_string_key(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            policy_from_mapping({"base_delay": 1, "max_delay": 2, 3: "x"})  # type: ignore[dict-item]
        self.assertEqual(str(ctx.exception), "unknown policy fields: 3")

    def test_malformed_values(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            policy_from_mapping({"base_delay": "fast", "max_delay": 2})
        self.assertEqual(str(ctx.exception), "base_delay must be a number")

    def test_not_a_mapping(self) -> None:
        for record in (None, [("base_delay", 1)], "base_delay=1"):
            with self.assertRaises(BackoffConfigError):
                policy_from_mapping(record)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
