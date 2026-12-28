import dataclasses
import math
import unittest

from repo_ready.d28c_backoff_jitter_242 import (
    BackoffError,
    BackoffPolicy,
    BackoffSchedule,
    compute_schedule,
    policy_from_mapping,
)


def policy(**overrides: object) -> BackoffPolicy:
    fields: dict = {"base_delay": 0.1, "max_delay": 5.0, "max_attempts": 8, "seed": 42}
    fields.update(overrides)
    return BackoffPolicy(**fields)


class TestSchedule(unittest.TestCase):
    def test_same_seed_is_deterministic(self) -> None:
        self.assertEqual(compute_schedule(policy()), compute_schedule(policy()))

    def test_different_seeds_differ(self) -> None:
        self.assertNotEqual(
            compute_schedule(policy(seed=1)).delays, compute_schedule(policy(seed=2)).delays
        )

    def test_delays_are_bounded_by_decorrelated_rule(self) -> None:
        p = policy(max_attempts=50, multiplier=2.5)
        schedule = compute_schedule(p)
        self.assertEqual(len(schedule.delays), 50)
        previous = p.base_delay
        for delay in schedule.delays:
            self.assertGreaterEqual(delay, p.base_delay)
            self.assertLessEqual(delay, min(p.max_delay, previous * p.multiplier))
            previous = delay
        self.assertTrue(math.isclose(schedule.total, sum(schedule.delays)))
        self.assertFalse(schedule.timed_out)

    def test_max_delay_caps_growth(self) -> None:
        schedule = compute_schedule(policy(base_delay=1.0, max_delay=1.5, max_attempts=30))
        self.assertTrue(all(1.0 <= d <= 1.5 for d in schedule.delays))
        self.assertIn(1.5, schedule.delays)

    def test_multiplier_one_gives_constant_delay(self) -> None:
        schedule = compute_schedule(policy(multiplier=1, max_attempts=4))
        self.assertEqual(schedule.delays, (0.1, 0.1, 0.1, 0.1))

    def test_base_equal_to_max_gives_constant_delay(self) -> None:
        schedule = compute_schedule(policy(base_delay=2, max_delay=2, max_attempts=3))
        self.assertEqual(schedule, BackoffSchedule((2.0, 2.0, 2.0), 6.0, False))

    def test_zero_attempts_is_empty(self) -> None:
        self.assertEqual(compute_schedule(policy(max_attempts=0)), BackoffSchedule((), 0.0, False))

    def test_total_timeout_clips_final_delay(self) -> None:
        uncapped = compute_schedule(policy(max_attempts=20))
        budget = uncapped.delays[0] + uncapped.delays[1] + uncapped.delays[2] / 2
        capped = compute_schedule(policy(max_attempts=20, total_timeout=budget))
        self.assertTrue(capped.timed_out)
        self.assertEqual(capped.delays[:2], uncapped.delays[:2])
        self.assertEqual(len(capped.delays), 3)
        self.assertTrue(math.isclose(capped.delays[2], uncapped.delays[2] / 2))
        self.assertEqual(capped.total, budget)

    def test_budget_exactly_consumed_stops_without_zero_delay(self) -> None:
        p = policy(base_delay=1, max_delay=1, max_attempts=5, total_timeout=2)
        self.assertEqual(compute_schedule(p), BackoffSchedule((1.0, 1.0), 2.0, True))

    def test_budget_exactly_matching_all_attempts_is_not_timed_out(self) -> None:
        p = policy(base_delay=1, max_delay=1, max_attempts=2, total_timeout=2)
        self.assertEqual(compute_schedule(p), BackoffSchedule((1.0, 1.0), 2.0, False))

    def test_zero_timeout_yields_no_delays(self) -> None:
        self.assertEqual(
            compute_schedule(policy(total_timeout=0)), BackoffSchedule((), 0.0, True)
        )

    def test_generous_timeout_does_not_change_schedule(self) -> None:
        uncapped = compute_schedule(policy())
        capped = compute_schedule(policy(total_timeout=1e6))
        self.assertEqual(capped, uncapped)

    def test_results_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy().seed = 1  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            compute_schedule(policy()).total = 0.0  # type: ignore[misc]


class TestPolicyValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **overrides: object) -> None:
        with self.assertRaises(BackoffError) as ctx:
            policy(**overrides)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_positive_base_delay(self) -> None:
        self.assert_invalid("base_delay must be positive", base_delay=0)
        self.assert_invalid("base_delay must be positive", base_delay=-1)

    def test_max_below_base(self) -> None:
        self.assert_invalid("max_delay must be >= base_delay", base_delay=2, max_delay=1)

    def test_multiplier_below_one(self) -> None:
        self.assert_invalid("multiplier must be >= 1", multiplier=0.5)

    def test_negative_attempts(self) -> None:
        self.assert_invalid("max_attempts must be >= 0", max_attempts=-1)

    def test_negative_timeout(self) -> None:
        self.assert_invalid("total_timeout must be >= 0", total_timeout=-0.1)

    def test_non_finite_numbers(self) -> None:
        self.assert_invalid("base_delay must be finite", base_delay=math.nan)
        self.assert_invalid("max_delay must be finite", max_delay=math.inf)
        self.assert_invalid("total_timeout must be finite", total_timeout=math.inf)

    def test_wrong_types(self) -> None:
        self.assert_invalid("base_delay must be a number", base_delay="0.1")
        self.assert_invalid("multiplier must be a number", multiplier=True)
        self.assert_invalid("max_attempts must be an integer", max_attempts=3.0)
        self.assert_invalid("max_attempts must be an integer", max_attempts=True)
        self.assert_invalid("seed must be an integer", seed="42")
        self.assert_invalid("total_timeout must be a number", total_timeout="10")


class TestPolicyFromMapping(unittest.TestCase):
    def test_round_trip(self) -> None:
        record = {"base_delay": 0.1, "max_delay": 5.0, "max_attempts": 8, "seed": 42}
        self.assertEqual(policy_from_mapping(record), policy())

    def test_defaults_applied(self) -> None:
        p = policy_from_mapping({"base_delay": 1, "max_delay": 2, "max_attempts": 0})
        self.assertEqual((p.multiplier, p.total_timeout, p.seed), (3.0, None, 0))

    def test_empty_record(self) -> None:
        with self.assertRaises(BackoffError) as ctx:
            policy_from_mapping({})
        self.assertEqual(str(ctx.exception), "missing fields: base_delay, max_delay, max_attempts")

    def test_unknown_fields_sorted(self) -> None:
        record = {"base_delay": 1, "max_delay": 2, "max_attempts": 1, "zeta": 1, "alpha": 2}
        with self.assertRaises(BackoffError) as ctx:
            policy_from_mapping(record)
        self.assertEqual(str(ctx.exception), "unknown fields: alpha, zeta")

    def test_non_mapping_record(self) -> None:
        with self.assertRaises(BackoffError) as ctx:
            policy_from_mapping([("base_delay", 1)])  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "record must be a mapping")

    def test_malformed_values_are_validated(self) -> None:
        with self.assertRaises(BackoffError) as ctx:
            policy_from_mapping({"base_delay": None, "max_delay": 2, "max_attempts": 1})
        self.assertEqual(str(ctx.exception), "base_delay must be a number")


if __name__ == "__main__":
    unittest.main()
