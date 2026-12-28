import math
import unittest

from repo_ready.d28c_backoff_jitter_012 import (
    BackoffPolicy,
    BackoffStep,
    compute_delays,
    compute_schedule,
    policy_from_mapping,
)


def policy(**overrides: object) -> BackoffPolicy:
    fields: dict[str, object] = {"base_delay": 0.5, "max_delay": 10.0, "max_attempts": 8, "seed": 7}
    fields.update(overrides)
    return BackoffPolicy(**fields)


class TestPolicyValidation(unittest.TestCase):
    def test_defaults_and_normalization(self) -> None:
        built = BackoffPolicy(base_delay=1, max_delay=4, max_attempts=3)
        self.assertEqual(built.multiplier, 3.0)
        self.assertIsNone(built.total_timeout)
        self.assertEqual(built.seed, 0)
        self.assertIsInstance(built.base_delay, float)
        self.assertIsInstance(built.max_delay, float)

    def test_boundary_values_are_accepted(self) -> None:
        built = BackoffPolicy(base_delay=0, max_delay=0, max_attempts=0, multiplier=1, total_timeout=0)
        self.assertEqual(built.total_timeout, 0.0)

    def test_rejects_wrong_types(self) -> None:
        cases = [
            {"base_delay": "1"},
            {"base_delay": True},
            {"max_delay": None},
            {"multiplier": "2"},
            {"max_attempts": 2.0},
            {"max_attempts": False},
            {"total_timeout": "5"},
            {"seed": 1.5},
            {"seed": True},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(TypeError):
                policy(**overrides)

    def test_rejects_out_of_range_values(self) -> None:
        cases = [
            ({"base_delay": -0.1}, "base_delay"),
            ({"base_delay": math.nan}, "base_delay"),
            ({"max_delay": math.inf}, "max_delay"),
            ({"base_delay": 11.0}, "base_delay must not exceed max_delay"),
            ({"multiplier": 0.99}, "multiplier"),
            ({"max_attempts": -1}, "max_attempts"),
            ({"total_timeout": -1.0}, "total_timeout"),
            ({"total_timeout": math.inf}, "total_timeout"),
        ]
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    policy(**overrides)

    def test_is_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            policy().seed = 1  # type: ignore[misc]


class TestPolicyFromMapping(unittest.TestCase):
    def test_builds_policy(self) -> None:
        record = {"base_delay": 1, "max_delay": 5, "max_attempts": 2, "total_timeout": 3, "seed": 9}
        self.assertEqual(
            policy_from_mapping(record),
            BackoffPolicy(base_delay=1.0, max_delay=5.0, max_attempts=2, total_timeout=3.0, seed=9),
        )

    def test_rejects_non_mapping(self) -> None:
        for record in (None, [("base_delay", 1)], "base_delay=1"):
            with self.subTest(record=record), self.assertRaises(TypeError):
                policy_from_mapping(record)  # type: ignore[arg-type]

    def test_rejects_empty_record(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing fields: base_delay, max_delay, max_attempts"):
            policy_from_mapping({})

    def test_rejects_unknown_fields_in_sorted_order(self) -> None:
        record = {"base_delay": 1, "max_delay": 2, "max_attempts": 1, "zeta": 1, "alpha": 2, 3: 4}
        with self.assertRaisesRegex(ValueError, "unknown fields: 3, alpha, zeta"):
            policy_from_mapping(record)

    def test_rejects_malformed_values(self) -> None:
        with self.assertRaises(TypeError):
            policy_from_mapping({"base_delay": "fast", "max_delay": 2, "max_attempts": 1})
        with self.assertRaises(ValueError):
            policy_from_mapping({"base_delay": 3, "max_delay": 2, "max_attempts": 1})


class TestComputeSchedule(unittest.TestCase):
    def test_is_deterministic_for_same_seed(self) -> None:
        self.assertEqual(compute_schedule(policy()), compute_schedule(policy()))

    def test_different_seeds_differ(self) -> None:
        self.assertNotEqual(compute_delays(policy(seed=1)), compute_delays(policy(seed=2)))

    def test_steps_are_ordered_and_cumulative(self) -> None:
        steps = compute_schedule(policy())
        self.assertEqual([step.attempt for step in steps], list(range(1, 9)))
        total = 0.0
        for step in steps:
            self.assertIsInstance(step, BackoffStep)
            total += step.delay
            self.assertAlmostEqual(step.cumulative, total)

    def test_delays_are_bounded_by_base_and_cap(self) -> None:
        for seed in range(50):
            delays = compute_delays(policy(seed=seed, max_attempts=20))
            self.assertEqual(len(delays), 20)
            for delay in delays:
                self.assertGreaterEqual(delay, 0.5)
                self.assertLessEqual(delay, 10.0)

    def test_delay_never_exceeds_multiplier_times_previous(self) -> None:
        delays = compute_delays(policy(seed=3, max_attempts=30, max_delay=1000.0))
        previous = 0.5
        for delay in delays:
            self.assertLessEqual(delay, previous * 3.0 + 1e-9)
            previous = delay

    def test_zero_attempts_yields_empty_schedule(self) -> None:
        self.assertEqual(compute_schedule(policy(max_attempts=0)), ())
        self.assertEqual(compute_delays(policy(max_attempts=0)), ())

    def test_equal_base_and_cap_gives_constant_delays(self) -> None:
        self.assertEqual(compute_delays(policy(base_delay=2.0, max_delay=2.0, max_attempts=4)), (2.0,) * 4)

    def test_zero_base_and_cap_gives_zero_delays(self) -> None:
        self.assertEqual(compute_delays(policy(base_delay=0, max_delay=0, max_attempts=3)), (0.0,) * 3)

    def test_multiplier_one_keeps_base_delay(self) -> None:
        self.assertEqual(compute_delays(policy(multiplier=1, max_attempts=3)), (0.5,) * 3)

    def test_total_timeout_truncates_final_delay(self) -> None:
        steps = compute_schedule(policy(base_delay=2.0, max_delay=2.0, max_attempts=10, total_timeout=5.0))
        self.assertEqual([step.delay for step in steps], [2.0, 2.0, 1.0])
        self.assertEqual(steps[-1].cumulative, 5.0)

    def test_total_timeout_never_exceeded(self) -> None:
        for seed in range(50):
            steps = compute_schedule(policy(seed=seed, max_attempts=50, total_timeout=12.3))
            for step in steps:
                self.assertLessEqual(step.cumulative, 12.3)
            self.assertEqual(steps[-1].cumulative, 12.3)

    def test_timeout_is_prefix_of_uncapped_schedule(self) -> None:
        uncapped = compute_delays(policy(max_attempts=50))
        capped = compute_delays(policy(max_attempts=50, total_timeout=7.0))
        self.assertEqual(capped[:-1], uncapped[: len(capped) - 1])

    def test_zero_total_timeout_yields_empty_schedule(self) -> None:
        self.assertEqual(compute_schedule(policy(total_timeout=0)), ())

    def test_large_timeout_does_not_limit_attempts(self) -> None:
        self.assertEqual(len(compute_schedule(policy(total_timeout=1e9))), 8)

    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule({"base_delay": 1, "max_delay": 2, "max_attempts": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
