import dataclasses
import math
import unittest

from repo_ready.d28c_backoff_jitter_162 import (
    BackoffConfigError,
    BackoffPolicy,
    BackoffStep,
    compute_schedule,
    parse_policy,
)


def policy(**overrides: object) -> BackoffPolicy:
    fields: dict[str, object] = {"base_delay": 0.5, "max_delay": 10.0, "max_attempts": 8}
    fields.update(overrides)
    return BackoffPolicy(**fields)  # type: ignore[arg-type]


class TestSchedule(unittest.TestCase):
    def test_same_seed_is_deterministic(self) -> None:
        self.assertEqual(compute_schedule(policy(seed=7)), compute_schedule(policy(seed=7)))

    def test_different_seeds_differ(self) -> None:
        self.assertNotEqual(compute_schedule(policy(seed=1)), compute_schedule(policy(seed=2)))

    def test_steps_ordered_with_cumulative_elapsed(self) -> None:
        steps = compute_schedule(policy(seed=3))
        self.assertEqual([s.attempt for s in steps], list(range(1, 9)))
        running = 0.0
        for step in steps:
            running += step.delay
            self.assertTrue(math.isclose(step.elapsed, running))

    def test_delays_bounded_by_decorrelated_range(self) -> None:
        p = policy(seed=11, multiplier=3.0, max_delay=4.0, max_attempts=50)
        previous = p.base_delay
        for step in compute_schedule(p):
            self.assertGreaterEqual(step.delay, p.base_delay)
            self.assertLessEqual(step.delay, min(p.max_delay, previous * p.multiplier))
            previous = step.delay

    def test_delays_reach_max_delay_cap(self) -> None:
        steps = compute_schedule(policy(max_delay=2.0, max_attempts=40))
        self.assertEqual(max(s.delay for s in steps), 2.0)

    def test_multiplier_one_gives_constant_base(self) -> None:
        steps = compute_schedule(policy(multiplier=1, max_attempts=4))
        self.assertEqual([s.delay for s in steps], [0.5] * 4)

    def test_base_equal_to_max_is_constant(self) -> None:
        steps = compute_schedule(policy(base_delay=1, max_delay=1, max_attempts=3))
        self.assertEqual([s.delay for s in steps], [1.0, 1.0, 1.0])
        self.assertEqual(steps[-1].elapsed, 3.0)

    def test_zero_attempts_is_empty(self) -> None:
        self.assertEqual(compute_schedule(policy(max_attempts=0)), ())

    def test_zero_total_timeout_is_empty(self) -> None:
        self.assertEqual(compute_schedule(policy(total_timeout=0)), ())

    def test_total_timeout_truncates_last_step(self) -> None:
        p = policy(base_delay=1, max_delay=1, max_attempts=10, total_timeout=2.5)
        self.assertEqual(
            compute_schedule(p),
            (BackoffStep(1, 1.0, 1.0), BackoffStep(2, 1.0, 2.0), BackoffStep(3, 0.5, 2.5)),
        )

    def test_total_timeout_exact_boundary(self) -> None:
        p = policy(base_delay=1, max_delay=1, max_attempts=10, total_timeout=2)
        self.assertEqual([s.delay for s in compute_schedule(p)], [1.0, 1.0])

    def test_total_timeout_never_exceeded(self) -> None:
        p = policy(seed=5, max_attempts=100, total_timeout=17.3)
        steps = compute_schedule(p)
        self.assertEqual(steps[-1].elapsed, 17.3)
        self.assertLess(len(steps), 100)

    def test_generous_timeout_does_not_change_schedule(self) -> None:
        self.assertEqual(
            compute_schedule(policy(seed=9, total_timeout=1e6)),
            compute_schedule(policy(seed=9)),
        )

    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(BackoffConfigError):
            compute_schedule({"base_delay": 1})  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def test_normalizes_ints_to_floats(self) -> None:
        p = policy(base_delay=1, max_delay=2, multiplier=2, total_timeout=5)
        self.assertEqual(
            (p.base_delay, p.max_delay, p.multiplier, p.total_timeout), (1.0, 2.0, 2.0, 5.0)
        )
        self.assertIsInstance(p.base_delay, float)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy().seed = 1  # type: ignore[misc]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BackoffConfigError, ValueError))

    def test_invalid_values(self) -> None:
        cases = [
            ({"base_delay": 0}, "base_delay must be positive"),
            ({"base_delay": -1}, "base_delay must be positive"),
            ({"base_delay": "1"}, "base_delay must be a number"),
            ({"base_delay": True}, "base_delay must be a number"),
            ({"base_delay": math.nan}, "base_delay must be finite"),
            ({"max_delay": math.inf}, "max_delay must be finite"),
            ({"max_delay": 0.1}, "max_delay must be >= base_delay"),
            ({"multiplier": 0.9}, "multiplier must be >= 1"),
            ({"multiplier": None}, "multiplier must be a number"),
            ({"max_attempts": -1}, "max_attempts must be >= 0"),
            ({"max_attempts": 2.0}, "max_attempts must be an integer"),
            ({"max_attempts": False}, "max_attempts must be an integer"),
            ({"total_timeout": -0.1}, "total_timeout must be >= 0"),
            ({"total_timeout": "5"}, "total_timeout must be a number"),
            ({"seed": 1.5}, "seed must be an integer"),
            ({"seed": None}, "seed must be an integer"),
        ]
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(BackoffConfigError) as ctx:
                    policy(**overrides)
                self.assertEqual(str(ctx.exception), message)


class TestParsePolicy(unittest.TestCase):
    def test_minimal_record(self) -> None:
        record = {"base_delay": 0.5, "max_delay": 10, "max_attempts": 8}
        self.assertEqual(parse_policy(record), policy())

    def test_full_record(self) -> None:
        record = {
            "base_delay": 1,
            "max_delay": 4,
            "max_attempts": 3,
            "multiplier": 2,
            "total_timeout": 6,
            "seed": 42,
        }
        p = parse_policy(record)
        self.assertEqual((p.multiplier, p.total_timeout, p.seed), (2.0, 6.0, 42))

    def test_empty_record(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            parse_policy({})
        self.assertEqual(
            str(ctx.exception), "missing field(s): base_delay, max_delay, max_attempts"
        )

    def test_unknown_fields_sorted(self) -> None:
        record = {"base_delay": 1, "max_delay": 2, "max_attempts": 1, "zeta": 1, "alpha": 2}
        with self.assertRaises(BackoffConfigError) as ctx:
            parse_policy(record)
        self.assertEqual(str(ctx.exception), "unknown field(s): alpha, zeta")

    def test_malformed_value(self) -> None:
        with self.assertRaises(BackoffConfigError) as ctx:
            parse_policy({"base_delay": "fast", "max_delay": 2, "max_attempts": 1})
        self.assertEqual(str(ctx.exception), "base_delay must be a number")

    def test_non_mapping(self) -> None:
        for record in (None, [], "base_delay=1"):
            with self.subTest(record=record):
                with self.assertRaises(BackoffConfigError):
                    parse_policy(record)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
