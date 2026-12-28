import dataclasses
import math
import unittest

from repo_ready.d28c_backoff_jitter_202 import (
    BackoffError,
    BackoffPolicy,
    RetryDelay,
    compute_backoff,
    parse_policy,
)


def policy(**overrides: object) -> BackoffPolicy:
    fields: dict = {"base_delay": 0.5, "max_delay": 10.0, "max_attempts": 6, "seed": 7}
    fields.update(overrides)
    return BackoffPolicy(**fields)


class TestSchedule(unittest.TestCase):
    def test_same_seed_is_deterministic(self) -> None:
        self.assertEqual(compute_backoff(policy()), compute_backoff(policy()))

    def test_different_seeds_differ(self) -> None:
        self.assertNotEqual(compute_backoff(policy(seed=1)), compute_backoff(policy(seed=2)))

    def test_attempts_are_ordered_and_elapsed_accumulates(self) -> None:
        schedule = compute_backoff(policy())
        self.assertEqual([d.attempt for d in schedule], [1, 2, 3, 4, 5, 6])
        total = 0.0
        for entry in schedule:
            total += entry.delay
            self.assertAlmostEqual(entry.elapsed, total)

    def test_delays_respect_bounds_and_decorrelated_envelope(self) -> None:
        p = policy(max_attempts=50, max_delay=4.0)
        previous = p.base_delay
        for entry in compute_backoff(p):
            self.assertGreaterEqual(entry.delay, p.base_delay)
            self.assertLessEqual(entry.delay, p.max_delay)
            self.assertLessEqual(entry.delay, previous * p.multiplier)
            previous = entry.delay

    def test_schedule_reaches_cap(self) -> None:
        schedule = compute_backoff(policy(max_attempts=40, max_delay=2.0))
        self.assertIn(2.0, [d.delay for d in schedule])

    def test_zero_attempts_gives_empty_schedule(self) -> None:
        self.assertEqual(compute_backoff(policy(max_attempts=0)), ())

    def test_base_equal_to_max_is_constant(self) -> None:
        schedule = compute_backoff(policy(base_delay=1.0, max_delay=1.0, max_attempts=3))
        self.assertEqual(
            schedule,
            (RetryDelay(1, 1.0, 1.0), RetryDelay(2, 1.0, 2.0), RetryDelay(3, 1.0, 3.0)),
        )

    def test_multiplier_one_is_constant(self) -> None:
        schedule = compute_backoff(policy(multiplier=1, max_attempts=4))
        self.assertEqual([d.delay for d in schedule], [0.5] * 4)

    def test_result_is_frozen(self) -> None:
        entry = compute_backoff(policy())[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.delay = 1.0  # type: ignore[misc]


class TestTotalTimeout(unittest.TestCase):
    def test_total_never_exceeds_timeout_and_last_is_truncated(self) -> None:
        schedule = compute_backoff(policy(max_attempts=100, total_timeout=12.5))
        self.assertLess(len(schedule), 100)
        self.assertAlmostEqual(schedule[-1].elapsed, 12.5)
        self.assertLessEqual(math.fsum(d.delay for d in schedule), 12.5 + 1e-9)

    def test_timeout_prefix_matches_uncapped_schedule(self) -> None:
        capped = compute_backoff(policy(total_timeout=3.0))
        uncapped = compute_backoff(policy())
        self.assertEqual(capped[:-1], uncapped[: len(capped) - 1])

    def test_large_timeout_has_no_effect(self) -> None:
        self.assertEqual(compute_backoff(policy(total_timeout=1e6)), compute_backoff(policy()))

    def test_zero_timeout_gives_empty_schedule(self) -> None:
        self.assertEqual(compute_backoff(policy(total_timeout=0)), ())

    def test_timeout_smaller_than_base_delay(self) -> None:
        self.assertEqual(compute_backoff(policy(total_timeout=0.1)), (RetryDelay(1, 0.1, 0.1),))


class TestValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **overrides: object) -> None:
        with self.assertRaises(BackoffError) as ctx:
            policy(**overrides)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_positive_base_delay(self) -> None:
        self.assert_invalid("base_delay must be greater than 0", base_delay=0)
        self.assert_invalid("base_delay must be greater than 0", base_delay=-1.0)

    def test_max_below_base(self) -> None:
        self.assert_invalid("max_delay must be at least base_delay", max_delay=0.25)

    def test_multiplier_below_one(self) -> None:
        self.assert_invalid("multiplier must be at least 1", multiplier=0.5)

    def test_negative_attempts(self) -> None:
        self.assert_invalid("max_attempts must not be negative", max_attempts=-1)

    def test_negative_timeout(self) -> None:
        self.assert_invalid("total_timeout must not be negative", total_timeout=-0.1)

    def test_wrong_types(self) -> None:
        self.assert_invalid("base_delay must be a number", base_delay="1")
        self.assert_invalid("max_delay must be a number", max_delay=None)
        self.assert_invalid("multiplier must be a number", multiplier=True)
        self.assert_invalid("total_timeout must be a number", total_timeout="5")
        self.assert_invalid("max_attempts must be an integer", max_attempts=2.0)
        self.assert_invalid("max_attempts must be an integer", max_attempts=True)
        self.assert_invalid("seed must be an integer", seed="7")

    def test_non_finite_values(self) -> None:
        self.assert_invalid("base_delay must be finite", base_delay=math.nan)
        self.assert_invalid("max_delay must be finite", max_delay=math.inf)
        self.assert_invalid("total_timeout must be finite", total_timeout=math.inf)

    def test_compute_rejects_non_policy(self) -> None:
        with self.assertRaises(BackoffError):
            compute_backoff({"base_delay": 1})  # type: ignore[arg-type]


class TestParsePolicy(unittest.TestCase):
    def test_round_trip(self) -> None:
        record = {"base_delay": 0.5, "max_delay": 10.0, "max_attempts": 6, "seed": 7}
        self.assertEqual(parse_policy(record), policy())

    def test_optional_fields(self) -> None:
        record = {"base_delay": 1, "max_delay": 2, "max_attempts": 1}
        parsed = parse_policy({**record, "multiplier": 2, "total_timeout": None})
        self.assertEqual(parsed.multiplier, 2)
        self.assertIsNone(parsed.total_timeout)

    def test_empty_record(self) -> None:
        with self.assertRaises(BackoffError) as ctx:
            parse_policy({})
        self.assertEqual(
            str(ctx.exception), "missing policy fields: base_delay, max_delay, max_attempts"
        )

    def test_unknown_fields_sorted(self) -> None:
        record = {"base_delay": 1, "max_delay": 2, "max_attempts": 1}
        with self.assertRaises(BackoffError) as ctx:
            parse_policy({**record, "zeta": 1, "alpha": 2})
        self.assertEqual(str(ctx.exception), "unknown policy fields: alpha, zeta")

    def test_non_mapping_record(self) -> None:
        with self.assertRaises(BackoffError) as ctx:
            parse_policy([("base_delay", 1)])  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "policy record must be a mapping")

    def test_malformed_value(self) -> None:
        with self.assertRaises(BackoffError) as ctx:
            parse_policy({"base_delay": "fast", "max_delay": 2, "max_attempts": 1})
        self.assertEqual(str(ctx.exception), "base_delay must be a number")


if __name__ == "__main__":
    unittest.main()
