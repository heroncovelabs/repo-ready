import math
import unittest

from repo_ready.d28c_backoff_jitter_212 import (
    JITTER_DECORRELATED,
    JITTER_NONE,
    BackoffError,
    BackoffPolicy,
    BackoffStep,
    compute_delays,
    compute_schedule,
    parse_policy,
)


def _policy(**overrides):
    params = {"base_delay": 1.0, "max_delay": 30.0, "max_attempts": 6}
    params.update(overrides)
    return BackoffPolicy(**params)


class ExponentialScheduleTests(unittest.TestCase):
    def test_doubles_until_capped(self):
        policy = _policy(max_delay=10.0, jitter=JITTER_NONE)
        self.assertEqual(compute_delays(policy), (1.0, 2.0, 4.0, 8.0, 10.0, 10.0))

    def test_steps_carry_attempt_and_cumulative(self):
        policy = _policy(max_attempts=3, jitter=JITTER_NONE)
        self.assertEqual(
            compute_schedule(policy),
            (BackoffStep(1, 1.0, 1.0), BackoffStep(2, 2.0, 3.0), BackoffStep(3, 4.0, 7.0)),
        )

    def test_custom_multiplier(self):
        policy = _policy(max_attempts=4, multiplier=3, jitter=JITTER_NONE)
        self.assertEqual(compute_delays(policy), (1.0, 3.0, 9.0, 27.0))

    def test_multiplier_one_is_constant(self):
        policy = _policy(max_attempts=3, multiplier=1, jitter=JITTER_NONE)
        self.assertEqual(compute_delays(policy), (1.0, 1.0, 1.0))

    def test_int_inputs_produce_floats(self):
        policy = BackoffPolicy(base_delay=1, max_delay=2, max_attempts=3, jitter=JITTER_NONE)
        delays = compute_delays(policy)
        self.assertEqual(delays, (1.0, 2.0, 2.0))
        self.assertTrue(all(isinstance(delay, float) for delay in delays))

    def test_base_equal_to_max_is_flat(self):
        policy = _policy(base_delay=5.0, max_delay=5.0, max_attempts=3, jitter=JITTER_NONE)
        self.assertEqual(compute_delays(policy), (5.0, 5.0, 5.0))


class DecorrelatedJitterTests(unittest.TestCase):
    def test_same_seed_is_deterministic(self):
        first = compute_schedule(_policy(seed=42, max_attempts=20))
        second = compute_schedule(_policy(seed=42, max_attempts=20))
        self.assertEqual(first, second)

    def test_different_seeds_differ(self):
        self.assertNotEqual(
            compute_delays(_policy(seed=1, max_attempts=10)),
            compute_delays(_policy(seed=2, max_attempts=10)),
        )

    def test_default_jitter_is_decorrelated(self):
        self.assertEqual(_policy().jitter, JITTER_DECORRELATED)

    def test_delays_are_bounded(self):
        policy = _policy(base_delay=0.5, max_delay=8.0, max_attempts=200, multiplier=3, seed=7)
        delays = compute_delays(policy)
        self.assertEqual(len(delays), 200)
        previous = policy.base_delay
        for delay in delays:
            self.assertGreaterEqual(delay, policy.base_delay)
            self.assertLessEqual(delay, policy.max_delay)
            self.assertLessEqual(delay, previous * policy.multiplier)
            previous = delay

    def test_ordering_and_cumulative_are_consistent(self):
        schedule = compute_schedule(_policy(seed=3, max_attempts=12))
        self.assertEqual([step.attempt for step in schedule], list(range(1, 13)))
        running = 0.0
        for step in schedule:
            running += step.delay
            self.assertTrue(math.isclose(step.cumulative, running))

    def test_base_equal_to_max_is_flat(self):
        policy = _policy(base_delay=2.0, max_delay=2.0, max_attempts=4, seed=9)
        self.assertEqual(compute_delays(policy), (2.0, 2.0, 2.0, 2.0))


class TotalTimeoutTests(unittest.TestCase):
    def test_truncates_final_delay_to_timeout(self):
        policy = _policy(max_attempts=10, jitter=JITTER_NONE, total_timeout=10.0)
        schedule = compute_schedule(policy)
        self.assertEqual([step.delay for step in schedule], [1.0, 2.0, 4.0, 3.0])
        self.assertEqual(schedule[-1].cumulative, 10.0)

    def test_exact_fit_stops_at_timeout(self):
        policy = _policy(max_attempts=10, jitter=JITTER_NONE, total_timeout=7.0)
        self.assertEqual(compute_delays(policy), (1.0, 2.0, 4.0))
        self.assertEqual(compute_schedule(policy)[-1].cumulative, 7.0)

    def test_timeout_larger_than_schedule_has_no_effect(self):
        policy = _policy(max_attempts=3, jitter=JITTER_NONE, total_timeout=100.0)
        self.assertEqual(compute_delays(policy), (1.0, 2.0, 4.0))

    def test_zero_timeout_yields_empty_schedule(self):
        self.assertEqual(compute_schedule(_policy(total_timeout=0)), ())

    def test_jittered_schedule_respects_timeout(self):
        policy = _policy(max_attempts=50, seed=11, total_timeout=25.0)
        schedule = compute_schedule(policy)
        self.assertLess(len(schedule), 50)
        self.assertEqual(schedule[-1].cumulative, 25.0)
        self.assertTrue(math.isclose(sum(step.delay for step in schedule), 25.0))


class EmptyInputTests(unittest.TestCase):
    def test_zero_attempts_yields_empty_schedule(self):
        self.assertEqual(compute_schedule(_policy(max_attempts=0)), ())
        self.assertEqual(compute_delays(_policy(max_attempts=0, jitter=JITTER_NONE)), ())


class PolicyValidationTests(unittest.TestCase):
    def assertInvalid(self, **overrides):
        with self.assertRaises(BackoffError):
            _policy(**overrides)

    def test_rejects_non_positive_base_delay(self):
        self.assertInvalid(base_delay=0)
        self.assertInvalid(base_delay=-1.0)

    def test_rejects_max_below_base(self):
        self.assertInvalid(base_delay=5.0, max_delay=4.0)

    def test_rejects_multiplier_below_one(self):
        self.assertInvalid(multiplier=0.5)

    def test_rejects_negative_attempts(self):
        self.assertInvalid(max_attempts=-1)

    def test_rejects_negative_timeout(self):
        self.assertInvalid(total_timeout=-0.1)

    def test_rejects_non_finite_numbers(self):
        self.assertInvalid(base_delay=math.nan)
        self.assertInvalid(max_delay=math.inf)
        self.assertInvalid(multiplier=math.inf)
        self.assertInvalid(total_timeout=math.nan)

    def test_rejects_wrong_types(self):
        self.assertInvalid(base_delay="1")
        self.assertInvalid(max_delay=None)
        self.assertInvalid(base_delay=True)
        self.assertInvalid(max_attempts=2.0)
        self.assertInvalid(max_attempts=True)
        self.assertInvalid(seed="1")
        self.assertInvalid(seed=1.5)
        self.assertInvalid(total_timeout="10")

    def test_rejects_unknown_jitter(self):
        self.assertInvalid(jitter="full")

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(BackoffError, ValueError))


class ParsePolicyTests(unittest.TestCase):
    def test_parses_full_record(self):
        record = {
            "base_delay": 0.5,
            "max_delay": 4,
            "max_attempts": 3,
            "multiplier": 3,
            "total_timeout": 5.0,
            "jitter": "none",
            "seed": 5,
        }
        self.assertEqual(
            parse_policy(record),
            BackoffPolicy(
                base_delay=0.5,
                max_delay=4,
                max_attempts=3,
                multiplier=3,
                total_timeout=5.0,
                jitter=JITTER_NONE,
                seed=5,
            ),
        )

    def test_applies_defaults(self):
        policy = parse_policy({"base_delay": 1, "max_delay": 2, "max_attempts": 1})
        self.assertEqual(policy.multiplier, 2.0)
        self.assertIsNone(policy.total_timeout)
        self.assertEqual(policy.seed, 0)

    def test_rejects_empty_record(self):
        with self.assertRaisesRegex(BackoffError, "missing keys: base_delay, max_delay, max_attempts"):
            parse_policy({})

    def test_rejects_unknown_keys_sorted(self):
        record = {"base_delay": 1, "max_delay": 2, "max_attempts": 1, "zeta": 1, "alpha": 2}
        with self.assertRaisesRegex(BackoffError, "unknown keys: alpha, zeta"):
            parse_policy(record)

    def test_rejects_non_mapping(self):
        for record in (None, [], "base_delay=1", 3):
            with self.subTest(record=record):
                with self.assertRaises(BackoffError):
                    parse_policy(record)

    def test_rejects_malformed_values(self):
        with self.assertRaises(BackoffError):
            parse_policy({"base_delay": "fast", "max_delay": 2, "max_attempts": 1})


if __name__ == "__main__":
    unittest.main()
