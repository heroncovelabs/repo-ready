import dataclasses
import random
import unittest

from repo_ready.d28c_backoff_jitter_062 import (
    BackoffPolicy,
    BackoffSchedule,
    backoff_jitter,
)


def policy(**overrides) -> BackoffPolicy:
    values = {"base_delay": 0.1, "max_delay": 10.0, "max_attempts": 6, "seed": 7}
    values.update(overrides)
    return BackoffPolicy(**values)


class HappyPathTests(unittest.TestCase):
    def test_returns_schedule_with_one_delay_per_retry(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=4))
        self.assertIsInstance(schedule, BackoffSchedule)
        self.assertEqual(len(schedule.delays), 3)
        self.assertFalse(schedule.truncated)

    def test_same_seed_gives_identical_schedule(self) -> None:
        self.assertEqual(backoff_jitter(policy()), backoff_jitter(policy()))

    def test_different_seed_changes_delays(self) -> None:
        self.assertNotEqual(
            backoff_jitter(policy(seed=1)).delays,
            backoff_jitter(policy(seed=2)).delays,
        )

    def test_every_delay_within_base_and_cap(self) -> None:
        for seed in range(50):
            delays = backoff_jitter(policy(seed=seed, max_attempts=30)).delays
            for delay in delays:
                self.assertGreaterEqual(delay, 0.1)
                self.assertLessEqual(delay, 10.0)

    def test_delay_bounded_by_growth_times_previous(self) -> None:
        delays = backoff_jitter(policy(seed=3, max_attempts=10)).delays
        previous = 0.1
        for delay in delays:
            self.assertLessEqual(delay, min(10.0, previous * 3.0) + 1e-12)
            self.assertGreaterEqual(delay, 0.1)
            previous = delay

    def test_total_is_sum_of_delays(self) -> None:
        schedule = backoff_jitter(policy())
        self.assertEqual(schedule.total, sum(schedule.delays))

    def test_default_growth_is_three(self) -> None:
        self.assertEqual(policy().growth, 3.0)

    def test_integer_inputs_are_normalised_to_float(self) -> None:
        p = BackoffPolicy(base_delay=1, max_delay=4, max_attempts=3, seed=0)
        self.assertIsInstance(p.base_delay, float)
        self.assertIsInstance(p.max_delay, float)
        self.assertIsInstance(p.growth, float)
        self.assertEqual(p, BackoffPolicy(base_delay=1.0, max_delay=4.0, max_attempts=3, seed=0))

    def test_policy_is_frozen(self) -> None:
        p = policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.seed = 9  # type: ignore[misc]

    def test_schedule_is_frozen(self) -> None:
        schedule = backoff_jitter(policy())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.total = 0.0  # type: ignore[misc]

    def test_delays_is_tuple_in_attempt_order(self) -> None:
        schedule = backoff_jitter(policy())
        self.assertIsInstance(schedule.delays, tuple)
        self.assertEqual(schedule.delays, backoff_jitter(policy()).delays)


class EdgeCaseTests(unittest.TestCase):
    def test_single_attempt_has_no_delays(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=1))
        self.assertEqual(schedule.delays, ())
        self.assertEqual(schedule.total, 0.0)
        self.assertFalse(schedule.truncated)

    def test_two_attempts_has_one_delay(self) -> None:
        self.assertEqual(len(backoff_jitter(policy(max_attempts=2)).delays), 1)

    def test_base_equal_to_cap_gives_constant_delays(self) -> None:
        schedule = backoff_jitter(
            BackoffPolicy(base_delay=2.0, max_delay=2.0, max_attempts=5, seed=11)
        )
        self.assertEqual(schedule.delays, (2.0, 2.0, 2.0, 2.0))
        self.assertEqual(schedule.total, 8.0)

    def test_growth_one_keeps_delays_at_base(self) -> None:
        schedule = backoff_jitter(
            BackoffPolicy(base_delay=0.5, max_delay=9.0, max_attempts=4, seed=2, growth=1.0)
        )
        self.assertEqual(schedule.delays, (0.5, 0.5, 0.5))

    def test_huge_growth_is_clamped_to_cap(self) -> None:
        schedule = backoff_jitter(
            BackoffPolicy(base_delay=1.0, max_delay=5.0, max_attempts=8, seed=4, growth=1e300)
        )
        self.assertTrue(all(1.0 <= d <= 5.0 for d in schedule.delays))

    def test_timeout_exactly_equal_to_total_is_not_truncated(self) -> None:
        full = backoff_jitter(policy(max_attempts=5))
        capped = backoff_jitter(policy(max_attempts=5, total_timeout=full.total))
        self.assertEqual(capped.delays, full.delays)
        self.assertFalse(capped.truncated)

    def test_timeout_truncates_schedule_before_exceeding_cap(self) -> None:
        full = backoff_jitter(policy(max_attempts=10))
        cap = full.delays[0] + full.delays[1] + 1e-9
        capped = backoff_jitter(policy(max_attempts=10, total_timeout=cap))
        self.assertEqual(capped.delays, full.delays[:2])
        self.assertTrue(capped.truncated)
        self.assertLessEqual(capped.total, cap)

    def test_tiny_timeout_yields_no_delays_and_truncated(self) -> None:
        schedule = backoff_jitter(policy(base_delay=1.0, max_delay=2.0, total_timeout=0.5))
        self.assertEqual(schedule.delays, ())
        self.assertTrue(schedule.truncated)
        self.assertEqual(schedule.total, 0.0)

    def test_timeout_never_exceeded(self) -> None:
        for seed in range(30):
            schedule = backoff_jitter(policy(seed=seed, max_attempts=40, total_timeout=20.0))
            self.assertLessEqual(schedule.total, 20.0)

    def test_timeout_does_not_change_earlier_delays(self) -> None:
        full = backoff_jitter(policy(max_attempts=8))
        capped = backoff_jitter(policy(max_attempts=8, total_timeout=5.0))
        self.assertEqual(capped.delays, full.delays[: len(capped.delays)])

    def test_large_max_attempts_accepted(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=2000))
        self.assertEqual(len(schedule.delays), 1999)

    def test_negative_seed_is_accepted(self) -> None:
        self.assertEqual(
            backoff_jitter(policy(seed=-5)), backoff_jitter(policy(seed=-5))
        )

    def test_large_int_seed_is_accepted(self) -> None:
        self.assertEqual(
            backoff_jitter(policy(seed=10**30)).delays,
            backoff_jitter(policy(seed=10**30)).delays,
        )


class InvalidInputTests(unittest.TestCase):
    def assertTypeRejected(self, **overrides) -> None:
        with self.assertRaises(TypeError):
            policy(**overrides)

    def assertValueRejected(self, **overrides) -> None:
        with self.assertRaises(ValueError):
            policy(**overrides)

    def test_none_base_delay_is_type_error(self) -> None:
        self.assertTypeRejected(base_delay=None)

    def test_string_max_delay_is_type_error(self) -> None:
        self.assertTypeRejected(max_delay="10")

    def test_list_growth_is_type_error(self) -> None:
        self.assertTypeRejected(growth=[3.0])

    def test_bool_base_delay_is_type_error(self) -> None:
        self.assertTypeRejected(base_delay=True)

    def test_bool_max_attempts_is_type_error(self) -> None:
        self.assertTypeRejected(max_attempts=True)

    def test_bool_seed_is_type_error(self) -> None:
        self.assertTypeRejected(seed=False)

    def test_float_max_attempts_is_type_error(self) -> None:
        self.assertTypeRejected(max_attempts=3.0)

    def test_float_seed_is_type_error(self) -> None:
        self.assertTypeRejected(seed=1.5)

    def test_bool_total_timeout_is_type_error(self) -> None:
        self.assertTypeRejected(total_timeout=True)

    def test_list_total_timeout_is_type_error(self) -> None:
        self.assertTypeRejected(total_timeout=[1.0])

    def test_zero_base_delay_rejected(self) -> None:
        self.assertValueRejected(base_delay=0)

    def test_negative_base_delay_rejected(self) -> None:
        self.assertValueRejected(base_delay=-0.1)

    def test_nan_base_delay_rejected(self) -> None:
        self.assertValueRejected(base_delay=float("nan"))

    def test_infinite_max_delay_rejected(self) -> None:
        self.assertValueRejected(max_delay=float("inf"))

    def test_too_large_int_max_delay_rejected(self) -> None:
        self.assertValueRejected(max_delay=10**400)

    def test_too_large_int_total_timeout_rejected(self) -> None:
        self.assertValueRejected(total_timeout=10**400)

    def test_max_delay_below_base_rejected(self) -> None:
        self.assertValueRejected(base_delay=2.0, max_delay=1.0)

    def test_growth_below_one_rejected(self) -> None:
        self.assertValueRejected(growth=0.5)

    def test_nan_growth_rejected(self) -> None:
        self.assertValueRejected(growth=float("nan"))

    def test_zero_max_attempts_rejected(self) -> None:
        self.assertValueRejected(max_attempts=0)

    def test_negative_max_attempts_rejected(self) -> None:
        self.assertValueRejected(max_attempts=-3)

    def test_max_attempts_over_limit_rejected(self) -> None:
        self.assertValueRejected(max_attempts=1_000_001)

    def test_zero_total_timeout_rejected(self) -> None:
        self.assertValueRejected(total_timeout=0)

    def test_negative_total_timeout_rejected(self) -> None:
        self.assertValueRejected(total_timeout=-1.0)

    def test_nan_total_timeout_rejected(self) -> None:
        self.assertValueRejected(total_timeout=float("nan"))

    def test_backoff_jitter_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            backoff_jitter({"base_delay": 1.0})  # type: ignore[arg-type]

    def test_backoff_jitter_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            backoff_jitter(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
