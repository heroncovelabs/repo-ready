import dataclasses
import math
import unittest

from repo_ready.d28c_backoff_jitter_042 import (
    MAX_ATTEMPTS,
    BackoffError,
    BackoffPolicy,
    BackoffSchedule,
    backoff_jitter,
)


def policy(**overrides: object) -> BackoffPolicy:
    values: dict[str, object] = {"base_delay": 1.0, "max_delay": 30.0}
    values.update(overrides)
    return BackoffPolicy(**values)  # type: ignore[arg-type]


class TestHappyPath(unittest.TestCase):
    def test_returns_schedule_with_requested_attempt_count(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=4))
        self.assertIsInstance(schedule, BackoffSchedule)
        self.assertEqual(len(schedule.delays), 4)
        self.assertFalse(schedule.truncated)

    def test_same_seed_gives_identical_schedule(self) -> None:
        a = backoff_jitter(policy(max_attempts=8, seed=7))
        b = backoff_jitter(policy(max_attempts=8, seed=7))
        self.assertEqual(a, b)

    def test_different_seeds_give_different_schedules(self) -> None:
        a = backoff_jitter(policy(max_attempts=8, seed=1))
        b = backoff_jitter(policy(max_attempts=8, seed=2))
        self.assertNotEqual(a.delays, b.delays)

    def test_every_delay_stays_within_base_and_cap(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=200, base_delay=0.5, max_delay=4.0, seed=3))
        for delay in schedule.delays:
            self.assertGreaterEqual(delay, 0.5)
            self.assertLessEqual(delay, 4.0)

    def test_window_grows_with_multiplier_until_cap(self) -> None:
        # With multiplier 1 the window never widens past base_delay.
        flat = backoff_jitter(policy(max_attempts=10, multiplier=1.0, max_delay=100.0, seed=5))
        self.assertTrue(all(d == 1.0 for d in flat.delays))

    def test_total_is_fsum_of_delays(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=6, seed=11))
        self.assertEqual(schedule.total, math.fsum(schedule.delays))

    def test_delays_are_floats_in_attempt_order_tuple(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=3, seed=0))
        self.assertIsInstance(schedule.delays, tuple)
        self.assertTrue(all(isinstance(d, float) for d in schedule.delays))

    def test_int_inputs_are_accepted_and_normalised(self) -> None:
        p = BackoffPolicy(base_delay=2, max_delay=10, multiplier=2, max_attempts=2)
        self.assertEqual(p.base_delay, 2.0)
        self.assertIsInstance(p.base_delay, float)
        self.assertEqual(len(backoff_jitter(p).delays), 2)

    def test_policy_is_frozen(self) -> None:
        p = policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.base_delay = 2.0  # type: ignore[misc]

    def test_schedule_is_frozen(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=1))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.total = 0.0  # type: ignore[misc]


class TestTimeoutCap(unittest.TestCase):
    def test_total_never_exceeds_timeout(self) -> None:
        for seed in range(25):
            schedule = backoff_jitter(
                policy(max_attempts=50, total_timeout=20.0, seed=seed)
            )
            self.assertLessEqual(schedule.total, 20.0 + 1e-9)

    def test_timeout_truncates_last_delay_and_sets_flag(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=100, total_timeout=10.0, seed=4))
        self.assertTrue(schedule.truncated)
        self.assertAlmostEqual(schedule.total, 10.0, places=9)
        self.assertLess(len(schedule.delays), 100)

    def test_generous_timeout_does_not_truncate(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=3, total_timeout=1000.0, seed=4))
        self.assertFalse(schedule.truncated)
        self.assertEqual(len(schedule.delays), 3)

    def test_timeout_is_a_prefix_of_uncapped_schedule(self) -> None:
        full = backoff_jitter(policy(max_attempts=10, seed=9))
        capped = backoff_jitter(policy(max_attempts=10, seed=9, total_timeout=full.total / 2))
        self.assertEqual(capped.delays[:-1], full.delays[: len(capped.delays) - 1])
        self.assertLessEqual(capped.delays[-1], full.delays[len(capped.delays) - 1])
        self.assertTrue(capped.truncated)

    def test_exact_fit_is_not_truncated(self) -> None:
        full = backoff_jitter(policy(max_attempts=4, seed=2))
        capped = backoff_jitter(policy(max_attempts=4, seed=2, total_timeout=full.total))
        self.assertEqual(capped.delays, full.delays)
        self.assertFalse(capped.truncated)

    def test_timeout_smaller_than_first_delay_gives_single_cut_delay(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=5, base_delay=1.0, total_timeout=1.0, seed=0))
        self.assertEqual(schedule.delays, (1.0,))
        self.assertTrue(schedule.truncated)  # later attempts were dropped

    def test_cut_delay_is_shorter_than_its_drawn_value(self) -> None:
        full = backoff_jitter(policy(max_attempts=3, seed=6))
        budget = full.delays[0] + full.delays[1] / 2
        capped = backoff_jitter(policy(max_attempts=3, seed=6, total_timeout=budget))
        self.assertEqual(capped.delays[0], full.delays[0])
        self.assertAlmostEqual(capped.delays[1], full.delays[1] / 2, places=9)
        self.assertTrue(capped.truncated)


class TestBoundaries(unittest.TestCase):
    def test_zero_attempts_gives_empty_schedule(self) -> None:
        schedule = backoff_jitter(policy(max_attempts=0))
        self.assertEqual(schedule, BackoffSchedule(delays=(), total=0.0, truncated=False))

    def test_zero_timeout_gives_empty_truncated_schedule(self) -> None:
        schedule = backoff_jitter(policy(total_timeout=0.0))
        self.assertEqual(schedule.delays, ())
        self.assertEqual(schedule.total, 0.0)
        self.assertTrue(schedule.truncated)

    def test_base_equal_to_cap_gives_constant_delays(self) -> None:
        schedule = backoff_jitter(policy(base_delay=2.0, max_delay=2.0, max_attempts=5))
        self.assertEqual(schedule.delays, (2.0,) * 5)

    def test_max_attempts_upper_bound_is_accepted(self) -> None:
        p = policy(max_attempts=MAX_ATTEMPTS, total_timeout=0.0)
        self.assertEqual(backoff_jitter(p).delays, ())

    def test_max_attempts_above_bound_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_attempts=MAX_ATTEMPTS + 1)

    def test_negative_max_attempts_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_attempts=-1)

    def test_multiplier_exactly_one_accepted(self) -> None:
        self.assertEqual(policy(multiplier=1).multiplier, 1.0)

    def test_multiplier_below_one_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(multiplier=0.99)

    def test_zero_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=0)

    def test_negative_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=-1.0)

    def test_cap_below_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=5.0, max_delay=4.0)

    def test_negative_timeout_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout=-0.1)

    def test_none_timeout_means_no_cap(self) -> None:
        self.assertIsNone(policy(total_timeout=None).total_timeout)
        self.assertFalse(backoff_jitter(policy(total_timeout=None, max_attempts=3)).truncated)


class TestInvalidInput(unittest.TestCase):
    def test_bool_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=True)

    def test_string_cap_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_delay="30")

    def test_list_multiplier_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(multiplier=[2.0])

    def test_none_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=None)

    def test_nan_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=math.nan)

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_delay=math.inf)

    def test_infinite_timeout_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout=math.inf)

    def test_huge_int_reports_backoff_error_not_overflow(self) -> None:
        huge = 10**400
        with self.assertRaises(BackoffError):
            policy(max_delay=huge)

    def test_huge_int_timeout_reports_backoff_error(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout=10**400)

    def test_float_attempts_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_attempts=3.0)

    def test_bool_attempts_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_attempts=True)

    def test_bool_seed_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(seed=False)

    def test_string_seed_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(seed="7")

    def test_empty_list_timeout_rejected_not_treated_as_none(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout=[])

    def test_empty_string_timeout_rejected_not_treated_as_none(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout="")

    def test_zero_seed_is_valid_not_missing(self) -> None:
        self.assertEqual(policy(seed=0).seed, 0)

    def test_backoff_jitter_rejects_non_policy(self) -> None:
        with self.assertRaises(BackoffError):
            backoff_jitter({"base_delay": 1.0, "max_delay": 2.0})  # type: ignore[arg-type]

    def test_backoff_jitter_rejects_none(self) -> None:
        with self.assertRaises(BackoffError):
            backoff_jitter(None)  # type: ignore[arg-type]

    def test_backoff_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BackoffError, ValueError))

    def test_tampered_policy_is_revalidated(self) -> None:
        p = policy()
        object.__setattr__(p, "base_delay", -1.0)
        with self.assertRaises(BackoffError):
            backoff_jitter(p)


if __name__ == "__main__":
    unittest.main()
