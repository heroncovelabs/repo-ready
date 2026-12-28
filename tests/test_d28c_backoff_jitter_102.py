import dataclasses
import math
import random
import unittest
from fractions import Fraction

from repo_ready.d28c_backoff_jitter_102 import (
    BackoffError,
    BackoffPolicy,
    BackoffSchedule,
    compute_backoff_schedule,
)


def policy(**overrides: object) -> BackoffPolicy:
    fields: dict[str, object] = {
        "base_delay": 1.0,
        "max_delay": 60.0,
        "max_attempts": 5,
        "seed": 7,
        "total_timeout": None,
    }
    fields.update(overrides)
    return BackoffPolicy(**fields)  # type: ignore[arg-type]


class TestHappyPath(unittest.TestCase):
    def test_returns_schedule_with_requested_length(self) -> None:
        schedule = compute_backoff_schedule(policy(max_attempts=4))
        self.assertIsInstance(schedule, BackoffSchedule)
        self.assertEqual(len(schedule.delays), 4)
        self.assertFalse(schedule.truncated)

    def test_same_policy_gives_identical_schedule(self) -> None:
        first = compute_backoff_schedule(policy(seed=123))
        second = compute_backoff_schedule(policy(seed=123))
        self.assertEqual(first, second)

    def test_different_seeds_give_different_schedules(self) -> None:
        first = compute_backoff_schedule(policy(seed=1, max_attempts=8))
        second = compute_backoff_schedule(policy(seed=2, max_attempts=8))
        self.assertNotEqual(first.delays, second.delays)

    def test_delays_stay_within_decorrelated_bounds(self) -> None:
        base, cap = 0.5, 10.0
        schedule = compute_backoff_schedule(
            policy(base_delay=base, max_delay=cap, max_attempts=50, seed=99)
        )
        previous = base
        for delay in schedule.delays:
            self.assertGreaterEqual(delay, base)
            self.assertLessEqual(delay, min(cap, 3.0 * previous))
            previous = delay

    def test_first_delay_is_between_base_and_three_base(self) -> None:
        for seed in range(50):
            schedule = compute_backoff_schedule(policy(base_delay=2.0, max_delay=100.0, seed=seed))
            self.assertGreaterEqual(schedule.delays[0], 2.0)
            self.assertLessEqual(schedule.delays[0], 6.0)

    def test_total_delay_is_sum_of_delays_without_budget(self) -> None:
        schedule = compute_backoff_schedule(policy(max_attempts=6))
        self.assertAlmostEqual(schedule.total_delay, math.fsum(schedule.delays), places=9)

    def test_matches_reference_draws_from_seeded_random(self) -> None:
        rng = random.Random(42)
        previous = 1.0
        expected = []
        for _ in range(3):
            upper = min(20.0, 3.0 * previous)
            value = min(upper, 1.0 + (upper - 1.0) * rng.random())
            expected.append(value)
            previous = value
        schedule = compute_backoff_schedule(
            policy(base_delay=1.0, max_delay=20.0, max_attempts=3, seed=42)
        )
        self.assertEqual(schedule.delays, tuple(expected))

    def test_policy_normalises_numeric_fields_to_float(self) -> None:
        built = BackoffPolicy(base_delay=1, max_delay=4, max_attempts=2, seed=0, total_timeout=3)
        self.assertIsInstance(built.base_delay, float)
        self.assertIsInstance(built.max_delay, float)
        self.assertIsInstance(built.total_timeout, float)

    def test_policy_is_frozen(self) -> None:
        built = policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            built.seed = 1  # type: ignore[misc]


class TestBoundaryValues(unittest.TestCase):
    def test_zero_attempts_gives_empty_schedule(self) -> None:
        schedule = compute_backoff_schedule(policy(max_attempts=0))
        self.assertEqual(schedule.delays, ())
        self.assertEqual(schedule.total_delay, 0.0)
        self.assertFalse(schedule.truncated)

    def test_max_equal_to_base_yields_constant_delays(self) -> None:
        schedule = compute_backoff_schedule(
            policy(base_delay=3.0, max_delay=3.0, max_attempts=5)
        )
        self.assertEqual(schedule.delays, (3.0,) * 5)

    def test_cap_is_never_exceeded(self) -> None:
        schedule = compute_backoff_schedule(
            policy(base_delay=1.0, max_delay=2.0, max_attempts=100, seed=5)
        )
        self.assertTrue(all(1.0 <= d <= 2.0 for d in schedule.delays))

    def test_zero_timeout_gives_empty_truncated_schedule(self) -> None:
        schedule = compute_backoff_schedule(policy(total_timeout=0))
        self.assertEqual(schedule.delays, ())
        self.assertEqual(schedule.total_delay, 0.0)
        self.assertTrue(schedule.truncated)

    def test_zero_timeout_with_zero_attempts_is_not_truncated(self) -> None:
        schedule = compute_backoff_schedule(policy(max_attempts=0, total_timeout=0))
        self.assertFalse(schedule.truncated)

    def test_huge_int_seed_is_accepted(self) -> None:
        schedule = compute_backoff_schedule(policy(seed=10**30, max_attempts=2))
        self.assertEqual(len(schedule.delays), 2)

    def test_negative_seed_is_accepted(self) -> None:
        schedule = compute_backoff_schedule(policy(seed=-3, max_attempts=2))
        self.assertEqual(len(schedule.delays), 2)

    def test_large_float_cap_keeps_delays_finite(self) -> None:
        cap = 1.7e308
        schedule = compute_backoff_schedule(
            policy(base_delay=1e307, max_delay=cap, max_attempts=1, seed=1)
        )
        self.assertTrue(all(math.isfinite(d) and d <= cap for d in schedule.delays))

    def test_total_too_large_for_float_raises_backoff_error(self) -> None:
        with self.assertRaises(BackoffError):
            compute_backoff_schedule(
                policy(base_delay=1e307, max_delay=1.7e308, max_attempts=10, seed=1)
            )


class TestTimeoutBudget(unittest.TestCase):
    def test_budget_is_never_exceeded_exactly(self) -> None:
        for seed in range(30):
            schedule = compute_backoff_schedule(
                policy(base_delay=0.1, max_delay=5.0, max_attempts=50, seed=seed, total_timeout=7.3)
            )
            exact = sum(Fraction(d) for d in schedule.delays)
            self.assertLessEqual(exact, Fraction(7.3))

    def test_truncates_schedule_when_budget_runs_out(self) -> None:
        schedule = compute_backoff_schedule(
            policy(base_delay=1.0, max_delay=1000.0, max_attempts=50, seed=3, total_timeout=20.0)
        )
        self.assertTrue(schedule.truncated)
        self.assertLess(len(schedule.delays), 50)
        self.assertLessEqual(schedule.total_delay, 20.0)

    def test_last_delay_is_shortened_to_fit_budget(self) -> None:
        unlimited = compute_backoff_schedule(
            policy(base_delay=1.0, max_delay=1000.0, max_attempts=50, seed=3)
        )
        budget = unlimited.delays[0] + unlimited.delays[1] / 2
        capped = compute_backoff_schedule(
            policy(base_delay=1.0, max_delay=1000.0, max_attempts=50, seed=3, total_timeout=budget)
        )
        self.assertEqual(capped.delays[0], unlimited.delays[0])
        self.assertEqual(len(capped.delays), 2)
        self.assertAlmostEqual(capped.delays[1], unlimited.delays[1] / 2, places=9)
        self.assertTrue(capped.truncated)

    def test_budget_larger_than_total_is_not_truncated(self) -> None:
        unlimited = compute_backoff_schedule(policy(max_attempts=4, seed=11))
        capped = compute_backoff_schedule(
            policy(max_attempts=4, seed=11, total_timeout=unlimited.total_delay + 1000)
        )
        self.assertEqual(capped.delays, unlimited.delays)
        self.assertFalse(capped.truncated)

    def test_budget_exactly_consumed_by_last_attempt_is_not_truncated(self) -> None:
        unlimited = compute_backoff_schedule(policy(max_attempts=3, seed=4))
        exact = sum(Fraction(d) for d in unlimited.delays)
        capped = compute_backoff_schedule(
            policy(max_attempts=3, seed=4, total_timeout=float(exact))
        )
        self.assertEqual(capped.delays, unlimited.delays)
        self.assertFalse(capped.truncated)

    def test_budget_consumed_before_max_attempts_is_truncated(self) -> None:
        unlimited = compute_backoff_schedule(policy(max_attempts=5, seed=4))
        budget = unlimited.delays[0] + unlimited.delays[1]
        capped = compute_backoff_schedule(
            policy(max_attempts=5, seed=4, total_timeout=budget)
        )
        self.assertEqual(capped.delays[:2], unlimited.delays[:2])
        self.assertLessEqual(sum(Fraction(d) for d in capped.delays), Fraction(budget))
        self.assertTrue(capped.truncated)

    def test_schedule_is_prefix_of_unbudgeted_schedule(self) -> None:
        unlimited = compute_backoff_schedule(policy(max_attempts=10, seed=8))
        capped = compute_backoff_schedule(
            policy(max_attempts=10, seed=8, total_timeout=unlimited.total_delay / 3)
        )
        self.assertEqual(capped.delays[:-1], unlimited.delays[: len(capped.delays) - 1])
        self.assertLessEqual(capped.delays[-1], unlimited.delays[len(capped.delays) - 1])
        self.assertTrue(capped.truncated)


class TestInvalidPolicy(unittest.TestCase):
    def assertBackoffError(self, **overrides: object) -> None:
        with self.assertRaises(BackoffError):
            policy(**overrides)

    def assertTypeErrorFor(self, **overrides: object) -> None:
        with self.assertRaises(TypeError):
            policy(**overrides)

    def test_zero_base_delay_rejected(self) -> None:
        self.assertBackoffError(base_delay=0)

    def test_negative_base_delay_rejected(self) -> None:
        self.assertBackoffError(base_delay=-1.0)

    def test_max_below_base_rejected(self) -> None:
        self.assertBackoffError(base_delay=2.0, max_delay=1.0)

    def test_negative_attempts_rejected(self) -> None:
        self.assertBackoffError(max_attempts=-1)

    def test_negative_timeout_rejected(self) -> None:
        self.assertBackoffError(total_timeout=-0.5)

    def test_nan_base_delay_rejected(self) -> None:
        self.assertBackoffError(base_delay=float("nan"))

    def test_infinite_max_delay_rejected(self) -> None:
        self.assertBackoffError(max_delay=float("inf"))

    def test_nan_timeout_rejected(self) -> None:
        self.assertBackoffError(total_timeout=float("nan"))

    def test_infinite_timeout_rejected(self) -> None:
        self.assertBackoffError(total_timeout=math.inf)

    def test_huge_int_base_delay_rejected_with_backoff_error(self) -> None:
        self.assertBackoffError(base_delay=10**400)

    def test_huge_int_timeout_rejected_with_backoff_error(self) -> None:
        self.assertBackoffError(total_timeout=10**400)

    def test_string_base_delay_rejected(self) -> None:
        self.assertTypeErrorFor(base_delay="1.0")

    def test_none_base_delay_rejected(self) -> None:
        self.assertTypeErrorFor(base_delay=None)

    def test_bool_base_delay_rejected(self) -> None:
        self.assertTypeErrorFor(base_delay=True)

    def test_list_max_delay_rejected(self) -> None:
        self.assertTypeErrorFor(max_delay=[60.0])

    def test_float_attempts_rejected(self) -> None:
        self.assertTypeErrorFor(max_attempts=3.0)

    def test_bool_attempts_rejected(self) -> None:
        self.assertTypeErrorFor(max_attempts=True)

    def test_string_seed_rejected(self) -> None:
        self.assertTypeErrorFor(seed="7")

    def test_float_seed_rejected(self) -> None:
        self.assertTypeErrorFor(seed=7.0)

    def test_bool_timeout_rejected(self) -> None:
        self.assertTypeErrorFor(total_timeout=False)

    def test_empty_string_timeout_rejected(self) -> None:
        self.assertTypeErrorFor(total_timeout="")

    def test_zero_timeout_is_not_treated_as_missing(self) -> None:
        schedule = compute_backoff_schedule(policy(total_timeout=0))
        self.assertEqual(schedule.delays, ())

    def test_compute_rejects_non_policy_argument(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedule({"base_delay": 1.0})  # type: ignore[arg-type]

    def test_compute_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedule(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
