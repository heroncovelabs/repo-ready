import dataclasses
import unittest

from repo_ready.d28c_backoff_jitter_132 import (
    MAX_ATTEMPTS,
    BackoffPolicy,
    BackoffStep,
    backoff_schedule,
)

TOL = 1e-9


def delays(policy: BackoffPolicy) -> list[float]:
    return [step.delay for step in backoff_schedule(policy)]


class TestHappyPath(unittest.TestCase):
    def test_first_delay_is_base_delay(self) -> None:
        steps = backoff_schedule(BackoffPolicy(base_delay=0.5, max_delay=10.0, max_attempts=5, seed=3))
        self.assertEqual(steps[0].delay, 0.5)
        self.assertEqual(steps[0].attempt, 1)

    def test_schedule_has_one_step_per_gap_between_attempts(self) -> None:
        steps = backoff_schedule(BackoffPolicy(base_delay=1.0, max_delay=100.0, max_attempts=6, seed=1))
        self.assertEqual(len(steps), 5)
        self.assertEqual([s.attempt for s in steps], [1, 2, 3, 4, 5])

    def test_same_seed_gives_identical_schedule(self) -> None:
        policy = BackoffPolicy(base_delay=0.1, max_delay=30.0, max_attempts=20, seed=42)
        self.assertEqual(backoff_schedule(policy), backoff_schedule(policy))
        other = BackoffPolicy(base_delay=0.1, max_delay=30.0, max_attempts=20, seed=42)
        self.assertEqual(backoff_schedule(policy), backoff_schedule(other))

    def test_different_seeds_give_different_schedules(self) -> None:
        a = delays(BackoffPolicy(base_delay=0.1, max_delay=30.0, max_attempts=20, seed=1))
        b = delays(BackoffPolicy(base_delay=0.1, max_delay=30.0, max_attempts=20, seed=2))
        self.assertNotEqual(a, b)

    def test_every_delay_within_base_and_max(self) -> None:
        for seed in range(25):
            ds = delays(BackoffPolicy(base_delay=0.2, max_delay=5.0, max_attempts=40, seed=seed))
            for d in ds:
                self.assertGreaterEqual(d, 0.2)
                self.assertLessEqual(d, 5.0)

    def test_each_delay_at_most_triple_the_previous(self) -> None:
        ds = delays(BackoffPolicy(base_delay=0.5, max_delay=1000.0, max_attempts=30, seed=7))
        for prev, cur in zip(ds, ds[1:]):
            self.assertLessEqual(cur, 3 * prev + TOL)

    def test_delays_grow_toward_the_cap(self) -> None:
        ds = delays(BackoffPolicy(base_delay=1.0, max_delay=4.0, max_attempts=60, seed=9))
        self.assertGreater(max(ds), 3.0)
        self.assertLessEqual(max(ds), 4.0)

    def test_elapsed_is_running_sum_of_delays(self) -> None:
        steps = backoff_schedule(BackoffPolicy(base_delay=0.3, max_delay=9.0, max_attempts=12, seed=5))
        total = 0.0
        for step in steps:
            total += step.delay
            self.assertAlmostEqual(step.elapsed, total, places=9)

    def test_steps_are_backoff_step_records(self) -> None:
        steps = backoff_schedule(BackoffPolicy(base_delay=1.0, max_delay=2.0, max_attempts=3))
        self.assertTrue(all(isinstance(s, BackoffStep) for s in steps))
        self.assertIsInstance(steps, tuple)

    def test_schedule_without_timeout_is_full_length(self) -> None:
        steps = backoff_schedule(BackoffPolicy(base_delay=1.0, max_delay=2.0, max_attempts=8, seed=0))
        self.assertEqual(len(steps), 7)

    def test_int_arguments_are_accepted_and_normalised(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=4, max_attempts=3, total_timeout=10, seed=-5)
        self.assertIsInstance(policy.base_delay, float)
        self.assertIsInstance(policy.max_delay, float)
        self.assertIsInstance(policy.total_timeout, float)
        self.assertEqual(policy.seed, -5)
        self.assertEqual(policy, BackoffPolicy(base_delay=1.0, max_delay=4.0, max_attempts=3, total_timeout=10.0, seed=-5))

    def test_policy_is_frozen(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=2.0, max_attempts=2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.seed = 1  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_single_attempt_has_no_delays(self) -> None:
        self.assertEqual(backoff_schedule(BackoffPolicy(base_delay=1.0, max_delay=2.0, max_attempts=1)), ())

    def test_two_attempts_have_one_delay(self) -> None:
        self.assertEqual(len(backoff_schedule(BackoffPolicy(base_delay=1.0, max_delay=2.0, max_attempts=2))), 1)

    def test_base_equal_to_max_gives_constant_delays(self) -> None:
        ds = delays(BackoffPolicy(base_delay=2.5, max_delay=2.5, max_attempts=6, seed=11))
        self.assertEqual(ds, [2.5] * 5)

    def test_max_attempts_at_upper_bound_is_accepted(self) -> None:
        policy = BackoffPolicy(base_delay=0.001, max_delay=0.002, max_attempts=MAX_ATTEMPTS)
        self.assertEqual(len(backoff_schedule(policy)), MAX_ATTEMPTS - 1)

    def test_timeout_smaller_than_base_clips_first_delay(self) -> None:
        steps = backoff_schedule(BackoffPolicy(base_delay=5.0, max_delay=10.0, max_attempts=4, total_timeout=2.0))
        self.assertEqual(len(steps), 1)
        self.assertAlmostEqual(steps[0].delay, 2.0, places=9)
        self.assertAlmostEqual(steps[0].elapsed, 2.0, places=9)

    def test_timeout_equal_to_base_allows_exactly_one_delay(self) -> None:
        steps = backoff_schedule(BackoffPolicy(base_delay=1.0, max_delay=8.0, max_attempts=5, total_timeout=1.0))
        self.assertEqual([s.delay for s in steps], [1.0])

    def test_timeout_caps_total_of_delays(self) -> None:
        for seed in range(20):
            policy = BackoffPolicy(base_delay=0.5, max_delay=20.0, max_attempts=50, total_timeout=30.0, seed=seed)
            ds = delays(policy)
            self.assertLessEqual(sum(ds), 30.0 + TOL)
            self.assertGreater(sum(ds), 0.0)

    def test_timeout_clips_last_delay_to_remaining_budget(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1000.0, max_attempts=100, total_timeout=50.0, seed=4)
        steps = backoff_schedule(policy)
        self.assertAlmostEqual(steps[-1].elapsed, 50.0, places=9)
        self.assertLessEqual(steps[-1].delay, max(s.delay for s in steps[:-1]) * 3 + TOL)

    def test_timeout_larger_than_full_schedule_changes_nothing(self) -> None:
        unlimited = BackoffPolicy(base_delay=0.5, max_delay=3.0, max_attempts=6, seed=2)
        capped = BackoffPolicy(base_delay=0.5, max_delay=3.0, max_attempts=6, total_timeout=1e6, seed=2)
        self.assertEqual(delays(unlimited), delays(capped))

    def test_huge_max_delay_does_not_overflow(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1e308, max_attempts=10, seed=1)
        ds = delays(policy)
        self.assertEqual(len(ds), 9)
        for d in ds:
            self.assertTrue(1.0 <= d <= 1e308)

    def test_large_int_within_float_range_is_accepted(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=10**300, max_attempts=2)
        self.assertEqual(policy.max_delay, 1e300)


class TestInvalidInput(unittest.TestCase):
    def ok(self, **overrides: object) -> dict:
        kwargs: dict = {"base_delay": 1.0, "max_delay": 4.0, "max_attempts": 3, "total_timeout": None, "seed": 0}
        kwargs.update(overrides)
        return kwargs

    def test_base_delay_wrong_type_raises_type_error(self) -> None:
        for bad in ("1", None, [1.0], {"a": 1}, True):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                BackoffPolicy(**self.ok(base_delay=bad))

    def test_max_delay_wrong_type_raises_type_error(self) -> None:
        for bad in ("4", None, [4.0], False):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                BackoffPolicy(**self.ok(max_delay=bad))

    def test_total_timeout_wrong_type_raises_type_error(self) -> None:
        for bad in ("10", [10], True, 0j):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                BackoffPolicy(**self.ok(total_timeout=bad))

    def test_non_finite_floats_raise_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    BackoffPolicy(**self.ok(base_delay=bad))
                with self.assertRaises(ValueError):
                    BackoffPolicy(**self.ok(max_delay=bad))
                with self.assertRaises(ValueError):
                    BackoffPolicy(**self.ok(total_timeout=bad))

    def test_int_too_large_for_float_raises_value_error_not_overflow(self) -> None:
        huge = 10**400
        for name in ("base_delay", "max_delay", "total_timeout"):
            with self.subTest(field=name), self.assertRaises(ValueError):
                BackoffPolicy(**self.ok(**{name: huge}))

    def test_base_delay_must_be_positive(self) -> None:
        for bad in (0, 0.0, -1.0):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                BackoffPolicy(**self.ok(base_delay=bad))

    def test_max_delay_must_not_be_below_base_delay(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(**self.ok(base_delay=2.0, max_delay=1.0))

    def test_total_timeout_must_be_positive(self) -> None:
        for bad in (0, 0.0, -3.0):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                BackoffPolicy(**self.ok(total_timeout=bad))

    def test_max_attempts_wrong_type_raises_type_error(self) -> None:
        for bad in (3.0, "3", None, True):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                BackoffPolicy(**self.ok(max_attempts=bad))

    def test_max_attempts_out_of_range_raises_value_error(self) -> None:
        for bad in (0, -1, MAX_ATTEMPTS + 1, 10**400):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                BackoffPolicy(**self.ok(max_attempts=bad))

    def test_seed_wrong_type_raises_type_error(self) -> None:
        for bad in (1.0, "1", None, True):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                BackoffPolicy(**self.ok(seed=bad))

    def test_schedule_rejects_non_policy_argument(self) -> None:
        for bad in (None, {"base_delay": 1.0}, ("a",), 3):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                backoff_schedule(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
