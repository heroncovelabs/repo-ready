import random
import unittest

from repo_ready.d28c_backoff_jitter_072 import (
    BackoffDelay,
    BackoffError,
    BackoffPolicy,
    BackoffSchedule,
    compute_schedule,
    decorrelated_step,
)

HUGE_INT = 10**400


class TestBackoffPolicy(unittest.TestCase):
    def test_valid_policy_is_stored(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=10, max_attempts=3, total_timeout=20)
        self.assertEqual(policy.base_delay, 1.0)
        self.assertEqual(policy.max_delay, 10.0)
        self.assertEqual(policy.total_timeout, 20.0)

    def test_timeout_defaults_to_none(self) -> None:
        self.assertIsNone(BackoffPolicy(base_delay=0.5, max_delay=2, max_attempts=1).total_timeout)

    def test_base_must_be_positive(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=0, max_delay=1, max_attempts=1)

    def test_negative_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=-1, max_delay=1, max_attempts=1)

    def test_max_below_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=2, max_delay=1, max_attempts=1)

    def test_max_equal_base_allowed(self) -> None:
        policy = BackoffPolicy(base_delay=2, max_delay=2, max_attempts=1)
        self.assertEqual(policy.max_delay, 2.0)

    def test_zero_attempts_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1, max_delay=2, max_attempts=0)

    def test_zero_timeout_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1, max_delay=2, max_attempts=1, total_timeout=0)

    def test_negative_timeout_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1, max_delay=2, max_attempts=1, total_timeout=-1)

    def test_nan_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=float("nan"), max_delay=2, max_attempts=1)

    def test_infinite_max_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1, max_delay=float("inf"), max_attempts=1)

    def test_infinite_timeout_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1, max_delay=2, max_attempts=1, total_timeout=float("inf"))

    def test_huge_int_base_rejected_as_backoff_error(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=HUGE_INT, max_delay=HUGE_INT, max_attempts=1)

    def test_huge_int_attempts_accepted_as_int(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=2, max_attempts=HUGE_INT)
        self.assertEqual(policy.max_attempts, HUGE_INT)

    def test_bool_base_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay=True, max_delay=2, max_attempts=1)

    def test_bool_attempts_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay=1, max_delay=2, max_attempts=True)

    def test_float_attempts_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay=1, max_delay=2, max_attempts=2.0)

    def test_string_base_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay="1", max_delay=2, max_attempts=1)

    def test_list_timeout_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay=1, max_delay=2, max_attempts=1, total_timeout=[1])

    def test_policy_is_frozen(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=2, max_attempts=1)
        with self.assertRaises(AttributeError):
            policy.base_delay = 5  # type: ignore[misc]


class TestBackoffDelayRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = BackoffDelay(attempt=1, delay=1, elapsed=1)
        self.assertEqual((record.attempt, record.delay, record.elapsed), (1, 1.0, 1.0))

    def test_attempt_zero_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffDelay(attempt=0, delay=1, elapsed=1)

    def test_bool_attempt_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BackoffDelay(attempt=True, delay=1, elapsed=1)

    def test_negative_delay_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffDelay(attempt=1, delay=-1, elapsed=1)

    def test_elapsed_below_delay_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffDelay(attempt=1, delay=2, elapsed=1)

    def test_nan_delay_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffDelay(attempt=1, delay=float("nan"), elapsed=1)

    def test_huge_int_delay_rejected_as_backoff_error(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffDelay(attempt=1, delay=HUGE_INT, elapsed=HUGE_INT)


class TestBackoffSchedule(unittest.TestCase):
    def test_default_is_empty(self) -> None:
        schedule = BackoffSchedule()
        self.assertEqual(len(schedule), 0)
        self.assertEqual(schedule.total, 0.0)
        self.assertEqual(schedule.seconds(), ())

    def test_list_delays_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BackoffSchedule(delays=[])  # type: ignore[arg-type]

    def test_non_record_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BackoffSchedule(delays=(("1", 1, 1),))  # type: ignore[arg-type]

    def test_out_of_order_attempts_rejected(self) -> None:
        first = BackoffDelay(attempt=2, delay=1, elapsed=1)
        with self.assertRaises(BackoffError):
            BackoffSchedule(delays=(first,))

    def test_decreasing_elapsed_rejected(self) -> None:
        a = BackoffDelay(attempt=1, delay=2, elapsed=2)
        b = BackoffDelay(attempt=2, delay=0, elapsed=1)
        with self.assertRaises(BackoffError):
            BackoffSchedule(delays=(a, b))


class TestDecorrelatedStep(unittest.TestCase):
    def test_result_within_bounds(self) -> None:
        rng = random.Random(7)
        for _ in range(200):
            value = decorrelated_step(3.0, 1.0, 10.0, rng)
            self.assertGreaterEqual(value, 1.0)
            self.assertLessEqual(value, 10.0)

    def test_small_previous_returns_base(self) -> None:
        self.assertEqual(decorrelated_step(0.0, 1.0, 10.0, random.Random(1)), 1.0)

    def test_cap_applies(self) -> None:
        self.assertEqual(decorrelated_step(1000.0, 1.0, 5.0, random.Random(1)), 5.0)

    def test_same_seed_same_value(self) -> None:
        a = decorrelated_step(2.0, 1.0, 50.0, random.Random(3))
        b = decorrelated_step(2.0, 1.0, 50.0, random.Random(3))
        self.assertEqual(a, b)

    def test_non_random_rng_rejected(self) -> None:
        with self.assertRaises(TypeError):
            decorrelated_step(1.0, 1.0, 2.0, 42)  # type: ignore[arg-type]

    def test_negative_previous_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            decorrelated_step(-1.0, 1.0, 2.0, random.Random(1))

    def test_zero_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            decorrelated_step(1.0, 0.0, 2.0, random.Random(1))

    def test_max_below_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            decorrelated_step(1.0, 2.0, 1.0, random.Random(1))

    def test_bool_previous_rejected(self) -> None:
        with self.assertRaises(TypeError):
            decorrelated_step(True, 1.0, 2.0, random.Random(1))

    def test_nan_previous_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            decorrelated_step(float("nan"), 1.0, 2.0, random.Random(1))

    def test_huge_int_previous_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            decorrelated_step(HUGE_INT, 1.0, 2.0, random.Random(1))


class TestComputeSchedule(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = BackoffPolicy(base_delay=1.0, max_delay=30.0, max_attempts=6)

    def test_first_delay_is_base(self) -> None:
        schedule = compute_schedule(self.policy, seed=0)
        self.assertEqual(schedule.delays[0].delay, 1.0)
        self.assertEqual(schedule.delays[0].attempt, 1)

    def test_produces_max_attempts_without_timeout(self) -> None:
        self.assertEqual(len(compute_schedule(self.policy, seed=5)), 6)

    def test_same_seed_is_deterministic(self) -> None:
        self.assertEqual(compute_schedule(self.policy, 11), compute_schedule(self.policy, 11))

    def test_different_seeds_differ(self) -> None:
        self.assertNotEqual(
            compute_schedule(self.policy, 1).seconds(), compute_schedule(self.policy, 2).seconds()
        )

    def test_delays_bounded_by_cap_and_base(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=4.0, max_attempts=50)
        for seed in range(20):
            for value in compute_schedule(policy, seed).seconds():
                self.assertGreaterEqual(value, 0.5)
                self.assertLessEqual(value, 4.0)

    def test_elapsed_is_running_sum(self) -> None:
        schedule = compute_schedule(self.policy, seed=3)
        running = 0.0
        for record in schedule.delays:
            running += record.delay
            self.assertAlmostEqual(record.elapsed, running)
        self.assertAlmostEqual(schedule.total, running)

    def test_timeout_caps_total(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=30.0, max_attempts=100, total_timeout=10.0)
        schedule = compute_schedule(policy, seed=9)
        self.assertLessEqual(schedule.total, 10.0 + 1e-9)

    def test_timeout_clips_last_delay(self) -> None:
        policy = BackoffPolicy(base_delay=4.0, max_delay=4.0, max_attempts=10, total_timeout=10.0)
        schedule = compute_schedule(policy, seed=0)
        self.assertEqual(schedule.seconds(), (4.0, 4.0, 2.0))
        self.assertEqual(schedule.total, 10.0)

    def test_timeout_smaller_than_base_clips_first(self) -> None:
        policy = BackoffPolicy(base_delay=5.0, max_delay=5.0, max_attempts=3, total_timeout=2.0)
        schedule = compute_schedule(policy, seed=0)
        self.assertEqual(schedule.seconds(), (2.0,))

    def test_timeout_exactly_on_boundary(self) -> None:
        policy = BackoffPolicy(base_delay=2.0, max_delay=2.0, max_attempts=5, total_timeout=4.0)
        schedule = compute_schedule(policy, seed=0)
        self.assertEqual(schedule.seconds(), (2.0, 2.0))

    def test_single_attempt(self) -> None:
        policy = BackoffPolicy(base_delay=1.5, max_delay=9.0, max_attempts=1)
        schedule = compute_schedule(policy, seed=42)
        self.assertEqual(schedule.seconds(), (1.5,))

    def test_base_equals_max_is_constant(self) -> None:
        policy = BackoffPolicy(base_delay=3.0, max_delay=3.0, max_attempts=4)
        self.assertEqual(compute_schedule(policy, 8).seconds(), (3.0, 3.0, 3.0, 3.0))

    def test_negative_seed_accepted(self) -> None:
        self.assertEqual(len(compute_schedule(self.policy, -7)), 6)

    def test_huge_seed_accepted(self) -> None:
        self.assertEqual(len(compute_schedule(self.policy, HUGE_INT)), 6)

    def test_attempts_are_sequential(self) -> None:
        schedule = compute_schedule(self.policy, seed=2)
        self.assertEqual([r.attempt for r in schedule.delays], [1, 2, 3, 4, 5, 6])

    def test_non_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule({"base_delay": 1}, 0)  # type: ignore[arg-type]

    def test_float_seed_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule(self.policy, 1.5)  # type: ignore[arg-type]

    def test_bool_seed_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule(self.policy, True)  # type: ignore[arg-type]

    def test_none_seed_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule(self.policy, None)  # type: ignore[arg-type]

    def test_string_seed_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule(self.policy, "1")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
