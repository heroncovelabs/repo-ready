import math
import unittest

from repo_ready.d28c_backoff_jitter_222 import (
    BackoffPolicy,
    BackoffSchedule,
    compute_backoff_schedule,
    compute_backoff_schedules,
)


def policy(**overrides: object) -> BackoffPolicy:
    values: dict[str, object] = {"base_s": 1.0, "cap_s": 10.0, "max_attempts": 6}
    values.update(overrides)
    return BackoffPolicy(**values)  # type: ignore[arg-type]


class TestPolicyHappyPath(unittest.TestCase):
    def test_policy_stores_normalised_floats(self) -> None:
        p = BackoffPolicy(base_s=1, cap_s=4, max_attempts=3, total_timeout_s=5)
        self.assertEqual(p.base_s, 1.0)
        self.assertEqual(p.cap_s, 4.0)
        self.assertEqual(p.total_timeout_s, 5.0)
        self.assertIsInstance(p.total_timeout_s, float)

    def test_equal_policies_compare_equal(self) -> None:
        self.assertEqual(BackoffPolicy(1, 4, 3), BackoffPolicy(1.0, 4.0, 3, None))

    def test_base_equal_to_cap_is_allowed(self) -> None:
        p = BackoffPolicy(base_s=2.0, cap_s=2.0, max_attempts=2)
        self.assertEqual(compute_backoff_schedule(p, 0).delays, (2.0,))

    def test_single_attempt_has_no_delays(self) -> None:
        s = compute_backoff_schedule(policy(max_attempts=1), 7)
        self.assertEqual(s.delays, ())
        self.assertEqual(s.total_s, 0.0)
        self.assertFalse(s.truncated)


class TestPolicyValidation(unittest.TestCase):
    def test_base_must_be_number_not_string(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_s="1", cap_s=2.0, max_attempts=2)  # type: ignore[arg-type]

    def test_base_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_s=True, cap_s=2.0, max_attempts=2)  # type: ignore[arg-type]

    def test_base_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_s=None, cap_s=2.0, max_attempts=2)  # type: ignore[arg-type]

    def test_base_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=0, cap_s=2.0, max_attempts=2)

    def test_base_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=-1.0, cap_s=2.0, max_attempts=2)

    def test_base_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=math.nan, cap_s=2.0, max_attempts=2)

    def test_base_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=math.inf, cap_s=math.inf, max_attempts=2)

    def test_base_rejects_huge_int_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=10**400, cap_s=10**400, max_attempts=2)

    def test_cap_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_s=1.0, cap_s=False, max_attempts=2)  # type: ignore[arg-type]

    def test_cap_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=0.5, cap_s=0, max_attempts=2)

    def test_cap_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=1.0, cap_s=math.nan, max_attempts=2)

    def test_cap_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=1.0, cap_s=math.inf, max_attempts=2)

    def test_cap_below_base_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=5.0, cap_s=4.0, max_attempts=2)

    def test_max_attempts_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=1.0, cap_s=2.0, max_attempts=0)

    def test_max_attempts_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=1.0, cap_s=2.0, max_attempts=-3)

    def test_max_attempts_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_s=1.0, cap_s=2.0, max_attempts=2.0)  # type: ignore[arg-type]

    def test_max_attempts_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_s=1.0, cap_s=2.0, max_attempts=True)  # type: ignore[arg-type]

    def test_total_timeout_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=1.0, cap_s=2.0, max_attempts=2, total_timeout_s=0)

    def test_total_timeout_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            BackoffPolicy(base_s=1.0, cap_s=2.0, max_attempts=2, total_timeout_s=math.nan)

    def test_total_timeout_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_s=1.0, cap_s=2.0, max_attempts=2, total_timeout_s="9")  # type: ignore[arg-type]

    def test_total_timeout_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_s=1.0, cap_s=2.0, max_attempts=2, total_timeout_s=True)  # type: ignore[arg-type]

    def test_total_timeout_rejects_empty_list(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_s=1.0, cap_s=2.0, max_attempts=2, total_timeout_s=[])  # type: ignore[arg-type]


class TestScheduleHappyPath(unittest.TestCase):
    def test_returns_schedule_dataclass(self) -> None:
        s = compute_backoff_schedule(policy(), 1)
        self.assertIsInstance(s, BackoffSchedule)
        self.assertIsInstance(s.delays, tuple)
        self.assertEqual(s.seed, 1)

    def test_count_is_attempts_minus_one(self) -> None:
        self.assertEqual(len(compute_backoff_schedule(policy(max_attempts=5), 3).delays), 4)

    def test_same_seed_gives_identical_schedule(self) -> None:
        a = compute_backoff_schedule(policy(), 42)
        b = compute_backoff_schedule(policy(), 42)
        self.assertEqual(a, b)

    def test_different_seeds_give_different_schedules(self) -> None:
        a = compute_backoff_schedule(policy(), 1)
        b = compute_backoff_schedule(policy(), 2)
        self.assertNotEqual(a.delays, b.delays)

    def test_first_delay_within_base_and_triple_base(self) -> None:
        p = policy(base_s=1.0, cap_s=100.0)
        for seed in range(50):
            first = compute_backoff_schedule(p, seed).delays[0]
            self.assertGreaterEqual(first, 1.0)
            self.assertLessEqual(first, 3.0)

    def test_each_delay_within_base_and_cap(self) -> None:
        p = policy(base_s=0.5, cap_s=4.0, max_attempts=12)
        for seed in range(30):
            for d in compute_backoff_schedule(p, seed).delays:
                self.assertGreaterEqual(d, 0.5)
                self.assertLessEqual(d, 4.0)

    def test_cap_is_respected_when_growth_would_exceed_it(self) -> None:
        p = policy(base_s=1.0, cap_s=2.0, max_attempts=30)
        delays = compute_backoff_schedule(p, 5).delays
        self.assertTrue(all(d <= 2.0 for d in delays))
        self.assertIn(2.0, delays)

    def test_base_equal_cap_gives_constant_delays(self) -> None:
        p = BackoffPolicy(base_s=3.0, cap_s=3.0, max_attempts=4)
        self.assertEqual(compute_backoff_schedule(p, 9).delays, (3.0, 3.0, 3.0))

    def test_no_timeout_means_no_truncation(self) -> None:
        s = compute_backoff_schedule(policy(max_attempts=10), 2)
        self.assertFalse(s.truncated)
        self.assertEqual(len(s.delays), 9)

    def test_total_s_equals_sum_of_delays(self) -> None:
        s = compute_backoff_schedule(policy(), 11)
        self.assertAlmostEqual(s.total_s, sum(s.delays))

    def test_delays_are_floats(self) -> None:
        s = compute_backoff_schedule(policy(), 4)
        self.assertTrue(all(isinstance(d, float) for d in s.delays))

    def test_negative_and_large_seeds_are_accepted(self) -> None:
        a = compute_backoff_schedule(policy(), -17)
        b = compute_backoff_schedule(policy(), 10**30)
        self.assertEqual(len(a.delays), 5)
        self.assertEqual(len(b.delays), 5)


class TestTimeoutCap(unittest.TestCase):
    def test_total_never_exceeds_budget(self) -> None:
        p = policy(base_s=1.0, cap_s=8.0, max_attempts=50, total_timeout_s=20.0)
        for seed in range(40):
            s = compute_backoff_schedule(p, seed)
            self.assertLessEqual(s.total_s, 20.0 + 1e-9)

    def test_budget_large_enough_is_not_truncated(self) -> None:
        unbounded = compute_backoff_schedule(policy(), 8)
        bounded = compute_backoff_schedule(
            policy(total_timeout_s=unbounded.total_s + 1.0), 8
        )
        self.assertEqual(bounded.delays, unbounded.delays)
        self.assertFalse(bounded.truncated)

    def test_budget_clamps_last_delay_and_marks_truncated(self) -> None:
        unbounded = compute_backoff_schedule(policy(max_attempts=6), 3)
        budget = unbounded.delays[0] + unbounded.delays[1] / 2
        s = compute_backoff_schedule(policy(max_attempts=6, total_timeout_s=budget), 3)
        self.assertEqual(len(s.delays), 2)
        self.assertEqual(s.delays[0], unbounded.delays[0])
        self.assertAlmostEqual(s.delays[1], unbounded.delays[1] / 2)
        self.assertTrue(s.truncated)
        self.assertAlmostEqual(s.total_s, budget)

    def test_tiny_budget_gives_single_clamped_delay(self) -> None:
        s = compute_backoff_schedule(policy(base_s=1.0, cap_s=2.0, total_timeout_s=0.25), 0)
        self.assertEqual(s.delays, (0.25,))
        self.assertTrue(s.truncated)

    def test_budget_exactly_equal_to_first_delay(self) -> None:
        unbounded = compute_backoff_schedule(policy(), 6)
        s = compute_backoff_schedule(policy(total_timeout_s=unbounded.delays[0]), 6)
        self.assertEqual(s.delays, (unbounded.delays[0],))
        self.assertTrue(s.truncated)

    def test_truncated_schedule_is_prefix_plus_clamp(self) -> None:
        unbounded = compute_backoff_schedule(policy(max_attempts=10), 12)
        s = compute_backoff_schedule(policy(max_attempts=10, total_timeout_s=5.0), 12)
        self.assertEqual(s.delays[:-1], unbounded.delays[: len(s.delays) - 1])


class TestBatchSchedules(unittest.TestCase):
    def test_empty_seeds_gives_empty_tuple(self) -> None:
        self.assertEqual(compute_backoff_schedules(policy(), []), ())

    def test_empty_generator_gives_empty_tuple(self) -> None:
        self.assertEqual(compute_backoff_schedules(policy(), iter(())), ())

    def test_output_follows_input_order(self) -> None:
        result = compute_backoff_schedules(policy(), [9, 2, 5])
        self.assertEqual([s.seed for s in result], [9, 2, 5])

    def test_duplicate_seeds_are_kept_and_identical(self) -> None:
        result = compute_backoff_schedules(policy(), [4, 4])
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], result[1])

    def test_batch_matches_single_computation(self) -> None:
        p = policy(total_timeout_s=7.0)
        batch = compute_backoff_schedules(p, (1, 2))
        self.assertEqual(batch[0], compute_backoff_schedule(p, 1))
        self.assertEqual(batch[1], compute_backoff_schedule(p, 2))

    def test_batch_rejects_string_seeds(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedules(policy(), "123")  # type: ignore[arg-type]

    def test_batch_rejects_bytes_seeds(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedules(policy(), b"12")  # type: ignore[arg-type]

    def test_batch_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedules(policy(), 5)  # type: ignore[arg-type]

    def test_batch_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedules(policy(), None)  # type: ignore[arg-type]

    def test_batch_rejects_bad_seed_record(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedules(policy(), [1, [2]])  # type: ignore[list-item]

    def test_batch_rejects_bool_seed_record(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedules(policy(), [1, True])  # type: ignore[list-item]

    def test_batch_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedules({"base_s": 1}, [1])  # type: ignore[arg-type]


class TestScheduleArgumentErrors(unittest.TestCase):
    def test_schedule_rejects_non_policy_mapping(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedule({"base_s": 1.0}, 1)  # type: ignore[arg-type]

    def test_schedule_rejects_none_policy(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedule(None, 1)  # type: ignore[arg-type]

    def test_schedule_rejects_float_seed(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedule(policy(), 1.0)  # type: ignore[arg-type]

    def test_schedule_rejects_string_seed(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedule(policy(), "1")  # type: ignore[arg-type]

    def test_schedule_rejects_bool_seed(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedule(policy(), False)  # type: ignore[arg-type]

    def test_schedule_rejects_none_seed(self) -> None:
        with self.assertRaises(TypeError):
            compute_backoff_schedule(policy(), None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
