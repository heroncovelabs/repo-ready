import dataclasses
import unittest

from repo_ready.d28c_backoff_jitter_112 import (
    MAX_ATTEMPTS_LIMIT,
    BackoffDelay,
    BackoffError,
    BackoffPolicy,
    compute_schedule,
    policy_from_mapping,
)


def delays(policy: BackoffPolicy) -> list[float]:
    return [d.delay for d in compute_schedule(policy)]


class TestHappyPath(unittest.TestCase):
    def test_schedule_has_one_delay_per_retry(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=10.0, max_attempts=4, seed=1)
        schedule = compute_schedule(policy)
        self.assertEqual([d.retry for d in schedule], [1, 2, 3])

    def test_same_seed_is_deterministic(self) -> None:
        policy = BackoffPolicy(base_delay=0.1, max_delay=30.0, max_attempts=8, seed=42)
        self.assertEqual(compute_schedule(policy), compute_schedule(policy))
        self.assertEqual(delays(policy), delays(dataclasses.replace(policy)))

    def test_different_seeds_produce_different_schedules(self) -> None:
        a = BackoffPolicy(base_delay=0.1, max_delay=30.0, max_attempts=8, seed=1)
        b = BackoffPolicy(base_delay=0.1, max_delay=30.0, max_attempts=8, seed=2)
        self.assertNotEqual(delays(a), delays(b))

    def test_cumulative_is_running_sum(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=8.0, max_attempts=6, seed=7)
        running = 0.0
        for item in compute_schedule(policy):
            running = running + item.delay
            self.assertAlmostEqual(item.cumulative, running, places=9)

    def test_result_is_tuple_of_backoff_delay(self) -> None:
        schedule = compute_schedule(BackoffPolicy(base_delay=1.0, max_delay=2.0))
        self.assertIsInstance(schedule, tuple)
        self.assertTrue(all(isinstance(item, BackoffDelay) for item in schedule))

    def test_mapping_loader_builds_equivalent_policy(self) -> None:
        record = {"base_delay": 0.25, "max_delay": 5, "max_attempts": 3, "seed": 9}
        expected = BackoffPolicy(base_delay=0.25, max_delay=5, max_attempts=3, seed=9)
        self.assertEqual(policy_from_mapping(record), expected)


class TestBounds(unittest.TestCase):
    def test_every_delay_within_base_and_max(self) -> None:
        policy = BackoffPolicy(base_delay=0.2, max_delay=3.0, multiplier=4.0, max_attempts=50, seed=11)
        for value in delays(policy):
            self.assertGreaterEqual(value, 0.2)
            self.assertLessEqual(value, 3.0)

    def test_equal_base_and_max_gives_constant_delays(self) -> None:
        policy = BackoffPolicy(base_delay=2.0, max_delay=2.0, max_attempts=5, seed=3)
        self.assertEqual(delays(policy), [2.0, 2.0, 2.0, 2.0])

    def test_multiplier_one_keeps_delays_at_base(self) -> None:
        policy = BackoffPolicy(base_delay=1.5, max_delay=100.0, multiplier=1.0, max_attempts=5, seed=5)
        self.assertEqual(delays(policy), [1.5, 1.5, 1.5, 1.5])

    def test_delays_never_exceed_max_delay_for_large_multiplier(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=7.0, multiplier=1000.0, max_attempts=30, seed=8)
        self.assertTrue(all(value <= 7.0 for value in delays(policy)))

    def test_total_timeout_caps_sum_of_delays(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=10.0, max_attempts=100, total_timeout=20.0, seed=4)
        schedule = compute_schedule(policy)
        self.assertTrue(schedule)
        self.assertLessEqual(schedule[-1].cumulative, 20.0)
        self.assertLessEqual(sum(d.delay for d in schedule), 20.0 + 1e-9)

    def test_total_timeout_smaller_than_base_gives_empty_schedule(self) -> None:
        policy = BackoffPolicy(base_delay=5.0, max_delay=10.0, max_attempts=4, total_timeout=4.0)
        self.assertEqual(compute_schedule(policy), ())

    def test_total_timeout_exactly_equal_to_first_delay_keeps_it(self) -> None:
        policy = BackoffPolicy(base_delay=2.0, max_delay=2.0, max_attempts=4, total_timeout=2.0)
        self.assertEqual(delays(policy), [2.0])

    def test_no_total_timeout_keeps_all_attempts(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=10)
        self.assertEqual(len(compute_schedule(policy)), 9)


class TestBoundaryValues(unittest.TestCase):
    def test_single_attempt_has_no_delays(self) -> None:
        self.assertEqual(compute_schedule(BackoffPolicy(base_delay=1.0, max_delay=2.0, max_attempts=1)), ())

    def test_max_attempts_limit_accepted(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=MAX_ATTEMPTS_LIMIT)
        self.assertEqual(len(compute_schedule(policy)), MAX_ATTEMPTS_LIMIT - 1)

    def test_max_attempts_above_limit_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=MAX_ATTEMPTS_LIMIT + 1)

    def test_zero_max_attempts_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=0)

    def test_seed_zero_accepted(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=2.0, seed=0)
        self.assertEqual(compute_schedule(policy), compute_schedule(policy))

    def test_tiny_positive_base_accepted(self) -> None:
        policy = BackoffPolicy(base_delay=1e-9, max_delay=1e-6, max_attempts=3, seed=1)
        self.assertTrue(all(1e-9 <= value <= 1e-6 for value in delays(policy)))

    def test_multiplier_exactly_one_accepted(self) -> None:
        BackoffPolicy(base_delay=1.0, max_delay=2.0, multiplier=1)

    def test_ints_normalised_to_floats(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=4, multiplier=2, total_timeout=10)
        self.assertIsInstance(policy.base_delay, float)
        self.assertIsInstance(policy.max_delay, float)
        self.assertIsInstance(policy.total_timeout, float)


class TestPolicyValidation(unittest.TestCase):
    def test_base_delay_must_be_positive(self) -> None:
        for bad in (0, 0.0, -1.0):
            with self.subTest(bad=bad), self.assertRaises(BackoffError):
                BackoffPolicy(base_delay=bad, max_delay=1.0)

    def test_max_delay_must_not_be_below_base(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=2.0, max_delay=1.0)

    def test_multiplier_below_one_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1.0, max_delay=2.0, multiplier=0.99)

    def test_negative_seed_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1.0, max_delay=2.0, seed=-1)

    def test_total_timeout_must_be_positive_when_given(self) -> None:
        for bad in (0, -0.5):
            with self.subTest(bad=bad), self.assertRaises(BackoffError):
                BackoffPolicy(base_delay=1.0, max_delay=2.0, total_timeout=bad)

    def test_nan_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=float("nan"), max_delay=2.0)

    def test_infinity_rejected(self) -> None:
        for field in ("base_delay", "max_delay", "multiplier", "total_timeout"):
            kwargs = {"base_delay": 1.0, "max_delay": 2.0, field: float("inf")}
            with self.subTest(field=field), self.assertRaises(BackoffError):
                BackoffPolicy(**kwargs)

    def test_huge_int_reports_backoff_error_not_overflow(self) -> None:
        huge = 10**400
        with self.assertRaises(BackoffError):
            BackoffPolicy(base_delay=1.0, max_delay=huge)

    def test_bool_rejected_as_number(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay=True, max_delay=2.0)

    def test_bool_rejected_as_integer(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay=1.0, max_delay=2.0, max_attempts=True)

    def test_string_numbers_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay="1.0", max_delay=2.0)

    def test_float_attempts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay=1.0, max_delay=2.0, max_attempts=3.0)

    def test_list_value_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay=[1.0], max_delay=2.0)

    def test_none_base_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BackoffPolicy(base_delay=None, max_delay=2.0)

    def test_none_total_timeout_means_no_cap(self) -> None:
        self.assertIsNone(BackoffPolicy(base_delay=1.0, max_delay=2.0, total_timeout=None).total_timeout)

    def test_backoff_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BackoffError, ValueError))


class TestComputeScheduleValidation(unittest.TestCase):
    def test_non_policy_argument_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule({"base_delay": 1.0, "max_delay": 2.0})  # type: ignore[arg-type]

    def test_none_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule(None)  # type: ignore[arg-type]


class TestMappingValidation(unittest.TestCase):
    def test_non_mapping_rejected(self) -> None:
        for bad in ([], "base", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                policy_from_mapping(bad)

    def test_unknown_key_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy_from_mapping({"base_delay": 1.0, "max_delay": 2.0, "jitter": "full"})

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy_from_mapping({"base_delay": 1.0, "max_delay": 2.0, 3: 4})

    def test_missing_required_key_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy_from_mapping({"base_delay": 1.0})
        with self.assertRaises(BackoffError):
            policy_from_mapping({"max_delay": 1.0})

    def test_empty_mapping_rejected_for_missing_required(self) -> None:
        with self.assertRaises(BackoffError):
            policy_from_mapping({})

    def test_wrong_value_type_in_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy_from_mapping({"base_delay": 1.0, "max_delay": 2.0, "seed": [1]})

    def test_zero_value_in_record_is_validated_not_defaulted(self) -> None:
        with self.assertRaises(BackoffError):
            policy_from_mapping({"base_delay": 1.0, "max_delay": 2.0, "max_attempts": 0})

    def test_empty_string_timeout_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy_from_mapping({"base_delay": 1.0, "max_delay": 2.0, "total_timeout": ""})

    def test_empty_list_timeout_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy_from_mapping({"base_delay": 1.0, "max_delay": 2.0, "total_timeout": []})


class TestDelayRecord(unittest.TestCase):
    def test_backoff_delay_is_frozen(self) -> None:
        item = BackoffDelay(retry=1, delay=1.0, cumulative=1.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.delay = 2.0  # type: ignore[misc]

    def test_policy_is_frozen(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=2.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.seed = 5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
