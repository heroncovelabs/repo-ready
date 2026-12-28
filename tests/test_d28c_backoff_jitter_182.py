import dataclasses
import unittest

from repo_ready.d28c_backoff_jitter_182 import (
    MAX_ATTEMPTS,
    BackoffError,
    BackoffPolicy,
    cap_to_timeout,
    compute_schedule,
)


def policy(**overrides: object) -> BackoffPolicy:
    values: dict[str, object] = {
        "base_delay": 1.0,
        "max_delay": 30.0,
        "max_attempts": 6,
        "total_timeout": None,
        "multiplier": 3.0,
        "seed": 7,
    }
    values.update(overrides)
    return BackoffPolicy(**values)  # type: ignore[arg-type]


class TestHappyPath(unittest.TestCase):
    def test_first_wait_is_base_delay(self) -> None:
        self.assertEqual(compute_schedule(policy())[0], 1.0)

    def test_length_is_attempts_minus_one(self) -> None:
        self.assertEqual(len(compute_schedule(policy(max_attempts=6))), 5)

    def test_same_seed_gives_same_schedule(self) -> None:
        self.assertEqual(compute_schedule(policy()), compute_schedule(policy()))

    def test_different_seed_changes_schedule(self) -> None:
        self.assertNotEqual(
            compute_schedule(policy(seed=1, max_attempts=20)),
            compute_schedule(policy(seed=2, max_attempts=20)),
        )

    def test_waits_stay_within_base_and_cap(self) -> None:
        waits = compute_schedule(policy(max_attempts=200, max_delay=10.0))
        self.assertTrue(all(1.0 <= w <= 10.0 for w in waits))

    def test_decorrelated_bound_respected(self) -> None:
        waits = compute_schedule(policy(max_attempts=50, max_delay=1000.0))
        for previous, current in zip(waits, waits[1:]):
            self.assertLessEqual(current, previous * 3.0 + 1e-9)
            self.assertGreaterEqual(current, 1.0)

    def test_multiplier_one_keeps_base_constant(self) -> None:
        waits = compute_schedule(policy(multiplier=1.0, max_attempts=10))
        self.assertEqual(waits, (1.0,) * 9)

    def test_cap_reached_when_growth_is_large(self) -> None:
        waits = compute_schedule(policy(max_attempts=60, max_delay=5.0, multiplier=10.0))
        self.assertTrue(all(w <= 5.0 for w in waits))
        self.assertGreater(max(waits), 4.0)

    def test_single_attempt_has_no_waits(self) -> None:
        self.assertEqual(compute_schedule(policy(max_attempts=1)), ())

    def test_base_equal_to_cap(self) -> None:
        self.assertEqual(compute_schedule(policy(base_delay=2.0, max_delay=2.0)), (2.0,) * 5)

    def test_int_values_accepted(self) -> None:
        waits = compute_schedule(policy(base_delay=1, max_delay=8, max_attempts=3))
        self.assertEqual(waits[0], 1.0)
        self.assertLessEqual(waits[1], 8.0)

    def test_total_timeout_caps_sum(self) -> None:
        waits = compute_schedule(policy(max_attempts=50, total_timeout=20.0))
        self.assertLessEqual(sum(waits), 20.0 + 1e-9)
        self.assertGreater(sum(waits), 0.0)

    def test_total_timeout_shortens_last_wait(self) -> None:
        waits = compute_schedule(policy(base_delay=1.0, max_delay=1.0, max_attempts=10, total_timeout=2.5))
        self.assertEqual(waits, (1.0, 1.0, 0.5))

    def test_policy_is_frozen_and_hashable(self) -> None:
        p = policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.seed = 9  # type: ignore[misc]
        self.assertEqual(hash(p), hash(policy()))


class TestCapToTimeout(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(cap_to_timeout([], 5.0), ())

    def test_under_budget_unchanged(self) -> None:
        self.assertEqual(cap_to_timeout([1.0, 2.0], 10.0), (1.0, 2.0))

    def test_exact_budget_unchanged(self) -> None:
        self.assertEqual(cap_to_timeout([1.0, 2.0], 3.0), (1.0, 2.0))

    def test_truncates_and_shortens(self) -> None:
        self.assertEqual(cap_to_timeout([1.0, 2.0, 4.0], 4.0), (1.0, 2.0, 1.0))

    def test_zero_wait_after_budget_spent_is_dropped(self) -> None:
        self.assertEqual(cap_to_timeout([3.0, 0.0, 1.0], 3.0), (3.0,))

    def test_accepts_tuple(self) -> None:
        self.assertEqual(cap_to_timeout((1.0,), 5), (1.0,))

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            cap_to_timeout("123", 5.0)  # type: ignore[arg-type]

    def test_rejects_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            cap_to_timeout({1.0}, 5.0)  # type: ignore[arg-type]

    def test_rejects_list_element_as_record(self) -> None:
        with self.assertRaises(TypeError):
            cap_to_timeout([[1.0]], 5.0)  # type: ignore[list-item]

    def test_rejects_bool_element(self) -> None:
        with self.assertRaises(TypeError):
            cap_to_timeout([True], 5.0)  # type: ignore[list-item]

    def test_rejects_none_element(self) -> None:
        with self.assertRaises(TypeError):
            cap_to_timeout([None], 5.0)  # type: ignore[list-item]

    def test_rejects_negative_element(self) -> None:
        with self.assertRaises(BackoffError):
            cap_to_timeout([-1.0], 5.0)

    def test_rejects_nan_element(self) -> None:
        with self.assertRaises(BackoffError):
            cap_to_timeout([float("nan")], 5.0)

    def test_rejects_infinite_element(self) -> None:
        with self.assertRaises(BackoffError):
            cap_to_timeout([float("inf")], 5.0)

    def test_rejects_huge_int_element(self) -> None:
        with self.assertRaises(BackoffError):
            cap_to_timeout([10**400], 5.0)

    def test_rejects_zero_budget(self) -> None:
        with self.assertRaises(BackoffError):
            cap_to_timeout([1.0], 0)

    def test_rejects_negative_budget(self) -> None:
        with self.assertRaises(BackoffError):
            cap_to_timeout([1.0], -1.0)

    def test_rejects_bool_budget(self) -> None:
        with self.assertRaises(TypeError):
            cap_to_timeout([1.0], True)  # type: ignore[arg-type]

    def test_rejects_none_budget(self) -> None:
        with self.assertRaises(TypeError):
            cap_to_timeout([1.0], None)  # type: ignore[arg-type]

    def test_rejects_nan_budget(self) -> None:
        with self.assertRaises(BackoffError):
            cap_to_timeout([1.0], float("nan"))

    def test_rejects_huge_int_budget(self) -> None:
        with self.assertRaises(BackoffError):
            cap_to_timeout([1.0], 10**400)


class TestPolicyValidation(unittest.TestCase):
    def test_base_delay_zero_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=0)

    def test_base_delay_negative_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=-1.0)

    def test_base_delay_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(base_delay=True)

    def test_base_delay_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(base_delay="1")

    def test_base_delay_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(base_delay=None)

    def test_base_delay_nan_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=float("nan"))

    def test_base_delay_inf_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=float("inf"))

    def test_base_delay_huge_int_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=10**400)

    def test_max_delay_below_base_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(base_delay=5.0, max_delay=4.0)

    def test_max_delay_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(max_delay=[30.0])

    def test_multiplier_below_one_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(multiplier=0.5)

    def test_multiplier_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(multiplier=True)

    def test_max_attempts_zero_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_attempts=0)

    def test_max_attempts_negative_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_attempts=-3)

    def test_max_attempts_above_limit_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(max_attempts=MAX_ATTEMPTS + 1)

    def test_max_attempts_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(max_attempts=3.0)

    def test_max_attempts_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(max_attempts=True)

    def test_total_timeout_zero_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout=0)

    def test_total_timeout_negative_rejected(self) -> None:
        with self.assertRaises(BackoffError):
            policy(total_timeout=-1.0)

    def test_total_timeout_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(total_timeout=[1.0])

    def test_total_timeout_empty_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(total_timeout="")

    def test_seed_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(seed=1.5)

    def test_seed_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(seed=False)

    def test_negative_seed_accepted(self) -> None:
        self.assertEqual(len(compute_schedule(policy(seed=-5))), 5)


class TestComputeScheduleInput(unittest.TestCase):
    def test_non_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule({"base_delay": 1.0})  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
