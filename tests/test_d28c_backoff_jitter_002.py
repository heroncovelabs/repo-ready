import dataclasses
import math
import unittest

from repo_ready.d28c_backoff_jitter_002 import BackoffPolicy, compute_backoff_delays


def policy(**overrides: object) -> BackoffPolicy:
    values: dict[str, object] = {
        "base_delay": 0.5,
        "max_delay": 30.0,
        "max_attempts": 6,
        "total_timeout": None,
        "seed": 7,
    }
    values.update(overrides)
    return BackoffPolicy(**values)  # type: ignore[arg-type]


class TestHappyPath(unittest.TestCase):
    def test_returns_one_delay_per_gap_between_attempts(self) -> None:
        delays = compute_backoff_delays(policy())
        self.assertIsInstance(delays, tuple)
        self.assertEqual(len(delays), 5)
        for delay in delays:
            self.assertIsInstance(delay, float)

    def test_delays_stay_within_base_and_max(self) -> None:
        delays = compute_backoff_delays(policy(base_delay=1.0, max_delay=4.0, max_attempts=50))
        for delay in delays:
            self.assertGreaterEqual(delay, 1.0)
            self.assertLessEqual(delay, 4.0)

    def test_delay_never_exceeds_three_times_previous_before_cap(self) -> None:
        delays = compute_backoff_delays(policy(base_delay=1.0, max_delay=1e9, max_attempts=30))
        previous = 1.0
        for delay in delays:
            self.assertLessEqual(delay, previous * 3.0 + 1e-9)
            self.assertGreaterEqual(delay, 1.0)
            previous = delay

    def test_jitter_actually_varies_between_attempts(self) -> None:
        delays = compute_backoff_delays(policy(base_delay=1.0, max_delay=1e6, max_attempts=10))
        self.assertGreater(len(set(delays)), 1)

    def test_long_schedules_saturate_near_cap(self) -> None:
        delays = compute_backoff_delays(policy(base_delay=1.0, max_delay=2.0, max_attempts=200))
        self.assertLessEqual(max(delays), 2.0)
        self.assertGreater(max(delays), 1.9)


class TestDeterminism(unittest.TestCase):
    def test_same_policy_gives_same_delays(self) -> None:
        self.assertEqual(compute_backoff_delays(policy()), compute_backoff_delays(policy()))

    def test_different_seed_gives_different_delays(self) -> None:
        self.assertNotEqual(
            compute_backoff_delays(policy(seed=1, max_attempts=20)),
            compute_backoff_delays(policy(seed=2, max_attempts=20)),
        )

    def test_negative_seed_is_accepted_and_deterministic(self) -> None:
        self.assertEqual(
            compute_backoff_delays(policy(seed=-5)),
            compute_backoff_delays(policy(seed=-5)),
        )

    def test_huge_seed_is_accepted(self) -> None:
        self.assertEqual(
            compute_backoff_delays(policy(seed=10**100)),
            compute_backoff_delays(policy(seed=10**100)),
        )

    def test_repeated_calls_do_not_share_state(self) -> None:
        p = policy()
        first = compute_backoff_delays(p)
        compute_backoff_delays(policy(seed=99))
        self.assertEqual(compute_backoff_delays(p), first)


class TestEmptyAndBoundaryValues(unittest.TestCase):
    def test_single_attempt_has_no_delays(self) -> None:
        self.assertEqual(compute_backoff_delays(policy(max_attempts=1)), ())

    def test_two_attempts_have_one_delay(self) -> None:
        self.assertEqual(len(compute_backoff_delays(policy(max_attempts=2))), 1)

    def test_zero_total_timeout_has_no_delays(self) -> None:
        self.assertEqual(compute_backoff_delays(policy(total_timeout=0)), ())

    def test_zero_base_gives_zero_delays(self) -> None:
        delays = compute_backoff_delays(policy(base_delay=0, max_delay=0, max_attempts=4))
        self.assertEqual(delays, (0.0, 0.0, 0.0))

    def test_base_equal_to_max_gives_constant_delays(self) -> None:
        delays = compute_backoff_delays(policy(base_delay=2.0, max_delay=2.0, max_attempts=5))
        self.assertEqual(delays, (2.0, 2.0, 2.0, 2.0))

    def test_total_timeout_equal_to_sum_is_kept_whole(self) -> None:
        full = compute_backoff_delays(policy(max_attempts=6))
        capped = compute_backoff_delays(policy(max_attempts=6, total_timeout=sum(full)))
        self.assertEqual(len(capped), len(full))
        self.assertAlmostEqual(sum(capped), sum(full))

    def test_integer_inputs_are_accepted(self) -> None:
        delays = compute_backoff_delays(BackoffPolicy(1, 8, 4, 100, 3))
        self.assertEqual(len(delays), 3)
        for delay in delays:
            self.assertGreaterEqual(delay, 1.0)
            self.assertLessEqual(delay, 8.0)

    def test_total_timeout_is_stored_as_float(self) -> None:
        self.assertIsInstance(policy(total_timeout=5).total_timeout, float)


class TestTotalTimeout(unittest.TestCase):
    def test_sum_never_exceeds_total_timeout(self) -> None:
        for budget in (0.1, 1.0, 5.0, 17.5, 100.0):
            with self.subTest(budget=budget):
                delays = compute_backoff_delays(
                    policy(base_delay=0.5, max_delay=10.0, max_attempts=100, total_timeout=budget)
                )
                self.assertLessEqual(math.fsum(delays), budget + 1e-9)

    def test_schedule_is_cut_at_budget(self) -> None:
        unlimited = compute_backoff_delays(policy(max_attempts=100))
        capped = compute_backoff_delays(policy(max_attempts=100, total_timeout=10.0))
        self.assertLess(len(capped), len(unlimited))
        self.assertLessEqual(math.fsum(capped), 10.0 + 1e-9)

    def test_crossing_delay_is_shortened_to_fit(self) -> None:
        unlimited = compute_backoff_delays(policy(max_attempts=100))
        budget = unlimited[0] + unlimited[1] / 2
        capped = compute_backoff_delays(policy(max_attempts=100, total_timeout=budget))
        self.assertEqual(len(capped), 2)
        self.assertEqual(capped[0], unlimited[0])
        self.assertAlmostEqual(capped[1], unlimited[1] / 2)

    def test_capped_prefix_matches_unlimited_schedule(self) -> None:
        unlimited = compute_backoff_delays(policy(max_attempts=10))
        capped = compute_backoff_delays(policy(max_attempts=10, total_timeout=unlimited[0] + 0.001))
        self.assertEqual(capped[0], unlimited[0])

    def test_no_total_timeout_means_no_cap(self) -> None:
        delays = compute_backoff_delays(policy(max_attempts=20, total_timeout=None))
        self.assertEqual(len(delays), 19)


class TestPolicyValidation(unittest.TestCase):
    def assertRejects(self, error: type[Exception], **overrides: object) -> None:
        with self.assertRaises(error):
            policy(**overrides)

    def test_base_delay_must_be_number(self) -> None:
        for value in (None, "1", [1.0], True, False):
            with self.subTest(value=value):
                self.assertRejects(TypeError, base_delay=value)

    def test_max_delay_must_be_number(self) -> None:
        for value in (None, "30", (30,), True):
            with self.subTest(value=value):
                self.assertRejects(TypeError, max_delay=value)

    def test_total_timeout_must_be_number_or_none(self) -> None:
        for value in ("5", [5], True, b"5"):
            with self.subTest(value=value):
                self.assertRejects(TypeError, total_timeout=value)

    def test_max_attempts_must_be_int(self) -> None:
        for value in (3.0, "3", None, True, [3]):
            with self.subTest(value=value):
                self.assertRejects(TypeError, max_attempts=value)

    def test_seed_must_be_int(self) -> None:
        for value in (1.0, "1", None, True, [1]):
            with self.subTest(value=value):
                self.assertRejects(TypeError, seed=value)

    def test_nan_and_infinity_are_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                self.assertRejects(ValueError, base_delay=value)
                self.assertRejects(ValueError, max_delay=value)
                self.assertRejects(ValueError, total_timeout=value)

    def test_too_large_integers_raise_value_error_not_overflow(self) -> None:
        huge = 10**400
        self.assertRejects(ValueError, base_delay=huge)
        self.assertRejects(ValueError, max_delay=huge)
        self.assertRejects(ValueError, total_timeout=huge)
        self.assertRejects(ValueError, base_delay=-huge)

    def test_negative_values_are_rejected(self) -> None:
        self.assertRejects(ValueError, base_delay=-0.1)
        self.assertRejects(ValueError, max_delay=-1)
        self.assertRejects(ValueError, total_timeout=-0.5)

    def test_max_delay_below_base_is_rejected(self) -> None:
        self.assertRejects(ValueError, base_delay=5.0, max_delay=4.0)

    def test_max_attempts_below_one_is_rejected(self) -> None:
        self.assertRejects(ValueError, max_attempts=0)
        self.assertRejects(ValueError, max_attempts=-3)

    def test_policy_is_frozen(self) -> None:
        p = policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.max_attempts = 9  # type: ignore[misc]


class TestFunctionValidation(unittest.TestCase):
    def test_rejects_non_policy_argument(self) -> None:
        for value in (None, {"base_delay": 1}, (1, 2, 3), "policy"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    compute_backoff_delays(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
