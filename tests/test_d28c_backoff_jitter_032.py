import dataclasses
import unittest

from repo_ready.d28c_backoff_jitter_032 import BackoffJitterError, BackoffPolicy, backoff_jitter


class TestHappyPath(unittest.TestCase):
    def test_default_policy_yields_four_delays(self) -> None:
        delays = backoff_jitter(BackoffPolicy())
        self.assertEqual(len(delays), 4)

    def test_same_seed_is_deterministic(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=10.0, max_attempts=8, seed=7)
        self.assertEqual(backoff_jitter(policy), backoff_jitter(policy))

    def test_same_seed_across_equal_policies(self) -> None:
        a = BackoffPolicy(base_delay=0.5, max_delay=10.0, max_attempts=8, seed=7)
        b = BackoffPolicy(base_delay=0.5, max_delay=10.0, max_attempts=8, seed=7)
        self.assertEqual(backoff_jitter(a), backoff_jitter(b))

    def test_different_seeds_differ(self) -> None:
        a = backoff_jitter(BackoffPolicy(max_attempts=10, seed=1))
        b = backoff_jitter(BackoffPolicy(max_attempts=10, seed=2))
        self.assertNotEqual(a, b)

    def test_delays_within_bounds(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=5.0, max_attempts=50, seed=3)
        for delay in backoff_jitter(policy):
            self.assertGreaterEqual(delay, 1.0)
            self.assertLessEqual(delay, 5.0)

    def test_first_delay_within_base_to_triple_base(self) -> None:
        policy = BackoffPolicy(base_delay=2.0, max_delay=100.0, max_attempts=2, seed=11)
        (first,) = backoff_jitter(policy)
        self.assertGreaterEqual(first, 2.0)
        self.assertLessEqual(first, 6.0)

    def test_decorrelated_upper_bound_follows_previous_delay(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1000.0, max_attempts=20, seed=5)
        delays = backoff_jitter(policy)
        previous = 1.0
        for delay in delays:
            self.assertGreaterEqual(delay, 1.0)
            self.assertLessEqual(delay, previous * 3 + 1e-12)
            previous = delay

    def test_returns_tuple_of_floats(self) -> None:
        delays = backoff_jitter(BackoffPolicy(max_attempts=3))
        self.assertIsInstance(delays, tuple)
        for delay in delays:
            self.assertIsInstance(delay, float)

    def test_int_inputs_accepted(self) -> None:
        delays = backoff_jitter(BackoffPolicy(base_delay=1, max_delay=10, max_attempts=3, total_timeout=100))
        self.assertEqual(len(delays), 2)


class TestBoundaries(unittest.TestCase):
    def test_single_attempt_gives_no_delays(self) -> None:
        self.assertEqual(backoff_jitter(BackoffPolicy(max_attempts=1)), ())

    def test_two_attempts_give_one_delay(self) -> None:
        self.assertEqual(len(backoff_jitter(BackoffPolicy(max_attempts=2))), 1)

    def test_max_delay_equal_to_base_pins_every_delay(self) -> None:
        delays = backoff_jitter(BackoffPolicy(base_delay=2.0, max_delay=2.0, max_attempts=6))
        self.assertEqual(delays, (2.0,) * 5)

    def test_total_timeout_equal_to_first_delay_stops_after_one(self) -> None:
        full = backoff_jitter(BackoffPolicy(max_attempts=5, seed=4))
        capped = backoff_jitter(BackoffPolicy(max_attempts=5, seed=4, total_timeout=full[0]))
        self.assertEqual(capped, (full[0],))

    def test_tiny_total_timeout_clips_single_delay(self) -> None:
        delays = backoff_jitter(BackoffPolicy(base_delay=1.0, max_delay=2.0, max_attempts=5, total_timeout=0.25))
        self.assertEqual(delays, (0.25,))

    def test_total_timeout_never_exceeded(self) -> None:
        for seed in range(25):
            policy = BackoffPolicy(base_delay=0.5, max_delay=8.0, max_attempts=12, total_timeout=10.0, seed=seed)
            delays = backoff_jitter(policy)
            self.assertLessEqual(sum(delays), 10.0 + 1e-9)

    def test_huge_total_timeout_is_not_limiting(self) -> None:
        uncapped = backoff_jitter(BackoffPolicy(max_attempts=6, seed=9))
        capped = backoff_jitter(BackoffPolicy(max_attempts=6, seed=9, total_timeout=1e12))
        self.assertEqual(uncapped, capped)

    def test_seed_extremes_accepted(self) -> None:
        for seed in (-(2**63), 2**63 - 1, 0):
            self.assertEqual(len(backoff_jitter(BackoffPolicy(max_attempts=3, seed=seed))), 2)

    def test_policy_is_frozen(self) -> None:
        policy = BackoffPolicy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.seed = 1  # type: ignore[misc]


class TestValidation(unittest.TestCase):
    def assertRejects(self, **kwargs: object) -> None:
        with self.assertRaises(BackoffJitterError):
            BackoffPolicy(**kwargs)  # type: ignore[arg-type]

    def test_bool_base_delay_rejected(self) -> None:
        self.assertRejects(base_delay=True)

    def test_string_base_delay_rejected(self) -> None:
        self.assertRejects(base_delay="1.0")

    def test_none_base_delay_rejected(self) -> None:
        self.assertRejects(base_delay=None)

    def test_zero_base_delay_rejected(self) -> None:
        self.assertRejects(base_delay=0)

    def test_negative_base_delay_rejected(self) -> None:
        self.assertRejects(base_delay=-0.1)

    def test_nan_base_delay_rejected(self) -> None:
        self.assertRejects(base_delay=float("nan"))

    def test_infinite_max_delay_rejected(self) -> None:
        self.assertRejects(max_delay=float("inf"))

    def test_huge_int_max_delay_rejected_cleanly(self) -> None:
        self.assertRejects(max_delay=10**400)

    def test_max_delay_below_base_rejected(self) -> None:
        self.assertRejects(base_delay=2.0, max_delay=1.0)

    def test_max_attempts_zero_rejected(self) -> None:
        self.assertRejects(max_attempts=0)

    def test_max_attempts_float_rejected(self) -> None:
        self.assertRejects(max_attempts=3.0)

    def test_max_attempts_bool_rejected(self) -> None:
        self.assertRejects(max_attempts=True)

    def test_total_timeout_zero_rejected(self) -> None:
        self.assertRejects(total_timeout=0)

    def test_total_timeout_negative_rejected(self) -> None:
        self.assertRejects(total_timeout=-1.0)

    def test_total_timeout_string_rejected(self) -> None:
        self.assertRejects(total_timeout="10")

    def test_total_timeout_nan_rejected(self) -> None:
        self.assertRejects(total_timeout=float("nan"))

    def test_seed_float_rejected(self) -> None:
        self.assertRejects(seed=1.0)

    def test_seed_bool_rejected(self) -> None:
        self.assertRejects(seed=False)

    def test_seed_none_rejected(self) -> None:
        self.assertRejects(seed=None)

    def test_seed_list_rejected_without_hashing(self) -> None:
        self.assertRejects(seed=[1, 2])

    def test_seed_out_of_range_rejected(self) -> None:
        self.assertRejects(seed=2**63)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BackoffJitterError, ValueError))

    def test_backoff_jitter_rejects_non_policy(self) -> None:
        with self.assertRaises(BackoffJitterError):
            backoff_jitter({"base_delay": 1.0})  # type: ignore[arg-type]

    def test_backoff_jitter_rejects_none(self) -> None:
        with self.assertRaises(BackoffJitterError):
            backoff_jitter(None)  # type: ignore[arg-type]

    def test_backoff_jitter_revalidates_mutated_policy(self) -> None:
        policy = BackoffPolicy()
        object.__setattr__(policy, "max_attempts", 0)
        with self.assertRaises(BackoffJitterError):
            backoff_jitter(policy)


if __name__ == "__main__":
    unittest.main()
