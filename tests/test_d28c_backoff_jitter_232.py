import math
import random
import unittest

from repo_ready.d28c_backoff_jitter_232 import (
    BackoffDelay,
    BackoffJitterError,
    BackoffPolicy,
    compute_schedule,
    policy_from_mapping,
)


def reference_delays(base: float, cap: float, multiplier: float, attempts: int, seed: int) -> list[float]:
    """Independent re-implementation of uncapped-budget decorrelated jitter."""
    rng = random.Random(seed)
    delays, previous = [], base
    for _ in range(attempts):
        delay = min(cap, rng.uniform(base, min(cap, previous * multiplier)))
        delays.append(delay)
        previous = delay
    return delays


class TestComputeSchedule(unittest.TestCase):
    def test_happy_path_matches_reference(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=10.0, max_attempts=6, seed=7)
        schedule = compute_schedule(policy)
        self.assertEqual([d.attempt for d in schedule], [1, 2, 3, 4, 5, 6])
        self.assertEqual([d.delay for d in schedule], reference_delays(0.5, 10.0, 3.0, 6, 7))
        running = 0.0
        for item in schedule:
            running += item.delay
            self.assertEqual(item.cumulative, running)

    def test_is_deterministic_for_same_seed(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=30, max_attempts=10, seed=42)
        self.assertEqual(compute_schedule(policy), compute_schedule(policy))
        same = BackoffPolicy(base_delay=1, max_delay=30, max_attempts=10, seed=42)
        self.assertEqual(compute_schedule(policy), compute_schedule(same))

    def test_different_seeds_differ(self) -> None:
        first = compute_schedule(BackoffPolicy(base_delay=1, max_delay=60, max_attempts=5, seed=1))
        second = compute_schedule(BackoffPolicy(base_delay=1, max_delay=60, max_attempts=5, seed=2))
        self.assertNotEqual(first, second)

    def test_delays_are_bounded(self) -> None:
        for seed in range(25):
            policy = BackoffPolicy(base_delay=0.1, max_delay=2.0, max_attempts=20, multiplier=4, seed=seed)
            previous = policy.base_delay
            for item in compute_schedule(policy):
                with self.subTest(seed=seed, attempt=item.attempt):
                    self.assertGreaterEqual(item.delay, 0.1)
                    self.assertLessEqual(item.delay, 2.0)
                    self.assertLessEqual(item.delay, previous * 4)
                previous = item.delay

    def test_zero_attempts_yields_empty_schedule(self) -> None:
        self.assertEqual(compute_schedule(BackoffPolicy(base_delay=1, max_delay=1, max_attempts=0)), ())

    def test_multiplier_one_keeps_base_delay(self) -> None:
        schedule = compute_schedule(BackoffPolicy(base_delay=2, max_delay=5, max_attempts=3, multiplier=1))
        self.assertEqual(schedule, (BackoffDelay(1, 2.0, 2.0), BackoffDelay(2, 2.0, 4.0), BackoffDelay(3, 2.0, 6.0)))

    def test_equal_base_and_cap_is_constant(self) -> None:
        schedule = compute_schedule(BackoffPolicy(base_delay=3, max_delay=3, max_attempts=4, seed=9))
        self.assertEqual([d.delay for d in schedule], [3.0] * 4)
        self.assertEqual(schedule[-1].cumulative, 12.0)

    def test_total_timeout_truncates_final_delay(self) -> None:
        schedule = compute_schedule(
            BackoffPolicy(base_delay=2, max_delay=5, max_attempts=10, multiplier=1, total_timeout=7)
        )
        self.assertEqual(schedule, (BackoffDelay(1, 2.0, 2.0), BackoffDelay(2, 2.0, 4.0),
                                    BackoffDelay(3, 2.0, 6.0), BackoffDelay(4, 1.0, 7.0)))

    def test_total_timeout_exactly_reached_stops(self) -> None:
        schedule = compute_schedule(
            BackoffPolicy(base_delay=2, max_delay=5, max_attempts=10, multiplier=1, total_timeout=6)
        )
        self.assertEqual([d.delay for d in schedule], [2.0, 2.0, 2.0])
        self.assertEqual(schedule[-1].cumulative, 6.0)

    def test_total_timeout_zero_yields_empty_schedule(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=5, max_attempts=3, total_timeout=0)
        self.assertEqual(compute_schedule(policy), ())

    def test_total_timeout_never_exceeded(self) -> None:
        for seed in range(25):
            policy = BackoffPolicy(base_delay=0.5, max_delay=8, max_attempts=50, total_timeout=20, seed=seed)
            schedule = compute_schedule(policy)
            with self.subTest(seed=seed):
                self.assertTrue(schedule)
                self.assertLessEqual(schedule[-1].cumulative, 20.0)
                self.assertTrue(math.isclose(sum(d.delay for d in schedule), schedule[-1].cumulative))

    def test_generous_timeout_does_not_change_schedule(self) -> None:
        unbounded = compute_schedule(BackoffPolicy(base_delay=1, max_delay=4, max_attempts=5, seed=3))
        bounded = compute_schedule(
            BackoffPolicy(base_delay=1, max_delay=4, max_attempts=5, seed=3, total_timeout=1000)
        )
        self.assertEqual(unbounded, bounded)

    def test_rejects_non_policy(self) -> None:
        for value in (None, {}, "policy"):
            with self.subTest(value=value), self.assertRaises(BackoffJitterError):
                compute_schedule(value)


class TestBackoffPolicy(unittest.TestCase):
    def test_normalizes_numbers_to_float(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=2, max_attempts=1, multiplier=2, total_timeout=5)
        self.assertIsInstance(policy.base_delay, float)
        self.assertIsInstance(policy.max_delay, float)
        self.assertIsInstance(policy.multiplier, float)
        self.assertIsInstance(policy.total_timeout, float)

    def test_defaults(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=2, max_attempts=1)
        self.assertEqual((policy.multiplier, policy.total_timeout, policy.seed), (3.0, None, 0))

    def test_is_frozen(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=2, max_attempts=1)
        with self.assertRaises(AttributeError):
            policy.seed = 5  # type: ignore[misc]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BackoffJitterError, ValueError))

    def test_rejects_invalid_values(self) -> None:
        valid = {"base_delay": 1.0, "max_delay": 5.0, "max_attempts": 3}
        bad = [
            {"base_delay": 0},
            {"base_delay": -1},
            {"base_delay": "1"},
            {"base_delay": True},
            {"base_delay": math.nan},
            {"max_delay": math.inf},
            {"max_delay": 0.5},
            {"max_delay": None},
            {"multiplier": 0.99},
            {"multiplier": math.nan},
            {"max_attempts": -1},
            {"max_attempts": 1.0},
            {"max_attempts": False},
            {"total_timeout": -0.1},
            {"total_timeout": math.inf},
            {"total_timeout": "10"},
            {"seed": 1.5},
            {"seed": True},
            {"seed": None},
        ]
        for override in bad:
            with self.subTest(override=override), self.assertRaises(BackoffJitterError):
                BackoffPolicy(**{**valid, **override})


class TestPolicyFromMapping(unittest.TestCase):
    def test_builds_policy(self) -> None:
        record = {"base_delay": 0.25, "max_delay": 4, "max_attempts": 5, "total_timeout": 9, "seed": 11}
        self.assertEqual(
            policy_from_mapping(record),
            BackoffPolicy(base_delay=0.25, max_delay=4, max_attempts=5, total_timeout=9, seed=11),
        )

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "base_delay=1",
            {},
            {"base_delay": 1, "max_delay": 2},
            {"base_delay": 1, "max_delay": 2, "max_attempts": 3, "jitter": "full"},
            {"base_delay": 1, "max_delay": 2, "max_attempts": 3, 7: "x"},
            {"base_delay": "1", "max_delay": 2, "max_attempts": 3},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(BackoffJitterError):
                policy_from_mapping(record)

    def test_error_messages_are_sorted_and_specific(self) -> None:
        with self.assertRaisesRegex(BackoffJitterError, "unknown field\\(s\\): alpha, zeta"):
            policy_from_mapping({"zeta": 1, "alpha": 2})
        with self.assertRaisesRegex(BackoffJitterError, "missing required field\\(s\\): max_delay, max_attempts"):
            policy_from_mapping({"base_delay": 1})


if __name__ == "__main__":
    unittest.main()
