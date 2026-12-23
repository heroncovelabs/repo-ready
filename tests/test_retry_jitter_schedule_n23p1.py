import random
import unittest

from repo_ready.retry_jitter_schedule_n23p1 import (
    JITTER_MODES,
    backoff_schedule,
    total_delay,
)


class TestNoJitter(unittest.TestCase):
    def test_exponential_growth(self) -> None:
        schedule = backoff_schedule(5, base_delay=1.0, max_delay=100.0)
        self.assertEqual(schedule, (1.0, 2.0, 4.0, 8.0, 16.0))

    def test_custom_factor(self) -> None:
        schedule = backoff_schedule(4, base_delay=0.5, factor=3.0, max_delay=100.0)
        self.assertEqual(schedule, (0.5, 1.5, 4.5, 13.5))

    def test_factor_one_is_constant(self) -> None:
        schedule = backoff_schedule(3, base_delay=2.0, factor=1.0, max_delay=10.0)
        self.assertEqual(schedule, (2.0, 2.0, 2.0))

    def test_cap_is_applied(self) -> None:
        schedule = backoff_schedule(6, base_delay=1.0, max_delay=5.0)
        self.assertEqual(schedule, (1.0, 2.0, 4.0, 5.0, 5.0, 5.0))

    def test_base_equal_to_cap(self) -> None:
        schedule = backoff_schedule(3, base_delay=7.0, max_delay=7.0)
        self.assertEqual(schedule, (7.0, 7.0, 7.0))

    def test_zero_attempts_gives_empty_schedule(self) -> None:
        self.assertEqual(backoff_schedule(0, base_delay=1.0, max_delay=10.0), ())

    def test_large_attempt_count_does_not_overflow(self) -> None:
        schedule = backoff_schedule(5000, base_delay=1.0, factor=10.0, max_delay=60.0)
        self.assertEqual(len(schedule), 5000)
        self.assertEqual(schedule[-1], 60.0)
        self.assertTrue(all(delay <= 60.0 for delay in schedule))

    def test_integer_inputs_accepted(self) -> None:
        schedule = backoff_schedule(3, base_delay=1, max_delay=10, factor=2)
        self.assertEqual(schedule, (1.0, 2.0, 4.0))

    def test_returns_tuple_of_floats(self) -> None:
        schedule = backoff_schedule(2, base_delay=1, max_delay=10)
        self.assertIsInstance(schedule, tuple)
        self.assertTrue(all(isinstance(delay, float) for delay in schedule))

    def test_seed_ignored_without_jitter(self) -> None:
        a = backoff_schedule(4, base_delay=1.0, max_delay=30.0, seed=1)
        b = backoff_schedule(4, base_delay=1.0, max_delay=30.0, seed=999)
        self.assertEqual(a, b)


class TestSeededJitter(unittest.TestCase):
    PARAMS = dict(base_delay=1.0, factor=2.0, max_delay=30.0)

    def test_same_seed_is_reproducible(self) -> None:
        for mode in ("full", "equal"):
            with self.subTest(mode=mode):
                first = backoff_schedule(8, jitter=mode, seed=42, **self.PARAMS)
                second = backoff_schedule(8, jitter=mode, seed=42, **self.PARAMS)
                self.assertEqual(first, second)

    def test_different_seeds_differ(self) -> None:
        for mode in ("full", "equal"):
            with self.subTest(mode=mode):
                first = backoff_schedule(8, jitter=mode, seed=1, **self.PARAMS)
                second = backoff_schedule(8, jitter=mode, seed=2, **self.PARAMS)
                self.assertNotEqual(first, second)

    def test_full_jitter_bounded_by_nominal(self) -> None:
        nominal = backoff_schedule(8, jitter="none", **self.PARAMS)
        jittered = backoff_schedule(8, jitter="full", seed=7, **self.PARAMS)
        for value, upper in zip(jittered, nominal):
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, upper)

    def test_equal_jitter_bounded_between_half_and_nominal(self) -> None:
        nominal = backoff_schedule(8, jitter="none", **self.PARAMS)
        jittered = backoff_schedule(8, jitter="equal", seed=7, **self.PARAMS)
        for value, upper in zip(jittered, nominal):
            self.assertGreaterEqual(value, upper / 2.0)
            self.assertLessEqual(value, upper)

    def test_jitter_never_exceeds_cap(self) -> None:
        for mode in ("full", "equal"):
            for seed in range(20):
                with self.subTest(mode=mode, seed=seed):
                    schedule = backoff_schedule(
                        12, base_delay=1.0, factor=3.0, max_delay=10.0,
                        jitter=mode, seed=seed,
                    )
                    self.assertTrue(all(delay <= 10.0 for delay in schedule))

    def test_matches_private_random_stream(self) -> None:
        rng = random.Random(123)
        expected = (
            rng.uniform(0.0, 1.0),
            rng.uniform(0.0, 2.0),
            rng.uniform(0.0, 4.0),
        )
        self.assertEqual(
            backoff_schedule(3, base_delay=1.0, max_delay=100.0, jitter="full", seed=123),
            expected,
        )

    def test_equal_jitter_matches_private_random_stream(self) -> None:
        rng = random.Random(5)
        expected = (
            0.5 + rng.uniform(0.0, 0.5),
            1.0 + rng.uniform(0.0, 1.0),
        )
        self.assertEqual(
            backoff_schedule(2, base_delay=1.0, max_delay=100.0, jitter="equal", seed=5),
            expected,
        )

    def test_does_not_touch_global_random_state(self) -> None:
        random.seed(2024)
        before = random.random()
        random.seed(2024)
        backoff_schedule(10, base_delay=1.0, max_delay=30.0, jitter="full", seed=9)
        after = random.random()
        self.assertEqual(before, after)

    def test_prefix_is_stable_across_lengths(self) -> None:
        short = backoff_schedule(3, jitter="full", seed=11, **self.PARAMS)
        long = backoff_schedule(6, jitter="full", seed=11, **self.PARAMS)
        self.assertEqual(long[:3], short)


class TestValidation(unittest.TestCase):
    def valid(self, **overrides: object) -> dict[str, object]:
        params: dict[str, object] = dict(base_delay=1.0, max_delay=10.0)
        params.update(overrides)
        return params

    def test_negative_attempts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            backoff_schedule(-1, base_delay=1.0, max_delay=10.0)

    def test_attempts_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            backoff_schedule(2.0, base_delay=1.0, max_delay=10.0)  # type: ignore[arg-type]

    def test_bool_attempts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            backoff_schedule(True, base_delay=1.0, max_delay=10.0)  # type: ignore[arg-type]

    def test_non_positive_base_rejected(self) -> None:
        for bad in (0, 0.0, -1.0):
            with self.subTest(base_delay=bad):
                with self.assertRaises(ValueError):
                    backoff_schedule(**self.valid(base_delay=bad), attempts=1)  # type: ignore[arg-type]

    def test_non_positive_max_rejected(self) -> None:
        for bad in (0, -5.0):
            with self.subTest(max_delay=bad):
                with self.assertRaises(ValueError):
                    backoff_schedule(**self.valid(max_delay=bad), attempts=1)  # type: ignore[arg-type]

    def test_base_above_cap_rejected(self) -> None:
        with self.assertRaises(ValueError):
            backoff_schedule(1, base_delay=11.0, max_delay=10.0)

    def test_factor_below_one_rejected(self) -> None:
        for bad in (0.5, 0.0, -2.0):
            with self.subTest(factor=bad):
                with self.assertRaises(ValueError):
                    backoff_schedule(1, base_delay=1.0, max_delay=10.0, factor=bad)

    def test_non_finite_values_rejected(self) -> None:
        bad_values = (float("nan"), float("inf"), float("-inf"))
        for bad in bad_values:
            with self.subTest(base_delay=bad):
                with self.assertRaises(ValueError):
                    backoff_schedule(1, base_delay=bad, max_delay=10.0)
            with self.subTest(max_delay=bad):
                with self.assertRaises(ValueError):
                    backoff_schedule(1, base_delay=1.0, max_delay=bad)
            with self.subTest(factor=bad):
                with self.assertRaises(ValueError):
                    backoff_schedule(1, base_delay=1.0, max_delay=10.0, factor=bad)

    def test_bool_numeric_arguments_rejected(self) -> None:
        with self.assertRaises(TypeError):
            backoff_schedule(1, base_delay=True, max_delay=10.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            backoff_schedule(1, base_delay=1.0, max_delay=10.0, factor=True)  # type: ignore[arg-type]

    def test_non_numeric_arguments_rejected(self) -> None:
        with self.assertRaises(TypeError):
            backoff_schedule(1, base_delay="1", max_delay=10.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            backoff_schedule(1, base_delay=1.0, max_delay=None)  # type: ignore[arg-type]

    def test_unknown_jitter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            backoff_schedule(1, base_delay=1.0, max_delay=10.0, jitter="gaussian")

    def test_non_string_jitter_rejected(self) -> None:
        with self.assertRaises(TypeError):
            backoff_schedule(1, base_delay=1.0, max_delay=10.0, jitter=None)  # type: ignore[arg-type]

    def test_seed_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            backoff_schedule(1, base_delay=1.0, max_delay=10.0, seed=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            backoff_schedule(1, base_delay=1.0, max_delay=10.0, seed=None)  # type: ignore[arg-type]

    def test_jitter_modes_constant(self) -> None:
        self.assertEqual(JITTER_MODES, frozenset({"none", "full", "equal"}))


class TestTotalDelay(unittest.TestCase):
    def test_sums_schedule(self) -> None:
        schedule = backoff_schedule(4, base_delay=1.0, max_delay=100.0)
        self.assertEqual(total_delay(schedule), 15.0)

    def test_empty_schedule_is_zero(self) -> None:
        self.assertEqual(total_delay(()), 0.0)

    def test_accepts_list(self) -> None:
        self.assertEqual(total_delay([0.5, 0.25]), 0.75)

    def test_returns_float(self) -> None:
        self.assertIsInstance(total_delay((1, 2)), float)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
