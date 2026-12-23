"""Tests for the seeded exponential backoff schedule."""

from __future__ import annotations

import random
import unittest

from repo_ready.retry_jitter_schedule_a23p1 import (
    JITTER_EQUAL,
    JITTER_FULL,
    JITTER_MODES,
    JITTER_NONE,
    backoff_schedule,
)

# The first four values of ``random.Random(42).random()``.
SEED_42 = (
    0.6394267984578837,
    0.025010755222666936,
    0.27502931836911926,
    0.22321073814882275,
)


def schedule(retries: int = 4, **overrides: object) -> tuple[float, ...]:
    options: dict[str, object] = {"base_delay": 1.0, "max_delay": 5.0, "seed": 42}
    options.update(overrides)
    return backoff_schedule(retries, **options)  # type: ignore[arg-type]


class TestExponentialGrowth(unittest.TestCase):
    def test_delays_grow_until_capped(self) -> None:
        self.assertEqual(
            schedule(6, jitter=JITTER_NONE), (1.0, 2.0, 4.0, 5.0, 5.0, 5.0)
        )

    def test_custom_multiplier(self) -> None:
        self.assertEqual(
            schedule(jitter=JITTER_NONE, multiplier=3, max_delay=100),
            (1.0, 3.0, 9.0, 27.0),
        )

    def test_multiplier_of_one_is_constant(self) -> None:
        self.assertEqual(schedule(3, jitter=JITTER_NONE, multiplier=1), (1.0,) * 3)

    def test_base_above_cap_is_capped(self) -> None:
        self.assertEqual(schedule(3, jitter=JITTER_NONE, base_delay=9), (5.0,) * 3)

    def test_zero_delays(self) -> None:
        for name in ("base_delay", "max_delay"):
            for mode in JITTER_MODES:
                with self.subTest(name=name, mode=mode):
                    self.assertEqual(schedule(3, jitter=mode, **{name: 0}), (0.0,) * 3)

    def test_zero_retries(self) -> None:
        self.assertEqual(schedule(0), ())

    def test_many_retries_do_not_overflow(self) -> None:
        delays = schedule(5000, jitter=JITTER_NONE)
        self.assertEqual(len(delays), 5000)
        self.assertEqual(delays[-1], 5.0)

    def test_huge_multiplier_stays_capped(self) -> None:
        self.assertEqual(
            schedule(3, jitter=JITTER_NONE, base_delay=1e300, multiplier=1e300,
                     max_delay=1e308),
            (1e300, 1e308, 1e308),
        )


class TestJitter(unittest.TestCase):
    def test_full_jitter_values(self) -> None:
        expected = tuple(r * d for r, d in zip(SEED_42, (1.0, 2.0, 4.0, 5.0)))
        self.assertEqual(schedule(jitter=JITTER_FULL), expected)

    def test_equal_jitter_values(self) -> None:
        expected = tuple(
            d / 2 + d / 2 * r for r, d in zip(SEED_42, (1.0, 2.0, 4.0, 5.0))
        )
        self.assertEqual(schedule(jitter=JITTER_EQUAL), expected)

    def test_defaults_are_full_jitter_doubling_and_seed_zero(self) -> None:
        self.assertEqual(
            backoff_schedule(5, base_delay=1, max_delay=5),
            schedule(5, jitter=JITTER_FULL, multiplier=2.0, seed=0),
        )

    def test_same_seed_repeats_and_other_seed_differs(self) -> None:
        self.assertEqual(schedule(8), schedule(8))
        self.assertNotEqual(schedule(8), schedule(8, seed=43))

    def test_longer_schedule_extends_shorter(self) -> None:
        for mode in JITTER_MODES:
            with self.subTest(mode=mode):
                self.assertEqual(
                    schedule(10, jitter=mode)[:4], schedule(4, jitter=mode)
                )

    def test_jittered_delays_stay_within_bounds(self) -> None:
        ceilings = schedule(50, jitter=JITTER_NONE)
        for mode, floor in ((JITTER_FULL, 0.0), (JITTER_EQUAL, 0.5)):
            for seed in range(20):
                with self.subTest(mode=mode, seed=seed):
                    delays = schedule(50, jitter=mode, seed=seed)
                    for delay, ceiling in zip(delays, ceilings):
                        self.assertGreaterEqual(delay, ceiling * floor)
                        self.assertLessEqual(delay, ceiling)

    def test_global_random_state_is_untouched(self) -> None:
        before = random.getstate()
        schedule()
        self.assertEqual(random.getstate(), before)


class TestValidation(unittest.TestCase):
    def test_wrong_types(self) -> None:
        cases = {
            "retries": (1.0, "1", None, True),
            "seed": (1.5, "1", None, False),
            "base_delay": ("1", None, True),
            "max_delay": ("1", None, True),
            "multiplier": ("2", None, True),
            "jitter": (None, 1),
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(TypeError, name):
                        schedule(**{name: value})

    def test_out_of_range_values(self) -> None:
        nan, inf = float("nan"), float("inf")
        cases = {
            "retries": (-1,),
            "seed": (-1,),
            "base_delay": (-0.1, nan, inf, 10**400),
            "max_delay": (-0.1, nan, inf, 10**400),
            "multiplier": (0.5, 0, -2, nan, inf, 10**400),
            "jitter": ("", "Full", "decorrelated"),
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        schedule(**{name: value})

    def test_max_delay_is_required(self) -> None:
        with self.assertRaises(TypeError):
            backoff_schedule(1, base_delay=1.0)  # type: ignore[call-arg]


if __name__ == "__main__":
    unittest.main()
