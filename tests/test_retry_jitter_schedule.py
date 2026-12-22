import dataclasses
import json
import math
import random
import unittest

from repo_ready.retry_jitter_schedule import (
    JITTER_MODES,
    MAX_RETRIES,
    MAX_SECONDS,
    RetryDelay,
    RetrySchedule,
    compute_retry_schedule,
)


def schedule(**overrides: object) -> RetrySchedule:
    arguments = {"retries": 6, "base_delay": 1.0, "max_delay": 10.0, "seed": 42}
    arguments.update(overrides)
    return compute_retry_schedule(**arguments)


def ceilings(result: RetrySchedule) -> list[float]:
    return [item.ceiling for item in result.delays]


def delays(result: RetrySchedule) -> list[float]:
    return [item.delay for item in result.delays]


class TestBackoffAndCap(unittest.TestCase):
    def test_exponential_growth_is_capped(self) -> None:
        result = schedule(jitter="none")
        self.assertEqual(delays(result), [1.0, 2.0, 4.0, 8.0, 10.0, 10.0])
        self.assertEqual(ceilings(result), delays(result))
        self.assertEqual([item.retry for item in result.delays], [1, 2, 3, 4, 5, 6])
        self.assertEqual(result.total_delay, 35.0)

    def test_custom_and_constant_multiplier(self) -> None:
        tripled = schedule(retries=4, multiplier=3, max_delay=100, jitter="none")
        self.assertEqual(delays(tripled), [1.0, 3.0, 9.0, 27.0])
        constant = schedule(retries=3, multiplier=1, jitter="none")
        self.assertEqual(delays(constant), [1.0, 1.0, 1.0])

    def test_base_above_cap_is_clamped(self) -> None:
        result = schedule(retries=2, base_delay=30, max_delay=5, jitter="none")
        self.assertEqual(delays(result), [5.0, 5.0])
        self.assertEqual(result.base_delay, 30.0)

    def test_zero_base_or_cap_gives_zero_delays(self) -> None:
        for name in ("base_delay", "max_delay"):
            for mode in JITTER_MODES:
                with self.subTest(name=name, mode=mode):
                    result = schedule(jitter=mode, **{name: 0})
                    self.assertEqual(delays(result), [0.0] * 6)

    def test_zero_retries(self) -> None:
        result = schedule(retries=0)
        self.assertEqual(result.delays, ())
        self.assertEqual(result.total_delay, 0.0)

    def test_longest_schedule_does_not_overflow(self) -> None:
        result = schedule(
            retries=MAX_RETRIES, multiplier=1e308, max_delay=MAX_SECONDS, jitter="none"
        )
        self.assertEqual(len(result.delays), MAX_RETRIES)
        self.assertEqual(result.delays[-1].delay, MAX_SECONDS)
        self.assertTrue(math.isfinite(result.total_delay))


class TestSeededJitter(unittest.TestCase):
    def test_delays_match_seeded_generator(self) -> None:
        for mode, floor_ratio in (("full", 0.0), ("equal", 0.5)):
            with self.subTest(mode=mode):
                result = schedule(jitter=mode)
                rng = random.Random(42)
                for item in result.delays:
                    floor = item.ceiling * floor_ratio
                    self.assertEqual(item.delay, floor + (item.ceiling - floor) * rng.random())

    def test_delays_stay_within_bounds(self) -> None:
        for mode, floor_ratio in (("full", 0.0), ("equal", 0.5)):
            for seed in range(50):
                with self.subTest(mode=mode, seed=seed):
                    for item in schedule(jitter=mode, seed=seed).delays:
                        self.assertGreaterEqual(item.delay, item.ceiling * floor_ratio)
                        self.assertLessEqual(item.delay, item.ceiling)
                        self.assertLessEqual(item.ceiling, 10.0)

    def test_capped_retries_remain_spread(self) -> None:
        result = schedule(retries=20)
        self.assertEqual(len(set(delays(result)[4:])), 16)

    def test_same_arguments_give_same_schedule(self) -> None:
        self.assertEqual(schedule(), schedule())

    def test_different_seeds_give_different_delays(self) -> None:
        self.assertNotEqual(delays(schedule(seed=1)), delays(schedule(seed=2)))

    def test_longer_schedule_extends_shorter_one(self) -> None:
        self.assertEqual(schedule(retries=10).delays[:4], schedule(retries=4).delays)

    def test_global_random_state_is_untouched(self) -> None:
        state = random.getstate()
        schedule()
        self.assertEqual(random.getstate(), state)

    def test_defaults(self) -> None:
        result = compute_retry_schedule(retries=1, base_delay=1, max_delay=2)
        self.assertEqual((result.multiplier, result.jitter, result.seed), (2.0, "full", 0))


class TestResultTypes(unittest.TestCase):
    def test_to_dict_is_json_serializable(self) -> None:
        data = json.loads(json.dumps(schedule(retries=2, jitter="none").to_dict()))
        self.assertEqual(
            data,
            {
                "base_delay": 1.0,
                "multiplier": 2.0,
                "max_delay": 10.0,
                "jitter": "none",
                "seed": 42,
                "total_delay": 3.0,
                "delays": [
                    {"retry": 1, "ceiling": 1.0, "delay": 1.0},
                    {"retry": 2, "ceiling": 2.0, "delay": 2.0},
                ],
            },
        )

    def test_results_are_immutable(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            RetryDelay(1, 1.0, 1.0).delay = 2.0


class TestInvalidInput(unittest.TestCase):
    def assert_rejected(self, error: type[Exception], name: str, *values: object) -> None:
        for value in values:
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(error, name):
                    schedule(**{name: value})

    def test_wrong_types(self) -> None:
        for name in ("retries", "seed"):
            self.assert_rejected(TypeError, name, 1.5, "1", None, True)
        for name in ("base_delay", "max_delay", "multiplier"):
            self.assert_rejected(TypeError, name, "1", None, True)
        self.assert_rejected(TypeError, "jitter", None, 1)

    def test_out_of_range_values(self) -> None:
        self.assert_rejected(ValueError, "retries", -1, MAX_RETRIES + 1)
        self.assert_rejected(ValueError, "seed", -1)
        non_finite = (math.nan, math.inf, -math.inf, 10**400)
        for name in ("base_delay", "max_delay"):
            self.assert_rejected(ValueError, name, -0.1, MAX_SECONDS * 2, *non_finite)
        self.assert_rejected(ValueError, "multiplier", 0, 0.5, -2, *non_finite)
        self.assert_rejected(ValueError, "jitter", "", "FULL", "decorrelated")

    def test_max_delay_is_required(self) -> None:
        with self.assertRaises(TypeError):
            compute_retry_schedule(retries=1, base_delay=1)


if __name__ == "__main__":
    unittest.main()
