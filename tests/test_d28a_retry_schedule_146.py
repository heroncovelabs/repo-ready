import dataclasses
import math
import unittest

from repo_ready.d28a_retry_schedule_146 import (
    MAX_ATTEMPTS_LIMIT,
    RetryAttempt,
    RetryPolicy,
    RetrySchedule,
    RetryScheduleError,
    compute_retry_schedule,
    policy_from_mapping,
)


def delays(schedule: RetrySchedule) -> list[float]:
    return [a.delay for a in schedule.attempts]


class TestHappyPath(unittest.TestCase):
    def test_exponential_growth(self) -> None:
        schedule = compute_retry_schedule(RetryPolicy(base_delay=1, max_attempts=4))
        self.assertEqual(delays(schedule), [1.0, 2.0, 4.0, 8.0])
        self.assertEqual([a.attempt for a in schedule.attempts], [1, 2, 3, 4])
        self.assertFalse(schedule.truncated)
        self.assertEqual((schedule.total_low, schedule.total_high), (15.0, 15.0))

    def test_cap_applies(self) -> None:
        policy = RetryPolicy(base_delay=1, max_attempts=5, multiplier=3, max_delay=10)
        self.assertEqual(delays(compute_retry_schedule(policy)), [1.0, 3.0, 9.0, 10.0, 10.0])

    def test_jitter_bounds_and_cumulative(self) -> None:
        policy = RetryPolicy(base_delay=2, max_attempts=3, max_delay=5, jitter=0.5)
        schedule = compute_retry_schedule(policy)
        self.assertEqual(
            schedule.attempts,
            (
                RetryAttempt(1, 2.0, 1.0, 3.0, 3.0),
                RetryAttempt(2, 4.0, 2.0, 5.0, 8.0),
                RetryAttempt(3, 5.0, 2.5, 5.0, 13.0),
            ),
        )
        self.assertEqual(schedule.total_low, 5.5)
        self.assertEqual(schedule.total_high, 13.0)

    def test_full_jitter_low_bound_is_zero(self) -> None:
        schedule = compute_retry_schedule(RetryPolicy(base_delay=1, max_attempts=2, jitter=1))
        self.assertEqual([(a.low, a.high) for a in schedule.attempts], [(0.0, 2.0), (0.0, 4.0)])

    def test_constant_backoff(self) -> None:
        policy = RetryPolicy(base_delay=0.5, max_attempts=3, multiplier=1)
        self.assertEqual(delays(compute_retry_schedule(policy)), [0.5, 0.5, 0.5])

    def test_deterministic(self) -> None:
        policy = RetryPolicy(base_delay=0.1, max_attempts=20, max_delay=30, jitter=0.2, budget=100)
        self.assertEqual(compute_retry_schedule(policy), compute_retry_schedule(policy))

    def test_results_are_frozen(self) -> None:
        schedule = compute_retry_schedule(RetryPolicy(base_delay=1, max_attempts=1))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.truncated = True  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.attempts[0].delay = 9.0  # type: ignore[misc]


class TestBudget(unittest.TestCase):
    def test_truncates_when_worst_case_exceeds_budget(self) -> None:
        policy = RetryPolicy(base_delay=1, max_attempts=10, budget=10)
        schedule = compute_retry_schedule(policy)
        self.assertEqual(delays(schedule), [1.0, 2.0, 4.0])
        self.assertTrue(schedule.truncated)
        self.assertLessEqual(schedule.total_high, 10)

    def test_budget_uses_jitter_high_bound(self) -> None:
        policy = RetryPolicy(base_delay=1, max_attempts=3, jitter=0.5, budget=4.5)
        schedule = compute_retry_schedule(policy)
        self.assertEqual(delays(schedule), [1.0, 2.0])
        self.assertTrue(schedule.truncated)

    def test_exact_budget_fits(self) -> None:
        schedule = compute_retry_schedule(RetryPolicy(base_delay=1, max_attempts=3, budget=7))
        self.assertEqual(len(schedule.attempts), 3)
        self.assertFalse(schedule.truncated)

    def test_zero_budget_drops_everything(self) -> None:
        schedule = compute_retry_schedule(RetryPolicy(base_delay=1, max_attempts=3, budget=0))
        self.assertEqual(schedule.attempts, ())
        self.assertTrue(schedule.truncated)
        self.assertEqual(schedule.total_high, 0.0)

    def test_zero_delays_fit_zero_budget(self) -> None:
        schedule = compute_retry_schedule(RetryPolicy(base_delay=0, max_attempts=3, budget=0))
        self.assertEqual(delays(schedule), [0.0, 0.0, 0.0])
        self.assertFalse(schedule.truncated)


class TestEdgeCases(unittest.TestCase):
    def test_zero_attempts_is_empty(self) -> None:
        schedule = compute_retry_schedule(RetryPolicy(base_delay=1, max_attempts=0))
        self.assertEqual(schedule, RetrySchedule((), truncated=False))
        self.assertEqual((schedule.total_low, schedule.total_high), (0.0, 0.0))

    def test_max_delay_equal_to_base(self) -> None:
        policy = RetryPolicy(base_delay=3, max_attempts=3, max_delay=3)
        self.assertEqual(delays(compute_retry_schedule(policy)), [3.0, 3.0, 3.0])

    def test_attempt_limit_without_cap_stays_finite(self) -> None:
        policy = RetryPolicy(base_delay=1, max_attempts=MAX_ATTEMPTS_LIMIT)
        schedule = compute_retry_schedule(policy)
        self.assertEqual(len(schedule.attempts), MAX_ATTEMPTS_LIMIT)
        self.assertEqual(schedule.attempts[-1].delay, 2.0 ** (MAX_ATTEMPTS_LIMIT - 1))
        self.assertTrue(math.isfinite(schedule.total_high))

    def test_attempt_limit_with_cap(self) -> None:
        policy = RetryPolicy(base_delay=1, max_attempts=MAX_ATTEMPTS_LIMIT, max_delay=60)
        schedule = compute_retry_schedule(policy)
        self.assertEqual(schedule.attempts[-1].delay, 60.0)
        self.assertEqual(schedule.attempts[-1].attempt, MAX_ATTEMPTS_LIMIT)


class TestValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **kwargs: object) -> None:
        params: dict[str, object] = {"base_delay": 1, "max_attempts": 3}
        params.update(kwargs)
        with self.assertRaises(RetryScheduleError) as ctx:
            RetryPolicy(**params)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_base_delay(self) -> None:
        self.assert_invalid("base_delay must be >= 0", base_delay=-1)
        self.assert_invalid("base_delay must be a number, got str", base_delay="1")
        self.assert_invalid("base_delay must be a number, got bool", base_delay=True)
        self.assert_invalid("base_delay must be finite", base_delay=math.nan)
        self.assert_invalid("base_delay must be finite", base_delay=math.inf)

    def test_multiplier(self) -> None:
        self.assert_invalid("multiplier must be >= 1", multiplier=0.5)
        self.assert_invalid("multiplier must be a number, got NoneType", multiplier=None)

    def test_max_delay(self) -> None:
        self.assert_invalid("max_delay must be >= base_delay", base_delay=5, max_delay=4)
        self.assert_invalid("max_delay must be finite", max_delay=math.inf)

    def test_jitter(self) -> None:
        self.assert_invalid("jitter must be between 0 and 1", jitter=-0.1)
        self.assert_invalid("jitter must be between 0 and 1", jitter=1.5)

    def test_budget(self) -> None:
        self.assert_invalid("budget must be >= 0", budget=-1)
        self.assert_invalid("budget must be a number, got list", budget=[1])

    def test_max_attempts(self) -> None:
        self.assert_invalid("max_attempts must be an integer, got float", max_attempts=2.0)
        self.assert_invalid("max_attempts must be an integer, got bool", max_attempts=False)
        limit_message = f"max_attempts must be between 0 and {MAX_ATTEMPTS_LIMIT}"
        self.assert_invalid(limit_message, max_attempts=-1)
        self.assert_invalid(limit_message, max_attempts=MAX_ATTEMPTS_LIMIT + 1)

    def test_compute_rejects_non_policy(self) -> None:
        with self.assertRaises(RetryScheduleError) as ctx:
            compute_retry_schedule({"base_delay": 1, "max_attempts": 1})  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "policy must be a RetryPolicy, got dict")


class TestPolicyFromMapping(unittest.TestCase):
    def assert_malformed(self, record: object, message: str) -> None:
        with self.assertRaises(RetryScheduleError) as ctx:
            policy_from_mapping(record)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)

    def test_minimal_record_uses_defaults(self) -> None:
        policy = policy_from_mapping({"base_delay": 1, "max_attempts": 2})
        self.assertEqual(policy, RetryPolicy(base_delay=1, max_attempts=2))

    def test_full_record(self) -> None:
        record = {
            "base_delay": 0.5,
            "multiplier": 3,
            "max_delay": 4,
            "max_attempts": 4,
            "jitter": 0.25,
            "budget": 20,
        }
        schedule = compute_retry_schedule(policy_from_mapping(record))
        self.assertEqual(delays(schedule), [0.5, 1.5, 4.0, 4.0])

    def test_not_a_mapping(self) -> None:
        self.assert_malformed([("base_delay", 1)], "record must be a mapping, got list")
        self.assert_malformed(None, "record must be a mapping, got NoneType")

    def test_empty_record(self) -> None:
        self.assert_malformed({}, "missing required field(s): base_delay, max_attempts")

    def test_unknown_fields_sorted(self) -> None:
        record = {"base_delay": 1, "max_attempts": 1, "zeta": 1, "alpha": 2}
        self.assert_malformed(record, "unknown field(s): alpha, zeta")

    def test_non_string_key(self) -> None:
        self.assert_malformed({"base_delay": 1, "max_attempts": 1, 7: 1}, "unknown field(s): 7")

    def test_malformed_value(self) -> None:
        self.assert_malformed(
            {"base_delay": "fast", "max_attempts": 1}, "base_delay must be a number, got str"
        )


if __name__ == "__main__":
    unittest.main()
