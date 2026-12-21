import math
import unittest

from repo_ready.bot_bridge_polling_jitter_scheduler import (
    TERMINAL_STATUSES,
    PollingPolicy,
    PollingScheduleError,
    backoff_delay,
    backoff_schedule,
    base_delay,
    is_terminal,
    jitter_unit,
    next_poll_delay,
)

PUBLIC_JOB = "public repo/graded-job-001"
PRIVATE_JOB = "private repo/graded-job-002"


class TestPollingPolicy(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        policy = PollingPolicy()
        self.assertEqual(policy.base_s, 1.0)
        self.assertEqual(policy.max_attempts, 20)

    def test_rejects_invalid_values(self) -> None:
        cases = [
            {"base_s": 0},
            {"base_s": -1.0},
            {"base_s": math.nan},
            {"base_s": "1"},
            {"base_s": True},
            {"multiplier": 0.5},
            {"multiplier": math.inf},
            {"max_s": 0.5},
            {"jitter_ratio": -0.1},
            {"jitter_ratio": 1.0},
            {"max_attempts": 0},
            {"max_attempts": 2.0},
            {"max_attempts": True},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(PollingScheduleError):
                    PollingPolicy(**kwargs)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            PollingPolicy(base_s=-1)


class TestJitterUnit(unittest.TestCase):
    def test_is_deterministic_and_in_range(self) -> None:
        for attempt in range(50):
            value = jitter_unit(PUBLIC_JOB, attempt)
            self.assertEqual(value, jitter_unit(PUBLIC_JOB, attempt))
            self.assertGreaterEqual(value, 0.0)
            self.assertLess(value, 1.0)

    def test_varies_by_job_and_attempt(self) -> None:
        self.assertNotEqual(jitter_unit(PUBLIC_JOB, 0), jitter_unit(PRIVATE_JOB, 0))
        self.assertNotEqual(jitter_unit(PUBLIC_JOB, 0), jitter_unit(PUBLIC_JOB, 1))

    def test_rejects_invalid_inputs(self) -> None:
        cases = [
            ("", 0),
            ("   ", 0),
            (None, 0),
            ("job", -1),
            ("job", 1.5),
            ("job", False),
        ]
        for job_key, attempt in cases:
            with self.subTest(job_key=job_key, attempt=attempt):
                with self.assertRaises(PollingScheduleError):
                    jitter_unit(job_key, attempt)  # type: ignore[arg-type]


class TestBaseDelay(unittest.TestCase):
    def test_grows_exponentially_then_caps(self) -> None:
        policy = PollingPolicy(base_s=1.0, multiplier=2.0, max_s=10.0)
        delays = [base_delay(policy, attempt) for attempt in range(6)]
        self.assertEqual(delays, [1.0, 2.0, 4.0, 8.0, 10.0, 10.0])

    def test_constant_when_multiplier_is_one(self) -> None:
        policy = PollingPolicy(base_s=3.0, multiplier=1.0, max_s=30.0)
        self.assertEqual(base_delay(policy, 0), 3.0)
        self.assertEqual(base_delay(policy, 1000), 3.0)

    def test_huge_attempt_does_not_overflow(self) -> None:
        policy = PollingPolicy(base_s=0.5, multiplier=3.0, max_s=120.0)
        self.assertEqual(base_delay(policy, 10**9), 120.0)

    def test_max_equal_to_base(self) -> None:
        policy = PollingPolicy(base_s=5.0, max_s=5.0)
        self.assertEqual(base_delay(policy, 0), 5.0)
        self.assertEqual(base_delay(policy, 3), 5.0)

    def test_rejects_negative_attempt(self) -> None:
        with self.assertRaises(PollingScheduleError):
            base_delay(PollingPolicy(), -1)


class TestBackoffDelay(unittest.TestCase):
    def test_zero_jitter_matches_base_delay(self) -> None:
        policy = PollingPolicy(jitter_ratio=0.0, max_s=10.0)
        for attempt in range(8):
            self.assertEqual(
                backoff_delay(policy, PUBLIC_JOB, attempt), base_delay(policy, attempt)
            )

    def test_jitter_stays_within_bounds(self) -> None:
        policy = PollingPolicy(base_s=1.0, multiplier=2.0, max_s=60.0, jitter_ratio=0.25)
        for job_key in (PUBLIC_JOB, PRIVATE_JOB):
            for attempt in range(30):
                raw = base_delay(policy, attempt)
                delay = backoff_delay(policy, job_key, attempt)
                self.assertGreaterEqual(delay, raw * 0.75)
                self.assertLessEqual(delay, min(raw * 1.25, policy.max_s))

    def test_matches_formula(self) -> None:
        policy = PollingPolicy(base_s=2.0, multiplier=2.0, max_s=100.0, jitter_ratio=0.5)
        unit = jitter_unit(PRIVATE_JOB, 2)
        expected = 8.0 * (0.5 + unit)
        self.assertAlmostEqual(backoff_delay(policy, PRIVATE_JOB, 2), expected)

    def test_different_jobs_are_spread_apart(self) -> None:
        policy = PollingPolicy()
        self.assertNotEqual(
            backoff_delay(policy, PUBLIC_JOB, 3), backoff_delay(policy, PRIVATE_JOB, 3)
        )


class TestBackoffSchedule(unittest.TestCase):
    def test_length_and_determinism(self) -> None:
        policy = PollingPolicy(max_attempts=7)
        schedule = backoff_schedule(policy, PUBLIC_JOB)
        self.assertEqual(len(schedule), 7)
        self.assertEqual(schedule, backoff_schedule(policy, PUBLIC_JOB))
        self.assertEqual(
            schedule,
            tuple(backoff_delay(policy, PUBLIC_JOB, n) for n in range(7)),
        )

    def test_all_delays_positive_and_capped(self) -> None:
        policy = PollingPolicy(max_s=30.0, max_attempts=40)
        for delay in backoff_schedule(policy, PRIVATE_JOB):
            self.assertGreater(delay, 0.0)
            self.assertLessEqual(delay, 30.0)

    def test_rejects_blank_job_key(self) -> None:
        with self.assertRaises(PollingScheduleError):
            backoff_schedule(PollingPolicy(), "")


class TestTerminalStatus(unittest.TestCase):
    def test_terminal_statuses(self) -> None:
        for status in TERMINAL_STATUSES:
            self.assertTrue(is_terminal(status))
        self.assertTrue(is_terminal("  Succeeded "))

    def test_non_terminal_statuses(self) -> None:
        for status in ("queued", "running", "pending"):
            self.assertFalse(is_terminal(status))

    def test_rejects_invalid_status(self) -> None:
        for status in ("", "  ", None, 3):
            with self.subTest(status=status):
                with self.assertRaises(PollingScheduleError):
                    is_terminal(status)  # type: ignore[arg-type]


class TestNextPollDelay(unittest.TestCase):
    def test_running_job_gets_backoff_delay(self) -> None:
        policy = PollingPolicy()
        self.assertEqual(
            next_poll_delay(policy, PUBLIC_JOB, 2, "running"),
            backoff_delay(policy, PUBLIC_JOB, 2),
        )

    def test_terminal_job_stops(self) -> None:
        self.assertIsNone(next_poll_delay(PollingPolicy(), PUBLIC_JOB, 0, "failed"))

    def test_attempt_budget_exhausted_stops(self) -> None:
        policy = PollingPolicy(max_attempts=3)
        self.assertIsNotNone(next_poll_delay(policy, PRIVATE_JOB, 2, "running"))
        self.assertIsNone(next_poll_delay(policy, PRIVATE_JOB, 3, "running"))

    def test_polling_loop_simulation(self) -> None:
        policy = PollingPolicy(max_attempts=10)
        statuses = ["queued", "running", "running", "succeeded"]
        waits = []
        for attempt, status in enumerate(statuses):
            delay = next_poll_delay(policy, PUBLIC_JOB, attempt, status)
            if delay is None:
                break
            waits.append(delay)
        self.assertEqual(tuple(waits), backoff_schedule(policy, PUBLIC_JOB)[:3])

    def test_rejects_invalid_inputs(self) -> None:
        policy = PollingPolicy()
        with self.assertRaises(PollingScheduleError):
            next_poll_delay(policy, "", 0, "succeeded")
        with self.assertRaises(PollingScheduleError):
            next_poll_delay(policy, PUBLIC_JOB, -1, "running")
        with self.assertRaises(PollingScheduleError):
            next_poll_delay(policy, PUBLIC_JOB, 0, "")


if __name__ == "__main__":
    unittest.main()
