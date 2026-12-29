import unittest

from repo_ready.d29a_retry_budget_107 import (
    CIRCUIT_STATES,
    CircuitSnapshot,
    ErrorBudget,
    RetryAttempt,
    RetryBudgetTracker,
)


def budget(service: str = "api", **overrides: object) -> ErrorBudget:
    params: dict[str, object] = {
        "max_retry_ratio": 0.5,
        "window_seconds": 10,
        "min_attempts": 2,
        "cooldown_seconds": 5,
    }
    params.update(overrides)
    return ErrorBudget(service=service, **params)  # type: ignore[arg-type]


def attempt(ts: float, *, retry: bool = False, ok: bool = True, service: str = "api") -> RetryAttempt:
    return RetryAttempt(service=service, timestamp=ts, is_retry=retry, succeeded=ok)


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget_normalizes_numbers_to_float(self) -> None:
        b = ErrorBudget(service="api", max_retry_ratio=1, window_seconds=3)
        self.assertIsInstance(b.max_retry_ratio, float)
        self.assertIsInstance(b.window_seconds, float)
        self.assertEqual(b.cooldown_seconds, 0.0)
        self.assertEqual(b.min_attempts, 1)

    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=3)  # type: ignore[arg-type]

    def test_service_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="   ")

    def test_ratio_must_be_real(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio="0.5")
        with self.assertRaises(TypeError):
            budget(max_retry_ratio=True)

    def test_ratio_must_be_within_unit_interval(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=-0.1)
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=1.01)

    def test_ratio_boundaries_are_accepted(self) -> None:
        self.assertEqual(budget(max_retry_ratio=0).max_retry_ratio, 0.0)
        self.assertEqual(budget(max_retry_ratio=1).max_retry_ratio, 1.0)

    def test_ratio_nan_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("nan"))

    def test_window_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=0)
        with self.assertRaises(ValueError):
            budget(window_seconds=-1)

    def test_window_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=float("inf"))

    def test_huge_int_window_raises_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=10**400)

    def test_min_attempts_must_be_int_at_least_one(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_attempts=2.0)
        with self.assertRaises(TypeError):
            budget(min_attempts=True)
        with self.assertRaises(ValueError):
            budget(min_attempts=0)

    def test_cooldown_zero_allowed_negative_rejected(self) -> None:
        self.assertEqual(budget(cooldown_seconds=0).cooldown_seconds, 0.0)
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-1)
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=None)


class TestRetryAttemptValidation(unittest.TestCase):
    def test_valid_attempt_normalizes_timestamp(self) -> None:
        a = RetryAttempt(service="api", timestamp=4, is_retry=True, succeeded=False)
        self.assertEqual(a.timestamp, 4.0)
        self.assertIsInstance(a.timestamp, float)

    def test_timestamp_must_be_non_negative(self) -> None:
        with self.assertRaises(ValueError):
            attempt(-1)

    def test_timestamp_rejects_nan_and_inf(self) -> None:
        with self.assertRaises(ValueError):
            attempt(float("nan"))
        with self.assertRaises(ValueError):
            attempt(float("inf"))

    def test_timestamp_rejects_huge_int_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            attempt(10**400)

    def test_timestamp_rejects_bool_and_str(self) -> None:
        with self.assertRaises(TypeError):
            attempt(True)
        with self.assertRaises(TypeError):
            attempt("1")  # type: ignore[arg-type]

    def test_retry_flag_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service="api", timestamp=1, is_retry=1, succeeded=True)  # type: ignore[arg-type]

    def test_succeeded_flag_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service="api", timestamp=1, is_retry=False, succeeded=[])  # type: ignore[arg-type]

    def test_attempt_service_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            RetryAttempt(service="", timestamp=1, is_retry=False, succeeded=True)


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_budgets_allowed(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.services, ())
        self.assertEqual(tracker.snapshots(0), ())

    def test_services_are_sorted(self) -> None:
        tracker = RetryBudgetTracker([budget("zeta"), budget("alpha"), budget("mid")])
        self.assertEqual(tracker.services, ("alpha", "mid", "zeta"))

    def test_budgets_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker(42)  # type: ignore[arg-type]

    def test_string_budgets_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker("api")  # type: ignore[arg-type]

    def test_budget_entries_must_be_error_budget(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([{"service": "api"}])  # type: ignore[list-item]

    def test_duplicate_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("api"), budget("api", max_retry_ratio=0.1)])


class TestTrackerRecording(unittest.TestCase):
    def test_unknown_service_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            tracker.record(attempt(1, service="db"))

    def test_record_requires_retry_attempt_instance(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(TypeError):
            tracker.record(("api", 1))  # type: ignore[arg-type]

    def test_timestamps_must_not_decrease(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        tracker.record(attempt(5))
        with self.assertRaises(ValueError):
            tracker.record(attempt(4))

    def test_equal_timestamps_are_allowed(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        tracker.record(attempt(5))
        snap = tracker.record(attempt(5))
        self.assertEqual(snap.attempts, 2)

    def test_retry_ratio_counts_retries_over_attempts(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=1)])
        tracker.record(attempt(1))
        tracker.record(attempt(2, retry=True))
        snap = tracker.record(attempt(3, retry=True))
        self.assertEqual((snap.attempts, snap.retries), (3, 2))
        self.assertAlmostEqual(snap.retry_ratio, 2 / 3)

    def test_empty_window_has_zero_ratio(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        snap = tracker.snapshot("api", 0)
        self.assertEqual((snap.attempts, snap.retries, snap.retry_ratio), (0, 0, 0.0))
        self.assertEqual(snap.state, "closed")
        self.assertIsNone(snap.opened_at)

    def test_window_boundary_is_exclusive_at_start(self) -> None:
        # window_seconds=10: at now=10 the attempt at t=0 is outside (0, 10].
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=1, window_seconds=10)])
        tracker.record(attempt(0, retry=True))
        snap = tracker.record(attempt(10))
        self.assertEqual(snap.attempts, 1)
        self.assertEqual(snap.retries, 0)

    def test_attempt_just_inside_window_is_kept(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=1, window_seconds=10)])
        tracker.record(attempt(0, retry=True))
        snap = tracker.record(attempt(9.999))
        self.assertEqual(snap.attempts, 2)

    def test_services_are_isolated(self) -> None:
        tracker = RetryBudgetTracker([budget("api", min_attempts=1), budget("db", min_attempts=1)])
        tracker.record(attempt(1, retry=True, ok=False, service="api"))
        self.assertEqual(tracker.snapshot("db", 1).state, "closed")
        self.assertEqual(tracker.snapshot("db", 1).attempts, 0)


class TestCircuitTransitions(unittest.TestCase):
    def test_opens_when_ratio_exceeds_budget(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.5, min_attempts=2)])
        tracker.record(attempt(1))
        tracker.record(attempt(2, retry=True))
        snap = tracker.record(attempt(3, retry=True, ok=False))
        self.assertEqual(snap.state, "open")
        self.assertEqual(snap.opened_at, 3.0)

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.5, min_attempts=2)])
        tracker.record(attempt(1))
        snap = tracker.record(attempt(2, retry=True))
        self.assertEqual(snap.retry_ratio, 0.5)
        self.assertEqual(snap.state, "closed")

    def test_min_attempts_gates_opening(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.0, min_attempts=3)])
        self.assertEqual(tracker.record(attempt(1, retry=True)).state, "closed")
        self.assertEqual(tracker.record(attempt(2, retry=True)).state, "closed")
        self.assertEqual(tracker.record(attempt(3, retry=True)).state, "open")

    def test_zero_budget_opens_on_first_retry_with_min_one(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.0, min_attempts=1)])
        self.assertEqual(tracker.record(attempt(1)).state, "closed")
        self.assertEqual(tracker.record(attempt(2, retry=True)).state, "open")

    def test_open_refuses_retries_until_cooldown(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.0, min_attempts=1, cooldown_seconds=5)])
        tracker.record(attempt(0, retry=True))
        self.assertFalse(tracker.allow_retry("api", 4.999))
        self.assertEqual(tracker.snapshot("api", 4.999).state, "open")

    def test_cooldown_moves_open_to_half_open(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.0, min_attempts=1, cooldown_seconds=5)])
        tracker.record(attempt(0, retry=True))
        self.assertTrue(tracker.allow_retry("api", 5))
        self.assertEqual(tracker.snapshot("api", 5).state, "half_open")

    def test_half_open_success_closes_and_clears_window(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.0, min_attempts=1, cooldown_seconds=5)])
        tracker.record(attempt(0, retry=True, ok=False))
        snap = tracker.record(attempt(6, retry=True, ok=True))
        self.assertEqual(snap.state, "closed")
        self.assertIsNone(snap.opened_at)
        self.assertEqual(snap.attempts, 0)

    def test_half_open_failure_reopens_with_new_timestamp(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.0, min_attempts=1, cooldown_seconds=5)])
        tracker.record(attempt(0, retry=True))
        snap = tracker.record(attempt(6, retry=True, ok=False))
        self.assertEqual(snap.state, "open")
        self.assertEqual(snap.opened_at, 6.0)
        self.assertFalse(tracker.allow_retry("api", 10.9))

    def test_half_open_ignores_non_retry_attempts(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.0, min_attempts=1, cooldown_seconds=5)])
        tracker.record(attempt(0, retry=True))
        snap = tracker.record(attempt(6, retry=False, ok=True))
        self.assertEqual(snap.state, "half_open")

    def test_half_open_success_does_not_retrip_on_old_retries(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.5, min_attempts=2, cooldown_seconds=5)])
        tracker.record(attempt(0))
        tracker.record(attempt(1, retry=True))
        tracker.record(attempt(2, retry=True, ok=False))
        self.assertEqual(tracker.snapshot("api", 2).state, "open")
        tracker.record(attempt(7, retry=True, ok=True))
        snap = tracker.record(attempt(8))
        self.assertEqual(snap.state, "closed")

    def test_zero_cooldown_half_opens_immediately(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.0, min_attempts=1, cooldown_seconds=0)])
        tracker.record(attempt(0, retry=True))
        self.assertTrue(tracker.allow_retry("api", 0))
        self.assertEqual(tracker.snapshot("api", 0).state, "half_open")

    def test_allow_retry_true_when_closed(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        self.assertTrue(tracker.allow_retry("api", 0))

    def test_old_retries_age_out_and_keep_circuit_closed(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.5, min_attempts=2, window_seconds=10)])
        tracker.record(attempt(0, retry=True))
        snap = tracker.record(attempt(20))
        self.assertEqual(snap.state, "closed")
        self.assertEqual(snap.retries, 0)

    def test_states_constant_lists_all_states(self) -> None:
        self.assertEqual(CIRCUIT_STATES, ("closed", "half_open", "open"))


class TestTrackerQueries(unittest.TestCase):
    def test_allow_retry_unknown_service_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            tracker.allow_retry("db", 0)

    def test_allow_retry_validates_now(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(TypeError):
            tracker.allow_retry("api", None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.allow_retry("api", float("nan"))

    def test_snapshot_unknown_service_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            tracker.snapshot("db", 0)

    def test_snapshot_rejects_time_going_backwards(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        tracker.snapshot("api", 5)
        with self.assertRaises(ValueError):
            tracker.snapshot("api", 4)

    def test_allow_retry_rejects_time_going_backwards(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        tracker.record(attempt(5))
        with self.assertRaises(ValueError):
            tracker.allow_retry("api", 1)

    def test_snapshots_sorted_by_service(self) -> None:
        tracker = RetryBudgetTracker([budget("zeta"), budget("alpha")])
        names = [s.service for s in tracker.snapshots(0)]
        self.assertEqual(names, ["alpha", "zeta"])
        self.assertTrue(all(isinstance(s, CircuitSnapshot) for s in tracker.snapshots(0)))

    def test_snapshot_reports_budget_ratio(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.25)])
        self.assertEqual(tracker.snapshot("api", 0).max_retry_ratio, 0.25)

    def test_same_inputs_give_same_outputs(self) -> None:
        def run() -> list[CircuitSnapshot]:
            tracker = RetryBudgetTracker([budget("b"), budget("a", max_retry_ratio=0.0, min_attempts=1)])
            tracker.record(attempt(1, retry=True, service="a"))
            tracker.record(attempt(2, service="b"))
            return list(tracker.snapshots(3))

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
