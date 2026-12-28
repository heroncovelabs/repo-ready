import dataclasses
import unittest

from repo_ready.d28f_retry_budget_007 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    STATES,
    BudgetStatus,
    ErrorBudget,
    RequestRecord,
    RetryBudgetTracker,
)


def budget(service="api", ratio=0.5, window=10.0, minimum=1):
    return ErrorBudget(
        service=service,
        max_retry_ratio=ratio,
        window_seconds=window,
        min_requests=minimum,
    )


def rec(service="api", ts=0.0, retry=False):
    return RequestRecord(service=service, timestamp=ts, is_retry=retry)


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget_normalises_numbers(self) -> None:
        b = ErrorBudget("api", 1, 5, 2)
        self.assertEqual(b.max_retry_ratio, 1.0)
        self.assertEqual(b.window_seconds, 5.0)
        self.assertIsInstance(b.window_seconds, float)
        self.assertEqual(b.min_requests, 2)

    def test_ratio_bounds_are_inclusive(self) -> None:
        self.assertEqual(budget(ratio=0.0).max_retry_ratio, 0.0)
        self.assertEqual(budget(ratio=1.0).max_retry_ratio, 1.0)

    def test_ratio_out_of_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(ratio=-0.01)
        with self.assertRaises(ValueError):
            budget(ratio=1.01)

    def test_ratio_non_finite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(ratio=float("nan"))
        with self.assertRaises(ValueError):
            budget(ratio=float("inf"))

    def test_ratio_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(ratio="0.5")
        with self.assertRaises(TypeError):
            budget(ratio=True)
        with self.assertRaises(TypeError):
            budget(ratio=None)

    def test_window_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=0)
        with self.assertRaises(ValueError):
            budget(window=-1.5)

    def test_window_huge_int_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=10**400)

    def test_window_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(window="10")
        with self.assertRaises(TypeError):
            budget(window=False)

    def test_min_requests_must_be_int_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            budget(minimum=0)
        with self.assertRaises(TypeError):
            budget(minimum=1.0)
        with self.assertRaises(TypeError):
            budget(minimum=True)

    def test_service_must_be_non_empty_str(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="")
        with self.assertRaises(ValueError):
            budget(service="   ")
        with self.assertRaises(TypeError):
            budget(service=["api"])
        with self.assertRaises(TypeError):
            budget(service=None)

    def test_budget_is_frozen(self) -> None:
        b = budget()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            b.window_seconds = 3.0  # type: ignore[misc]


class TestRequestRecordValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = rec(ts=3, retry=True)
        self.assertEqual(r.timestamp, 3.0)
        self.assertIsInstance(r.timestamp, float)
        self.assertTrue(r.is_retry)

    def test_timestamp_must_be_finite_real(self) -> None:
        with self.assertRaises(ValueError):
            rec(ts=float("nan"))
        with self.assertRaises(ValueError):
            rec(ts=float("-inf"))
        with self.assertRaises(ValueError):
            rec(ts=10**400)
        with self.assertRaises(TypeError):
            rec(ts="1")
        with self.assertRaises(TypeError):
            rec(ts=True)

    def test_is_retry_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            RequestRecord("api", 0.0, 1)
        with self.assertRaises(TypeError):
            RequestRecord("api", 0.0, None)
        with self.assertRaises(TypeError):
            RequestRecord("api", 0.0, [])

    def test_record_service_checked(self) -> None:
        with self.assertRaises(ValueError):
            RequestRecord("", 0.0, False)
        with self.assertRaises(TypeError):
            RequestRecord(7, 0.0, False)  # type: ignore[arg-type]


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_budgets_allowed(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.snapshot(0), ())

    def test_duplicate_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("a"), budget("a", ratio=0.1)])

    def test_non_budget_entries_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([{"service": "a"}])  # type: ignore[list-item]

    def test_budgets_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker(budget("a"))  # type: ignore[arg-type]


class TestRecording(unittest.TestCase):
    def test_ratio_counts_retries_over_requests(self) -> None:
        t = RetryBudgetTracker([budget(ratio=1.0)])
        t.record(rec(ts=0))
        status = t.record(rec(ts=1, retry=True))
        self.assertIsInstance(status, BudgetStatus)
        self.assertEqual(status.requests, 2)
        self.assertEqual(status.retries, 1)
        self.assertEqual(status.retry_ratio, 0.5)
        self.assertEqual(status.state, CIRCUIT_CLOSED)

    def test_empty_window_has_zero_ratio(self) -> None:
        t = RetryBudgetTracker([budget()])
        status = t.status("api", 0)
        self.assertEqual(status.requests, 0)
        self.assertEqual(status.retry_ratio, 0.0)
        self.assertEqual(status.state, CIRCUIT_CLOSED)

    def test_unknown_service_rejected(self) -> None:
        t = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            t.record(rec(service="db"))
        with self.assertRaises(ValueError):
            t.status("db", 0)

    def test_record_must_be_request_record(self) -> None:
        t = RetryBudgetTracker([budget()])
        with self.assertRaises(TypeError):
            t.record(("api", 0.0, False))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            t.record(None)  # type: ignore[arg-type]

    def test_now_must_be_finite_real(self) -> None:
        t = RetryBudgetTracker([budget()])
        with self.assertRaises(ValueError):
            t.status("api", float("nan"))
        with self.assertRaises(TypeError):
            t.snapshot("0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            t.snapshot(10**400)

    def test_services_are_independent(self) -> None:
        t = RetryBudgetTracker([budget("a", ratio=0.0), budget("b", ratio=0.0)])
        t.record(rec("a", 0, retry=True))
        self.assertEqual(t.status("a", 0).state, CIRCUIT_OPEN)
        self.assertEqual(t.status("b", 0).requests, 0)
        self.assertEqual(t.status("b", 0).state, CIRCUIT_CLOSED)


class TestSlidingWindow(unittest.TestCase):
    def test_old_requests_leave_window_at_boundary(self) -> None:
        # Window is (now - 10, now]: a request at t=0 is gone at t=10.
        t = RetryBudgetTracker([budget(window=10.0, ratio=1.0)])
        t.record(rec(ts=0, retry=True))
        self.assertEqual(t.status("api", 9.999).requests, 1)
        after = t.status("api", 10)
        self.assertEqual(after.requests, 0)
        self.assertEqual(after.retries, 0)

    def test_retry_count_drops_when_retry_expires(self) -> None:
        t = RetryBudgetTracker([budget(window=5.0, ratio=1.0)])
        t.record(rec(ts=0, retry=True))
        t.record(rec(ts=4))
        status = t.record(rec(ts=6))
        self.assertEqual(status.requests, 2)
        self.assertEqual(status.retries, 0)
        self.assertEqual(status.retry_ratio, 0.0)

    def test_status_evaluates_without_recording(self) -> None:
        t = RetryBudgetTracker([budget(window=5.0, ratio=1.0)])
        t.record(rec(ts=0))
        before = t.status("api", 1)
        again = t.status("api", 1)
        self.assertEqual(before, again)
        self.assertEqual(before.requests, 1)


class TestCircuitTransitions(unittest.TestCase):
    def test_opens_when_ratio_exceeds_budget(self) -> None:
        t = RetryBudgetTracker([budget(ratio=0.5, window=100)])
        t.record(rec(ts=0))
        status = t.record(rec(ts=1, retry=True))
        self.assertEqual(status.retry_ratio, 0.5)
        self.assertEqual(status.state, CIRCUIT_CLOSED)  # equal is not above
        status = t.record(rec(ts=2, retry=True))
        self.assertEqual(status.state, CIRCUIT_OPEN)
        self.assertTrue(status.transitioned)
        self.assertTrue(status.exhausted)
        self.assertEqual(status.previous_state, CIRCUIT_CLOSED)

    def test_min_requests_gates_opening(self) -> None:
        t = RetryBudgetTracker([budget(ratio=0.0, window=100, minimum=3)])
        self.assertEqual(t.record(rec(ts=0, retry=True)).state, CIRCUIT_CLOSED)
        self.assertEqual(t.record(rec(ts=1, retry=True)).state, CIRCUIT_CLOSED)
        self.assertEqual(t.record(rec(ts=2, retry=True)).state, CIRCUIT_OPEN)

    def test_closes_when_window_recovers(self) -> None:
        t = RetryBudgetTracker([budget(ratio=0.5, window=10)])
        t.record(rec(ts=0, retry=True))
        self.assertEqual(t.status("api", 0).state, CIRCUIT_OPEN)
        status = t.status("api", 10)
        self.assertEqual(status.state, CIRCUIT_CLOSED)
        self.assertTrue(status.transitioned)
        self.assertEqual(status.previous_state, CIRCUIT_OPEN)

    def test_closes_when_healthy_requests_dilute_ratio(self) -> None:
        t = RetryBudgetTracker([budget(ratio=0.5, window=100)])
        t.record(rec(ts=0, retry=True))
        self.assertEqual(t.status("api", 0).state, CIRCUIT_OPEN)
        first = t.record(rec(ts=1))
        self.assertEqual(first.retry_ratio, 0.5)
        self.assertEqual(first.state, CIRCUIT_CLOSED)
        self.assertTrue(first.transitioned)
        for i in range(2, 4):
            status = t.record(rec(ts=i))
        self.assertEqual(status.retry_ratio, 0.25)
        self.assertEqual(status.state, CIRCUIT_CLOSED)
        self.assertFalse(status.transitioned)

    def test_transitioned_false_when_state_unchanged(self) -> None:
        t = RetryBudgetTracker([budget(ratio=0.0, window=100)])
        t.record(rec(ts=0, retry=True))
        status = t.record(rec(ts=1, retry=True))
        self.assertEqual(status.state, CIRCUIT_OPEN)
        self.assertFalse(status.transitioned)

    def test_deterministic_across_runs(self) -> None:
        events = [(0, False), (1, True), (2, True), (3, False), (12, False)]

        def run():
            t = RetryBudgetTracker([budget(ratio=0.4, window=5)])
            return [t.record(rec(ts=ts, retry=r)) for ts, r in events]

        self.assertEqual(run(), run())
        states = [s.state for s in run()]
        self.assertEqual(states, [CIRCUIT_CLOSED, CIRCUIT_OPEN, CIRCUIT_OPEN, CIRCUIT_OPEN, CIRCUIT_CLOSED])

    def test_states_constant(self) -> None:
        self.assertEqual(STATES, (CIRCUIT_CLOSED, CIRCUIT_OPEN))


class TestMonotonicClock(unittest.TestCase):
    def test_record_before_last_time_rejected(self) -> None:
        t = RetryBudgetTracker([budget()])
        t.record(rec(ts=5))
        with self.assertRaises(ValueError):
            t.record(rec(ts=4))

    def test_status_before_last_time_rejected(self) -> None:
        t = RetryBudgetTracker([budget()])
        t.snapshot(5)
        with self.assertRaises(ValueError):
            t.status("api", 4)

    def test_equal_time_allowed(self) -> None:
        t = RetryBudgetTracker([budget()])
        t.record(rec(ts=5))
        self.assertEqual(t.record(rec(ts=5)).requests, 2)

    def test_rejected_record_leaves_state_untouched(self) -> None:
        t = RetryBudgetTracker([budget(ratio=0.0)])
        t.record(rec(ts=5))
        with self.assertRaises(ValueError):
            t.record(rec(ts=1, retry=True))
        self.assertEqual(t.status("api", 5).requests, 1)
        self.assertEqual(t.status("api", 5).retries, 0)


class TestSnapshot(unittest.TestCase):
    def test_sorted_by_service_name(self) -> None:
        t = RetryBudgetTracker([budget("zeta"), budget("alpha"), budget("mid")])
        names = [s.service for s in t.snapshot(0)]
        self.assertEqual(names, ["alpha", "mid", "zeta"])

    def test_snapshot_reports_each_service(self) -> None:
        t = RetryBudgetTracker([budget("a", ratio=0.0), budget("b", ratio=1.0)])
        t.record(rec("a", 0, retry=True))
        result = {s.service: s for s in t.snapshot(0)}
        self.assertEqual(result["a"].state, CIRCUIT_OPEN)
        self.assertEqual(result["b"].state, CIRCUIT_CLOSED)
        self.assertEqual(result["b"].requests, 0)

    def test_snapshot_returns_tuple(self) -> None:
        t = RetryBudgetTracker([budget()])
        self.assertIsInstance(t.snapshot(0), tuple)

    def test_status_immutable(self) -> None:
        t = RetryBudgetTracker([budget()])
        s = t.status("api", 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.state = CIRCUIT_OPEN  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
