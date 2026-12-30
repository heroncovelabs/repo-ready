import dataclasses
import unittest

from repo_ready.d30b_retry_budget_067 import (
    CIRCUIT_STATES,
    AttemptRecord,
    ErrorBudget,
    RetryBudgetTracker,
    ServiceStatus,
)


def budget(service: str = "payments", **overrides) -> ErrorBudget:
    values = {
        "service": service,
        "max_retry_ratio": 0.5,
        "window_seconds": 10.0,
        "min_requests": 4,
        "cooldown_seconds": 5.0,
    }
    values.update(overrides)
    return ErrorBudget(**values)


def attempt(service: str, ts: float, retry: bool = False) -> AttemptRecord:
    return AttemptRecord(service=service, timestamp=ts, retry=retry)


def by_name(statuses: tuple[ServiceStatus, ...]) -> dict[str, ServiceStatus]:
    return {s.service: s for s in statuses}


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget_is_frozen(self) -> None:
        b = budget()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            b.service = "other"  # type: ignore[misc]

    def test_integer_values_are_accepted(self) -> None:
        b = ErrorBudget(service="s", max_retry_ratio=1, window_seconds=3,
                        min_requests=1, cooldown_seconds=0)
        self.assertEqual(b.max_retry_ratio, 1)

    def test_service_must_be_non_empty_str(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=5)
        with self.assertRaises(TypeError):
            budget(service=["a"])
        with self.assertRaises(ValueError):
            budget(service="")

    def test_max_retry_ratio_type_and_range(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio="0.5")
        with self.assertRaises(TypeError):
            budget(max_retry_ratio=True)
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=-0.01)
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=1.01)
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("nan"))

    def test_max_retry_ratio_boundaries_allowed(self) -> None:
        self.assertEqual(budget(max_retry_ratio=0.0).max_retry_ratio, 0.0)
        self.assertEqual(budget(max_retry_ratio=1.0).max_retry_ratio, 1.0)

    def test_window_seconds_must_be_positive_finite(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=0)
        with self.assertRaises(ValueError):
            budget(window_seconds=-1.0)
        with self.assertRaises(ValueError):
            budget(window_seconds=float("inf"))
        with self.assertRaises(TypeError):
            budget(window_seconds=None)
        with self.assertRaises(ValueError):
            budget(window_seconds=10 ** 400)

    def test_min_requests_must_be_int_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)
        with self.assertRaises(TypeError):
            budget(min_requests=2.0)
        with self.assertRaises(TypeError):
            budget(min_requests=True)
        with self.assertRaises(TypeError):
            budget(min_requests="4")

    def test_cooldown_must_be_finite_and_non_negative(self) -> None:
        self.assertEqual(budget(cooldown_seconds=0).cooldown_seconds, 0)
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-0.5)
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=float("nan"))
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=False)


class TestAttemptRecordValidation(unittest.TestCase):
    def test_valid_record_is_frozen(self) -> None:
        r = attempt("payments", 1.5, True)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.retry = False  # type: ignore[misc]

    def test_service_checked(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service=None, timestamp=0, retry=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AttemptRecord(service="", timestamp=0, retry=False)

    def test_timestamp_must_be_finite_real(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="s", timestamp="1", retry=False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            AttemptRecord(service="s", timestamp=True, retry=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AttemptRecord(service="s", timestamp=float("inf"), retry=False)
        with self.assertRaises(ValueError):
            AttemptRecord(service="s", timestamp=10 ** 400, retry=False)

    def test_retry_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="s", timestamp=0, retry=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            AttemptRecord(service="s", timestamp=0, retry=None)  # type: ignore[arg-type]


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_budgets_allowed(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.evaluate(0), ())

    def test_budgets_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker(budget())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker("payments")  # type: ignore[arg-type]

    def test_budget_items_must_be_error_budgets(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([budget(), {"service": "x"}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            RetryBudgetTracker([None])  # type: ignore[list-item]

    def test_duplicate_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("a"), budget("a", min_requests=9)])

    def test_list_of_lists_item_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([[budget()]])  # type: ignore[list-item]


class TestRecordValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = RetryBudgetTracker([budget("a")])

    def test_record_must_be_attempt_record(self) -> None:
        with self.assertRaises(TypeError):
            self.tracker.record(("a", 1.0, False))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.tracker.record(None)  # type: ignore[arg-type]

    def test_unknown_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.record(attempt("unknown", 1.0))

    def test_valid_record_accepted(self) -> None:
        self.tracker.record(attempt("a", 1.0))
        self.assertEqual(self.tracker.evaluate(1.0)[0].window_attempts, 1)


class TestEvaluateValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = RetryBudgetTracker([budget("a")])

    def test_now_must_be_finite_real(self) -> None:
        with self.assertRaises(TypeError):
            self.tracker.evaluate("1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.tracker.evaluate(False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.tracker.evaluate(float("nan"))
        with self.assertRaises(ValueError):
            self.tracker.evaluate(10 ** 400)

    def test_now_must_not_go_backwards(self) -> None:
        self.tracker.evaluate(10.0)
        self.tracker.evaluate(10.0)
        with self.assertRaises(ValueError):
            self.tracker.evaluate(9.9)


class TestWindowAndRatio(unittest.TestCase):
    def test_empty_window_reports_zero_ratio_and_closed(self) -> None:
        tracker = RetryBudgetTracker([budget("a")])
        (status,) = tracker.evaluate(0.0)
        self.assertEqual(status.state, "closed")
        self.assertEqual(status.window_attempts, 0)
        self.assertEqual(status.window_retries, 0)
        self.assertEqual(status.retry_ratio, 0.0)
        self.assertIsNone(status.opened_at)
        self.assertIsNone(status.half_open_since)

    def test_ratio_counts_retries_over_attempts(self) -> None:
        tracker = RetryBudgetTracker([budget("a", min_requests=10)])
        for ts, retry in [(1, False), (2, True), (3, False), (4, True)]:
            tracker.record(attempt("a", ts, retry))
        (status,) = tracker.evaluate(5.0)
        self.assertEqual(status.window_attempts, 4)
        self.assertEqual(status.window_retries, 2)
        self.assertEqual(status.retry_ratio, 0.5)

    def test_window_boundary_is_left_open(self) -> None:
        # window of 10s at now=10: attempt at t=0 is outside, t=0.5 is inside.
        tracker = RetryBudgetTracker([budget("a", window_seconds=10.0, min_requests=10)])
        tracker.record(attempt("a", 0.0, True))
        tracker.record(attempt("a", 0.5, False))
        (status,) = tracker.evaluate(10.0)
        self.assertEqual(status.window_attempts, 1)
        self.assertEqual(status.window_retries, 0)

    def test_attempt_at_now_is_inside_window(self) -> None:
        tracker = RetryBudgetTracker([budget("a", min_requests=10)])
        tracker.record(attempt("a", 10.0, True))
        (status,) = tracker.evaluate(10.0)
        self.assertEqual(status.window_attempts, 1)
        self.assertEqual(status.retry_ratio, 1.0)

    def test_future_attempts_ignored_until_their_time(self) -> None:
        tracker = RetryBudgetTracker([budget("a", min_requests=10)])
        tracker.record(attempt("a", 20.0, True))
        (status,) = tracker.evaluate(5.0)
        self.assertEqual(status.window_attempts, 0)
        (status,) = tracker.evaluate(20.0)
        self.assertEqual(status.window_attempts, 1)

    def test_out_of_order_records_are_counted(self) -> None:
        tracker = RetryBudgetTracker([budget("a", min_requests=10)])
        tracker.record(attempt("a", 5.0, True))
        tracker.record(attempt("a", 1.0, False))
        (status,) = tracker.evaluate(6.0)
        self.assertEqual(status.window_attempts, 2)
        self.assertEqual(status.window_retries, 1)

    def test_old_attempts_slide_out(self) -> None:
        tracker = RetryBudgetTracker([budget("a", window_seconds=5.0, min_requests=10)])
        tracker.record(attempt("a", 1.0, True))
        tracker.record(attempt("a", 4.0, False))
        tracker.record(attempt("a", 6.0, True))
        (status,) = tracker.evaluate(6.0)
        self.assertEqual((status.window_attempts, status.window_retries), (2, 1))
        (status,) = tracker.evaluate(9.5)
        self.assertEqual((status.window_attempts, status.window_retries), (1, 1))

    def test_empty_inputs_for_no_budgets_and_no_records(self) -> None:
        self.assertEqual(RetryBudgetTracker([]).evaluate(1.0), ())


class TestCircuitTransitions(unittest.TestCase):
    def test_closed_opens_when_ratio_exceeds_budget(self) -> None:
        tracker = RetryBudgetTracker([budget("a", max_retry_ratio=0.5, min_requests=4)])
        for ts, retry in [(1, False), (2, True), (3, True), (4, True)]:
            tracker.record(attempt("a", ts, retry))
        (status,) = tracker.evaluate(4.0)
        self.assertEqual(status.state, "open")
        self.assertEqual(status.opened_at, 4.0)
        self.assertEqual(status.retry_ratio, 0.75)

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        tracker = RetryBudgetTracker([budget("a", max_retry_ratio=0.5, min_requests=4)])
        for ts, retry in [(1, False), (2, True), (3, False), (4, True)]:
            tracker.record(attempt("a", ts, retry))
        (status,) = tracker.evaluate(4.0)
        self.assertEqual(status.state, "closed")

    def test_min_requests_gates_tripping(self) -> None:
        tracker = RetryBudgetTracker([budget("a", max_retry_ratio=0.5, min_requests=4)])
        for ts in (1, 2, 3):
            tracker.record(attempt("a", ts, True))
        (status,) = tracker.evaluate(3.0)
        self.assertEqual(status.state, "closed")
        self.assertEqual(status.retry_ratio, 1.0)

    def test_zero_budget_opens_on_first_retry(self) -> None:
        tracker = RetryBudgetTracker([budget("a", max_retry_ratio=0.0, min_requests=1)])
        tracker.record(attempt("a", 1.0, True))
        (status,) = tracker.evaluate(1.0)
        self.assertEqual(status.state, "open")

    def test_open_waits_for_cooldown_then_half_opens(self) -> None:
        tracker = RetryBudgetTracker(
            [budget("a", max_retry_ratio=0.0, min_requests=1, cooldown_seconds=5.0)]
        )
        tracker.record(attempt("a", 1.0, True))
        tracker.evaluate(1.0)
        (status,) = tracker.evaluate(5.9)
        self.assertEqual(status.state, "open")
        (status,) = tracker.evaluate(6.0)
        self.assertEqual(status.state, "half_open")
        self.assertEqual(status.half_open_since, 6.0)
        self.assertIsNone(status.opened_at)

    def test_zero_cooldown_half_opens_on_next_evaluation(self) -> None:
        tracker = RetryBudgetTracker(
            [budget("a", max_retry_ratio=0.0, min_requests=1, cooldown_seconds=0)]
        )
        tracker.record(attempt("a", 1.0, True))
        self.assertEqual(tracker.evaluate(1.0)[0].state, "open")
        self.assertEqual(tracker.evaluate(1.0)[0].state, "half_open")

    def test_half_open_closes_on_healthy_probe(self) -> None:
        tracker = RetryBudgetTracker(
            [budget("a", max_retry_ratio=0.5, min_requests=2, window_seconds=100,
                    cooldown_seconds=1)]
        )
        tracker.record(attempt("a", 1.0, True))
        tracker.record(attempt("a", 2.0, True))
        self.assertEqual(tracker.evaluate(2.0)[0].state, "open")
        self.assertEqual(tracker.evaluate(3.0)[0].state, "half_open")
        tracker.record(attempt("a", 4.0, False))
        self.assertEqual(tracker.evaluate(4.0)[0].state, "half_open")  # 1 probe < 2
        tracker.record(attempt("a", 5.0, False))
        (status,) = tracker.evaluate(5.0)
        self.assertEqual(status.state, "closed")
        self.assertIsNone(status.half_open_since)

    def test_half_open_reopens_on_failing_probe(self) -> None:
        tracker = RetryBudgetTracker(
            [budget("a", max_retry_ratio=0.5, min_requests=2, window_seconds=100,
                    cooldown_seconds=1)]
        )
        tracker.record(attempt("a", 1.0, True))
        tracker.record(attempt("a", 2.0, True))
        tracker.evaluate(2.0)
        tracker.evaluate(3.0)
        tracker.record(attempt("a", 4.0, True))
        tracker.record(attempt("a", 5.0, True))
        (status,) = tracker.evaluate(5.0)
        self.assertEqual(status.state, "open")
        self.assertEqual(status.opened_at, 5.0)

    def test_probe_ignores_attempts_before_half_open(self) -> None:
        tracker = RetryBudgetTracker(
            [budget("a", max_retry_ratio=0.5, min_requests=2, window_seconds=100,
                    cooldown_seconds=1)]
        )
        tracker.record(attempt("a", 1.0, True))
        tracker.record(attempt("a", 2.0, True))
        tracker.evaluate(2.0)
        # Old retries are still in the window but must not keep the circuit open.
        self.assertEqual(tracker.evaluate(3.0)[0].state, "half_open")
        tracker.record(attempt("a", 3.5, False))
        tracker.record(attempt("a", 3.6, False))
        self.assertEqual(tracker.evaluate(4.0)[0].state, "closed")

    def test_open_circuit_still_reports_window(self) -> None:
        tracker = RetryBudgetTracker([budget("a", max_retry_ratio=0.0, min_requests=1,
                                             cooldown_seconds=50)])
        tracker.record(attempt("a", 1.0, True))
        tracker.evaluate(1.0)
        tracker.record(attempt("a", 2.0, False))
        (status,) = tracker.evaluate(2.0)
        self.assertEqual(status.state, "open")
        self.assertEqual((status.window_attempts, status.window_retries), (2, 1))

    def test_services_are_independent(self) -> None:
        tracker = RetryBudgetTracker([
            budget("a", max_retry_ratio=0.0, min_requests=1),
            budget("b", max_retry_ratio=0.9, min_requests=1),
        ])
        tracker.record(attempt("a", 1.0, True))
        tracker.record(attempt("b", 1.0, False))
        statuses = by_name(tracker.evaluate(1.0))
        self.assertEqual(statuses["a"].state, "open")
        self.assertEqual(statuses["b"].state, "closed")

    def test_states_are_known(self) -> None:
        tracker = RetryBudgetTracker([budget("a")])
        (status,) = tracker.evaluate(0.0)
        self.assertIn(status.state, CIRCUIT_STATES)


class TestDeterminism(unittest.TestCase):
    def test_statuses_sorted_by_service(self) -> None:
        tracker = RetryBudgetTracker([budget("zeta"), budget("alpha"), budget("mid")])
        names = [s.service for s in tracker.evaluate(0.0)]
        self.assertEqual(names, ["alpha", "mid", "zeta"])

    def test_same_input_order_gives_same_result(self) -> None:
        def run(order: list[str]) -> tuple[ServiceStatus, ...]:
            tracker = RetryBudgetTracker([budget(n, min_requests=1) for n in order])
            for n in ("b", "a"):
                tracker.record(attempt(n, 1.0, True))
            return tracker.evaluate(2.0)

        self.assertEqual(run(["a", "b"]), run(["b", "a"]))

    def test_record_order_does_not_change_result(self) -> None:
        def run(records: list[AttemptRecord]) -> tuple[ServiceStatus, ...]:
            tracker = RetryBudgetTracker([budget("a", min_requests=1)])
            for r in records:
                tracker.record(r)
            return tracker.evaluate(10.0)

        records = [attempt("a", 1.0, True), attempt("a", 2.0, False), attempt("a", 3.0, True)]
        self.assertEqual(run(records), run(list(reversed(records))))


if __name__ == "__main__":
    unittest.main()
