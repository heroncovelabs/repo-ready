import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_retry_budget_207 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    RetryBudget,
    RetryEvent,
    evaluate_retry_budget,
    evaluate_retry_budgets,
)


def budget(**overrides: object) -> RetryBudget:
    params: dict[str, object] = {
        "service": "payments",
        "max_retry_ratio": 0.5,
        "window_seconds": 10,
        "min_requests": 2,
        "cooldown_seconds": 5,
    }
    params.update(overrides)
    return RetryBudget(**params)  # type: ignore[arg-type]


def ev(ts: float, retried: bool = False, service: str = "payments") -> RetryEvent:
    return RetryEvent(service=service, timestamp=ts, retried=retried)


class TestRetryBudgetValidation(unittest.TestCase):
    def test_valid_budget_normalises_numbers_to_float(self) -> None:
        b = RetryBudget("svc", 1, 10, 1, 2)
        self.assertEqual(b.max_retry_ratio, 1.0)
        self.assertIsInstance(b.window_seconds, float)
        self.assertIsInstance(b.cooldown_seconds, float)

    def test_default_min_requests_and_cooldown(self) -> None:
        b = RetryBudget("svc", 0.2, 30)
        self.assertEqual(b.min_requests, 1)
        self.assertEqual(b.cooldown_seconds, 60.0)

    def test_budget_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            budget().service = "other"  # type: ignore[misc]

    def test_rejects_non_string_service(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudget(None, 0.5, 10)  # type: ignore[arg-type]

    def test_rejects_blank_service(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget("   ", 0.5, 10)

    def test_ratio_boundaries(self) -> None:
        RetryBudget("svc", 1, 10)
        RetryBudget("svc", 0.000001, 10)
        with self.assertRaises(ValueError):
            RetryBudget("svc", 0, 10)
        with self.assertRaises(ValueError):
            RetryBudget("svc", -0.1, 10)
        with self.assertRaises(ValueError):
            RetryBudget("svc", 1.01, 10)

    def test_rejects_non_finite_ratio(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget("svc", float("nan"), 10)
        with self.assertRaises(ValueError):
            RetryBudget("svc", float("inf"), 10)

    def test_rejects_bool_and_string_numbers(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudget("svc", True, 10)
        with self.assertRaises(TypeError):
            RetryBudget("svc", 0.5, "10")

    def test_window_must_be_positive_and_finite(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget("svc", 0.5, 0)
        with self.assertRaises(ValueError):
            RetryBudget("svc", 0.5, -1)
        with self.assertRaises(ValueError):
            RetryBudget("svc", 0.5, float("inf"))

    def test_min_requests_rules(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget("svc", 0.5, 10, min_requests=0)
        with self.assertRaises(TypeError):
            RetryBudget("svc", 0.5, 10, min_requests=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudget("svc", 0.5, 10, min_requests=True)  # type: ignore[arg-type]

    def test_cooldown_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget("svc", 0.5, 10, cooldown_seconds=0)
        with self.assertRaises(ValueError):
            RetryBudget("svc", 0.5, 10, cooldown_seconds=-3)


class TestRetryEventValidation(unittest.TestCase):
    def test_valid_event(self) -> None:
        e = RetryEvent("svc", 3, True)
        self.assertEqual(e.timestamp, 3.0)
        self.assertIsInstance(e.timestamp, float)

    def test_rejects_bad_fields(self) -> None:
        with self.assertRaises(TypeError):
            RetryEvent(1, 1.0, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryEvent("", 1.0, False)
        with self.assertRaises(TypeError):
            RetryEvent("svc", None, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryEvent("svc", -0.5, False)
        with self.assertRaises(ValueError):
            RetryEvent("svc", float("nan"), False)
        with self.assertRaises(TypeError):
            RetryEvent("svc", 1.0, 1)  # type: ignore[arg-type]


class TestEvaluateRetryBudget(unittest.TestCase):
    def test_empty_events_gives_closed_zero_report(self) -> None:
        report = evaluate_retry_budget(budget(), [], 5)
        self.assertEqual(report.service, "payments")
        self.assertEqual(report.requests, 0)
        self.assertEqual(report.retries, 0)
        self.assertEqual(report.retry_ratio, 0.0)
        self.assertFalse(report.exceeded)
        self.assertEqual(report.circuit, CIRCUIT_CLOSED)
        self.assertIsNone(report.opened_at)

    def test_ratio_within_budget_stays_closed(self) -> None:
        events = [ev(1), ev(2, retried=True), ev(3), ev(4)]
        report = evaluate_retry_budget(budget(), events, 4)
        self.assertEqual((report.requests, report.retries), (4, 1))
        self.assertEqual(report.retry_ratio, 0.25)
        self.assertFalse(report.exceeded)
        self.assertEqual(report.circuit, CIRCUIT_CLOSED)

    def test_ratio_equal_to_budget_is_not_exceeded(self) -> None:
        events = [ev(1), ev(2, retried=True)]
        report = evaluate_retry_budget(budget(max_retry_ratio=0.5), events, 2)
        self.assertFalse(report.exceeded)
        self.assertEqual(report.circuit, CIRCUIT_CLOSED)

    def test_exceeding_budget_opens_circuit_at_trigger_instant(self) -> None:
        events = [ev(1), ev(2, retried=True), ev(3, retried=True)]
        report = evaluate_retry_budget(budget(), events, 3)
        self.assertTrue(report.exceeded)
        self.assertEqual(report.circuit, CIRCUIT_OPEN)
        self.assertEqual(report.opened_at, 3.0)

    def test_min_requests_suppresses_trip(self) -> None:
        events = [ev(1, retried=True)]
        report = evaluate_retry_budget(budget(min_requests=2), events, 1)
        self.assertFalse(report.exceeded)
        self.assertEqual(report.circuit, CIRCUIT_CLOSED)

    def test_circuit_stays_open_during_cooldown(self) -> None:
        events = [ev(1), ev(2, retried=True), ev(3, retried=True)]
        report = evaluate_retry_budget(budget(cooldown_seconds=5), events, 7.9)
        self.assertEqual(report.circuit, CIRCUIT_OPEN)
        self.assertEqual(report.opened_at, 3.0)

    def test_circuit_closes_exactly_when_cooldown_elapses(self) -> None:
        # Window of 4s: at t=3 all three events are in the window and the
        # budget is exceeded, so the circuit opens. The window empties after 7.
        events = [ev(1), ev(2, retried=True), ev(3, retried=True)]
        b = budget(window_seconds=4, cooldown_seconds=5)
        self.assertEqual(evaluate_retry_budget(b, events, 7.99).circuit, CIRCUIT_OPEN)
        report = evaluate_retry_budget(b, events, 8)
        self.assertEqual(report.circuit, CIRCUIT_CLOSED)
        self.assertIsNone(report.opened_at)
        self.assertFalse(report.exceeded)

    def test_circuit_reopens_at_expiry_when_still_exceeded(self) -> None:
        # Window is large, so the budget is still exceeded when the cooldown
        # opened at t=3 expires at t=8: the circuit re-trips at t=8.
        events = [ev(1), ev(2, retried=True), ev(3, retried=True), ev(9, retried=True)]
        b = budget(window_seconds=100, cooldown_seconds=5)
        self.assertEqual(evaluate_retry_budget(b, events[:3], 7.99).opened_at, 3.0)
        report = evaluate_retry_budget(b, events, 9)
        self.assertEqual(report.circuit, CIRCUIT_OPEN)
        self.assertEqual(report.opened_at, 8.0)

    def test_window_slide_out_can_trip_the_circuit(self) -> None:
        # At t=2 the window holds 1 retry of 3 requests (ratio 1/3, ok).
        # At t=4 the non-retried request at t=1 has slid out: 1 retry of 2.
        events = [ev(1), ev(2), ev(3, retried=True)]
        b = budget(max_retry_ratio=0.4, window_seconds=3, cooldown_seconds=10)
        report = evaluate_retry_budget(b, events, 4)
        self.assertTrue(report.exceeded)
        self.assertEqual(report.circuit, CIRCUIT_OPEN)
        self.assertEqual(report.opened_at, 4.0)

    def test_old_events_outside_window_are_ignored(self) -> None:
        events = [ev(1, retried=True), ev(2, retried=True), ev(20), ev(21)]
        report = evaluate_retry_budget(budget(window_seconds=10), events, 21)
        self.assertEqual((report.requests, report.retries), (2, 0))
        self.assertEqual(report.circuit, CIRCUIT_CLOSED)

    def test_window_is_half_open_on_the_left(self) -> None:
        # Event at t=0 is outside the window (0, 10] when now=10.
        events = [ev(0, retried=True), ev(5), ev(10)]
        report = evaluate_retry_budget(budget(window_seconds=10), events, 10)
        self.assertEqual((report.requests, report.retries), (2, 0))

    def test_other_services_are_ignored(self) -> None:
        events = [ev(1, retried=True, service="billing"), ev(2, retried=True, service="billing")]
        report = evaluate_retry_budget(budget(), events, 2)
        self.assertEqual(report.requests, 0)
        self.assertEqual(report.circuit, CIRCUIT_CLOSED)

    def test_result_is_independent_of_input_order(self) -> None:
        events = [ev(3, retried=True), ev(1), ev(2, retried=True)]
        forward = evaluate_retry_budget(budget(), sorted(events, key=lambda e: e.timestamp), 3)
        self.assertEqual(evaluate_retry_budget(budget(), events, 3), forward)

    def test_accepts_any_iterable(self) -> None:
        report = evaluate_retry_budget(budget(), (ev(1), ev(2)), 2)
        self.assertEqual(report.requests, 2)

    def test_numeric_now_accepts_int_and_float(self) -> None:
        self.assertEqual(evaluate_retry_budget(budget(), [], 0).now, 0.0)
        self.assertEqual(evaluate_retry_budget(budget(), [], 2.5).now, 2.5)


class TestEvaluateRetryBudgetErrors(unittest.TestCase):
    def test_rejects_non_budget(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget({"service": "x"}, [], 1)  # type: ignore[arg-type]

    def test_rejects_non_iterable_events(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), None, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), "abc", 1)  # type: ignore[arg-type]

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), [{"timestamp": 1}], 1)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), [None], 1)  # type: ignore[list-item]

    def test_rejects_event_after_now(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget(budget(), [ev(5)], 4)

    def test_rejects_invalid_now(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget(budget(), [], -1)
        with self.assertRaises(ValueError):
            evaluate_retry_budget(budget(), [], float("nan"))
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), [], "1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), [], True)  # type: ignore[arg-type]

    def test_rejects_malformed_event_even_for_other_service(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), [None, ev(1, service="billing")], 1)  # type: ignore[list-item]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_orders_reports_by_service(self) -> None:
        budgets = [budget(service="zeta"), budget(service="alpha")]
        events = [ev(1, service="zeta"), ev(1, service="alpha")]
        reports = evaluate_retry_budgets(budgets, events, 1)
        self.assertEqual([r.service for r in reports], ["alpha", "zeta"])

    def test_empty_budgets_returns_empty_tuple(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], [ev(1)], 1), ())

    def test_each_budget_uses_its_own_service_events(self) -> None:
        budgets = [budget(service="a"), budget(service="b")]
        events = [ev(1, True, "a"), ev(2, True, "a"), ev(1, service="b")]
        reports = {r.service: r for r in evaluate_retry_budgets(budgets, events, 2)}
        self.assertEqual(reports["a"].circuit, CIRCUIT_OPEN)
        self.assertEqual(reports["b"].circuit, CIRCUIT_CLOSED)

    def test_rejects_duplicate_services(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget(), budget()], [], 1)

    def test_rejects_non_budget_entries_and_non_iterables(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget(), "x"], [], 1)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(None, [], 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
