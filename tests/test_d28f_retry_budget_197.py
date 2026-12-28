import unittest

from repo_ready.d28f_retry_budget_197 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RetryEvent,
    ServiceBudget,
    ServiceStatus,
    evaluate_retry_budget,
    parse_event,
)


def _events(service: str, spec: str, start: int = 0) -> list[RetryEvent]:
    """One event per second from ``start``; ``r`` marks a retry, ``.`` a first try."""
    return [RetryEvent(service, start + i, flag == "r") for i, flag in enumerate(spec)]


class TestRetryEvent(unittest.TestCase):
    def test_valid_event(self) -> None:
        event = RetryEvent("api", 0, True)
        self.assertEqual((event.service, event.timestamp, event.retry), ("api", 0, True))

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            ("", 1, False),
            ("   ", 1, False),
            (" api", 1, False),
            (None, 1, False),
            ("api", -1, False),
            ("api", 1.0, False),
            ("api", True, False),
            ("api", "1", False),
            ("api", 1, 1),
            ("api", 1, None),
        ]
        for service, timestamp, retry in cases:
            with self.subTest(service=service, timestamp=timestamp, retry=retry):
                with self.assertRaises(ValueError):
                    RetryEvent(service, timestamp, retry)


class TestServiceBudget(unittest.TestCase):
    def test_defaults_and_boundaries(self) -> None:
        budget = ServiceBudget("api", 0.25)
        self.assertEqual((budget.min_requests, budget.cooldown_s), (1, 0))
        ServiceBudget("api", 0)
        ServiceBudget("api", 1)
        ServiceBudget("api", 0.0, min_requests=1, cooldown_s=0)

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"service": "", "max_retry_ratio": 0.5},
            {"service": "api", "max_retry_ratio": -0.01},
            {"service": "api", "max_retry_ratio": 1.01},
            {"service": "api", "max_retry_ratio": float("nan")},
            {"service": "api", "max_retry_ratio": float("inf")},
            {"service": "api", "max_retry_ratio": True},
            {"service": "api", "max_retry_ratio": "0.5"},
            {"service": "api", "max_retry_ratio": 0.5, "min_requests": 0},
            {"service": "api", "max_retry_ratio": 0.5, "min_requests": 2.0},
            {"service": "api", "max_retry_ratio": 0.5, "cooldown_s": -1},
            {"service": "api", "max_retry_ratio": 0.5, "cooldown_s": False},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ServiceBudget(**kwargs)


class TestParseEvent(unittest.TestCase):
    def test_parses_mapping(self) -> None:
        record = {"service": "api", "timestamp": 3, "retry": False}
        self.assertEqual(parse_event(record), RetryEvent("api", 3, False))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            None,
            ["api", 3, False],
            {"service": "api", "timestamp": 3},
            {"service": "api", "timestamp": 3, "retry": False, "extra": 1},
            {"service": "api", "timestamp": "3", "retry": False},
            {"service": "", "timestamp": 3, "retry": False},
        ]
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    parse_event(record)


class TestEvaluateRetryBudget(unittest.TestCase):
    def test_empty_events_report_closed_services(self) -> None:
        budgets = [ServiceBudget("web", 0.5), ServiceBudget("api", 0.5)]
        report = evaluate_retry_budget([], budgets, window_s=10)
        self.assertEqual(report.transitions, ())
        self.assertEqual(
            report.services,
            (ServiceStatus("api", 0, 0, 0.0, CLOSED), ServiceStatus("web", 0, 0, 0.0, CLOSED)),
        )

    def test_no_budgets_and_no_events(self) -> None:
        report = evaluate_retry_budget([], [], window_s=1)
        self.assertEqual((report.transitions, report.services), ((), ()))

    def test_within_budget_stays_closed(self) -> None:
        report = evaluate_retry_budget(
            _events("api", "..r.r."), [ServiceBudget("api", 0.5)], window_s=100
        )
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services, (ServiceStatus("api", 6, 2, 2 / 6, CLOSED),))

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        report = evaluate_retry_budget(
            _events("api", ".r"), [ServiceBudget("api", 0.5)], window_s=100
        )
        self.assertEqual(report.transitions, ())

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        report = evaluate_retry_budget(
            _events("api", "..rr"), [ServiceBudget("api", 0.4)], window_s=100
        )
        self.assertEqual(report.transitions, (CircuitTransition("api", 3, OPEN, 4, 2, 0.5),))
        self.assertEqual(report.services[0].state, OPEN)

    def test_min_requests_delays_opening(self) -> None:
        budget = ServiceBudget("api", 0.5, min_requests=3)
        report = evaluate_retry_budget(_events("api", "rr."), [budget], window_s=100)
        self.assertEqual(report.transitions, (CircuitTransition("api", 2, OPEN, 3, 2, 2 / 3),))

    def test_zero_budget_opens_on_first_retry(self) -> None:
        report = evaluate_retry_budget(
            _events("api", "..r"), [ServiceBudget("api", 0)], window_s=100
        )
        self.assertEqual([t.timestamp for t in report.transitions], [2])

    def test_full_budget_never_opens(self) -> None:
        report = evaluate_retry_budget(
            _events("api", "rrrr"), [ServiceBudget("api", 1)], window_s=100
        )
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].retry_ratio, 1.0)

    def test_sliding_window_evicts_old_events_and_closes(self) -> None:
        # window (t - 3, t]: at t=5 only events 3, 4, 5 remain.
        report = evaluate_retry_budget(
            _events("api", "rr...."), [ServiceBudget("api", 0.5)], window_s=3
        )
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 0, OPEN, 1, 1, 1.0),
                CircuitTransition("api", 3, CLOSED, 3, 1, 1 / 3),
            ),
        )
        self.assertEqual(report.services, (ServiceStatus("api", 3, 0, 0.0, CLOSED),))

    def test_window_boundary_is_exclusive(self) -> None:
        events = [RetryEvent("api", 0, True), RetryEvent("api", 10, False)]
        report = evaluate_retry_budget(events, [ServiceBudget("api", 1)], window_s=10)
        self.assertEqual(report.services[0].requests, 1)
        report = evaluate_retry_budget(events, [ServiceBudget("api", 1)], window_s=11)
        self.assertEqual(report.services[0].requests, 2)

    def test_cooldown_keeps_circuit_open(self) -> None:
        budget = ServiceBudget("api", 0.5, cooldown_s=5)
        report = evaluate_retry_budget(_events("api", "r......."), [budget], window_s=2)
        self.assertEqual(
            [(t.timestamp, t.state) for t in report.transitions], [(0, OPEN), (5, CLOSED)]
        )

    def test_reopens_after_closing(self) -> None:
        report = evaluate_retry_budget(
            _events("api", "r.r"), [ServiceBudget("api", 0.5)], window_s=1
        )
        self.assertEqual(
            [(t.timestamp, t.state) for t in report.transitions],
            [(0, OPEN), (1, CLOSED), (2, OPEN)],
        )

    def test_services_are_tracked_independently(self) -> None:
        events = _events("web", "....") + _events("api", "rrrr")
        budgets = [ServiceBudget("web", 0.1), ServiceBudget("api", 0.1)]
        report = evaluate_retry_budget(events, budgets, window_s=100)
        self.assertEqual([t.service for t in report.transitions], ["api"])
        self.assertEqual([s.service for s in report.services], ["api", "web"])
        self.assertEqual([s.state for s in report.services], [OPEN, CLOSED])

    def test_input_order_does_not_matter(self) -> None:
        events = _events("api", "r..rr.") + _events("web", ".rr.")
        budgets = [ServiceBudget("api", 0.4), ServiceBudget("web", 0.4)]
        expected = evaluate_retry_budget(events, budgets, window_s=3)
        shuffled = events[::2] + events[1::2][::-1]
        self.assertEqual(evaluate_retry_budget(shuffled, budgets, window_s=3), expected)
        self.assertEqual(evaluate_retry_budget(events, budgets[::-1], window_s=3), expected)

    def test_same_timestamp_orders_by_service(self) -> None:
        events = [RetryEvent("web", 0, True), RetryEvent("api", 0, True)]
        budgets = [ServiceBudget("api", 0), ServiceBudget("web", 0)]
        report = evaluate_retry_budget(events, budgets, window_s=5)
        self.assertEqual([t.service for t in report.transitions], ["api", "web"])

    def test_accepts_mapping_records_and_generators(self) -> None:
        records = ({"service": "api", "timestamp": t, "retry": True} for t in range(2))
        report = evaluate_retry_budget(records, [ServiceBudget("api", 0.5)], window_s=5)
        self.assertEqual(report.transitions, (CircuitTransition("api", 0, OPEN, 1, 1, 1.0),))

    def test_rejects_invalid_window(self) -> None:
        for window in (0, -1, 1.5, True, "5", None):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    evaluate_retry_budget([], [], window_s=window)

    def test_rejects_invalid_budgets(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_retry_budget([], [ServiceBudget("api", 0.1)] * 2, window_s=5)
        with self.assertRaises(ValueError):
            evaluate_retry_budget([], [{"service": "api", "max_retry_ratio": 0.1}], window_s=5)

    def test_rejects_event_without_budget(self) -> None:
        with self.assertRaisesRegex(ValueError, "no budget"):
            evaluate_retry_budget(_events("web", "."), [ServiceBudget("api", 0.1)], window_s=5)

    def test_rejects_malformed_event_records(self) -> None:
        budgets = [ServiceBudget("api", 0.1)]
        for record in ({"service": "api", "timestamp": -1, "retry": True}, "api", None):
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    evaluate_retry_budget([record], budgets, window_s=5)


if __name__ == "__main__":
    unittest.main()
