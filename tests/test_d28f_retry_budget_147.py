import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_retry_budget_147 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RetryBudget,
    RetryEvent,
    ServiceWindow,
    evaluate_retry_budgets,
    parse_events,
)


def ev(service: str, timestamp: float, retry: bool = False) -> RetryEvent:
    return RetryEvent(service=service, timestamp=timestamp, retry=retry)


def states(report) -> list[tuple[str, float, str]]:
    return [(t.service, t.timestamp, t.state) for t in report.transitions]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_opens_when_ratio_exceeds_budget(self) -> None:
        events = [ev("api", 0), ev("api", 1, retry=True), ev("api", 2, retry=True)]
        report = evaluate_retry_budgets(
            events, [RetryBudget("api", max_retry_ratio=0.5)], window_s=10
        )
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(
                    service="api",
                    timestamp=2,
                    state=OPEN,
                    requests=3,
                    retries=2,
                    retry_ratio=2 / 3,
                ),
            ),
        )
        self.assertEqual(
            report.services,
            (ServiceWindow("api", requests=3, retries=2, retry_ratio=2 / 3, state=OPEN),),
        )

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        events = [ev("api", 0), ev("api", 1, retry=True)]
        report = evaluate_retry_budgets(
            events, [RetryBudget("api", max_retry_ratio=0.5)], window_s=10
        )
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].retry_ratio, 0.5)
        self.assertEqual(report.services[0].state, CLOSED)

    def test_closes_when_retries_slide_out_of_window(self) -> None:
        events = [
            ev("api", 0, retry=True),
            ev("api", 5),
            ev("api", 10),
            ev("api", 11),
        ]
        report = evaluate_retry_budgets(
            events, [RetryBudget("api", max_retry_ratio=0.4)], window_s=10
        )
        # At t=0 the ratio is 1.0; at t=10 the retry at t=0 has aged out.
        self.assertEqual(states(report), [("api", 0, OPEN), ("api", 10, CLOSED)])
        closed = report.transitions[1]
        self.assertEqual((closed.requests, closed.retries, closed.retry_ratio), (2, 0, 0.0))

    def test_window_boundary_is_exclusive_of_oldest_edge(self) -> None:
        events = [ev("api", 0, retry=True), ev("api", 9.5)]
        report = evaluate_retry_budgets(
            events, [RetryBudget("api", max_retry_ratio=0.4)], window_s=10
        )
        self.assertEqual(report.services[0].requests, 2)
        self.assertEqual(report.services[0].state, OPEN)

    def test_min_requests_suppresses_opening(self) -> None:
        events = [ev("api", 0, retry=True), ev("api", 1, retry=True), ev("api", 2)]
        report = evaluate_retry_budgets(
            events, [RetryBudget("api", max_retry_ratio=0.5, min_requests=3)], window_s=10
        )
        self.assertEqual(states(report), [("api", 2, OPEN)])

    def test_idle_service_closes_as_window_slides(self) -> None:
        events = [ev("db", 0, retry=True), ev("api", 20)]
        budgets = [RetryBudget("api", 0.5), RetryBudget("db", 0.5)]
        report = evaluate_retry_budgets(events, budgets, window_s=10)
        self.assertEqual(states(report), [("db", 0, OPEN), ("db", 20, CLOSED)])
        self.assertEqual(
            report.services,
            (
                ServiceWindow("api", 1, 0, 0.0, CLOSED),
                ServiceWindow("db", 0, 0, 0.0, CLOSED),
            ),
        )

    def test_same_timestamp_events_are_order_independent(self) -> None:
        events = [ev("api", 0), ev("api", 0, retry=True), ev("api", 0)]
        budgets = [RetryBudget("api", 0.5)]
        forward = evaluate_retry_budgets(events, budgets, window_s=5)
        backward = evaluate_retry_budgets(list(reversed(events)), budgets, window_s=5)
        self.assertEqual(forward, backward)
        self.assertEqual(forward.transitions, ())

    def test_transitions_ordered_by_timestamp_then_service(self) -> None:
        events = [ev("zeta", 1, retry=True), ev("alpha", 1, retry=True), ev("mid", 0, retry=True)]
        budgets = [RetryBudget(name, 0.0) for name in ("zeta", "mid", "alpha")]
        report = evaluate_retry_budgets(events, budgets, window_s=60)
        self.assertEqual(
            states(report),
            [("mid", 0, OPEN), ("alpha", 1, OPEN), ("zeta", 1, OPEN)],
        )
        self.assertEqual([s.service for s in report.services], ["alpha", "mid", "zeta"])

    def test_zero_budget_opens_on_any_retry_and_full_budget_never_opens(self) -> None:
        events = [ev("strict", 0, retry=True), ev("lenient", 0, retry=True)]
        budgets = [RetryBudget("strict", 0.0), RetryBudget("lenient", 1.0)]
        report = evaluate_retry_budgets(events, budgets, window_s=1)
        self.assertEqual(states(report), [("strict", 0, OPEN)])

    def test_empty_events(self) -> None:
        report = evaluate_retry_budgets([], [RetryBudget("api", 0.2)], window_s=30)
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services, (ServiceWindow("api", 0, 0, 0.0, CLOSED),))

    def test_empty_budgets_and_events(self) -> None:
        report = evaluate_retry_budgets([], [], window_s=30)
        self.assertEqual((report.transitions, report.services), ((), ()))

    def test_accepts_generators(self) -> None:
        report = evaluate_retry_budgets(
            (e for e in [ev("api", 0, retry=True)]),
            (b for b in [RetryBudget("api", 0.5)]),
            window_s=1,
        )
        self.assertEqual(states(report), [("api", 0, OPEN)])

    def test_report_is_frozen(self) -> None:
        report = evaluate_retry_budgets([], [], window_s=1)
        with self.assertRaises(FrozenInstanceError):
            report.transitions = ()  # type: ignore[misc]


class TestEvaluateRetryBudgetsErrors(unittest.TestCase):
    def test_rejects_non_positive_window(self) -> None:
        for window in (0, -1, float("inf"), float("nan"), True, "10"):
            with self.subTest(window=window), self.assertRaises(ValueError):
                evaluate_retry_budgets([], [], window_s=window)  # type: ignore[arg-type]

    def test_rejects_unbudgeted_service(self) -> None:
        with self.assertRaisesRegex(ValueError, "no budget for service 'api'"):
            evaluate_retry_budgets([ev("api", 0)], [RetryBudget("db", 0.5)], window_s=1)

    def test_rejects_duplicate_budget(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate budget"):
            evaluate_retry_budgets([], [RetryBudget("api", 0.5), RetryBudget("api", 0.1)], window_s=1)

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaisesRegex(ValueError, "RetryEvent"):
            evaluate_retry_budgets([{"service": "api"}], [], window_s=1)  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "RetryBudget"):
            evaluate_retry_budgets([], [("api", 0.5)], window_s=1)  # type: ignore[list-item]


class TestDataclassValidation(unittest.TestCase):
    def test_event_validation(self) -> None:
        cases = [
            ("", 0, False),
            ("  ", 0, False),
            (None, 0, False),
            ("api", -1, False),
            ("api", float("nan"), False),
            ("api", True, False),
            ("api", "0", False),
            ("api", 0, 1),
        ]
        for service, timestamp, retry in cases:
            with self.subTest(case=(service, timestamp, retry)), self.assertRaises(ValueError):
                RetryEvent(service, timestamp, retry)  # type: ignore[arg-type]

    def test_budget_validation(self) -> None:
        cases = [
            ("api", -0.1, 1),
            ("api", 1.1, 1),
            ("api", float("nan"), 1),
            ("api", "0.5", 1),
            ("api", 0.5, 0),
            ("api", 0.5, 1.5),
            ("api", 0.5, True),
            ("", 0.5, 1),
        ]
        for service, ratio, minimum in cases:
            with self.subTest(case=(service, ratio, minimum)), self.assertRaises(ValueError):
                RetryBudget(service, ratio, minimum)  # type: ignore[arg-type]

    def test_budget_boundaries_are_valid(self) -> None:
        self.assertEqual(RetryBudget("api", 0).max_retry_ratio, 0)
        self.assertEqual(RetryBudget("api", 1.0, min_requests=1).min_requests, 1)


class TestParseEvents(unittest.TestCase):
    def test_parses_records_in_order(self) -> None:
        records = [
            {"service": "api", "timestamp": 2, "retry": True, "extra": "ignored"},
            {"service": "db", "timestamp": 1.5, "retry": False},
        ]
        self.assertEqual(parse_events(records), [ev("api", 2, True), ev("db", 1.5)])

    def test_empty_records(self) -> None:
        self.assertEqual(parse_events([]), [])

    def test_malformed_records_name_their_index(self) -> None:
        cases = [
            (["not a mapping"], "record 0: must be a mapping"),
            ([{"service": "api"}], "record 0: missing timestamp, retry"),
            (
                [{"service": "api", "timestamp": 0, "retry": False}, {"service": "api", "timestamp": -5, "retry": False}],
                "record 1: timestamp must be non-negative",
            ),
            ([{"service": "api", "timestamp": 0, "retry": "yes"}], "record 0: retry must be a bool"),
        ]
        for records, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                parse_events(records)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
