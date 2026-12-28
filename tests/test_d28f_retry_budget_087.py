import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_retry_budget_087 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RetryBudget,
    RetryEvent,
    ServiceReport,
    evaluate_retry_budgets,
    parse_retry_events,
)


def events(service: str, *pairs: tuple[int, bool]) -> list[RetryEvent]:
    return [RetryEvent(service, timestamp, retry) for timestamp, retry in pairs]


class TestParseRetryEvents(unittest.TestCase):
    def test_parses_valid_records(self) -> None:
        parsed = parse_retry_events(
            [
                {"service": "api", "timestamp": 0, "retry": False},
                {"service": "db", "timestamp": 5, "retry": True, "extra": "ignored"},
            ]
        )
        self.assertEqual(
            parsed, [RetryEvent("api", 0, False), RetryEvent("db", 5, True)]
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_retry_events([]), [])

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 0 must be a mapping"):
            parse_retry_events([("api", 0, False)])  # type: ignore[list-item]

    def test_rejects_missing_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 is missing timestamp, retry"):
            parse_retry_events(
                [{"service": "api", "timestamp": 0, "retry": False}, {"service": "api"}]
            )

    def test_rejects_malformed_values(self) -> None:
        bad_records = [
            {"service": "", "timestamp": 0, "retry": False},
            {"service": "  ", "timestamp": 0, "retry": False},
            {"service": 7, "timestamp": 0, "retry": False},
            {"service": "api", "timestamp": -1, "retry": False},
            {"service": "api", "timestamp": 1.5, "retry": False},
            {"service": "api", "timestamp": True, "retry": False},
            {"service": "api", "timestamp": "3", "retry": False},
            {"service": "api", "timestamp": 0, "retry": 1},
            {"service": "api", "timestamp": 0, "retry": "yes"},
        ]
        for record in bad_records:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, "^record 0: "):
                    parse_retry_events([record])


class TestDataclasses(unittest.TestCase):
    def test_budget_boundaries_accepted(self) -> None:
        self.assertEqual(RetryBudget("api", 0).max_retry_ratio, 0)
        self.assertEqual(RetryBudget("api", 1.0, min_requests=1).min_requests, 1)

    def test_budget_rejects_invalid_values(self) -> None:
        cases = [
            {"service": "", "max_retry_ratio": 0.1},
            {"service": "api", "max_retry_ratio": -0.01},
            {"service": "api", "max_retry_ratio": 1.01},
            {"service": "api", "max_retry_ratio": float("nan")},
            {"service": "api", "max_retry_ratio": float("inf")},
            {"service": "api", "max_retry_ratio": True},
            {"service": "api", "max_retry_ratio": "0.1"},
            {"service": "api", "max_retry_ratio": 0.1, "min_requests": 0},
            {"service": "api", "max_retry_ratio": 0.1, "min_requests": 2.0},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RetryBudget(**kwargs)  # type: ignore[arg-type]

    def test_dataclasses_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            RetryBudget("api", 0.1).max_retry_ratio = 0.5  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            RetryEvent("api", 0, False).retry = True  # type: ignore[misc]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], [], window_s=60), [])

    def test_budget_without_events_is_closed(self) -> None:
        reports = evaluate_retry_budgets([], [RetryBudget("api", 0.2)], window_s=60)
        self.assertEqual(reports, [ServiceReport("api", 0, 0, 0.0, CLOSED, ())])

    def test_within_budget_stays_closed(self) -> None:
        stream = events("api", (0, False), (1, False), (2, False), (3, True))
        [report] = evaluate_retry_budgets(
            stream, [RetryBudget("api", 0.25)], window_s=60
        )
        self.assertEqual(report.state, CLOSED)
        self.assertEqual((report.requests, report.retries, report.ratio), (4, 1, 0.25))
        self.assertEqual(report.transitions, ())

    def test_opens_when_ratio_exceeds_budget_then_closes_on_recovery(self) -> None:
        stream = events(
            "api", (0, False), (1, True), (2, True), (20, False), (21, False)
        )
        [report] = evaluate_retry_budgets(
            stream, [RetryBudget("api", 0.5)], window_s=10
        )
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 2, OPEN, 3, 2, 2 / 3),
                CircuitTransition("api", 20, CLOSED, 1, 0, 0.0),
            ),
        )
        self.assertEqual(report.state, CLOSED)
        self.assertEqual((report.requests, report.retries), (2, 0))

    def test_min_requests_guards_small_windows(self) -> None:
        stream = events("api", (0, True), (1, True), (2, False))
        [report] = evaluate_retry_budgets(
            stream, [RetryBudget("api", 0.5, min_requests=3)], window_s=60
        )
        self.assertEqual(
            report.transitions, (CircuitTransition("api", 2, OPEN, 3, 2, 2 / 3),)
        )

    def test_window_boundary_excludes_events_exactly_window_old(self) -> None:
        stream = events("api", (0, True), (10, False))
        [report] = evaluate_retry_budgets(
            stream, [RetryBudget("api", 0.4)], window_s=10
        )
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 0, OPEN, 1, 1, 1.0),
                CircuitTransition("api", 10, CLOSED, 1, 0, 0.0),
            ),
        )

    def test_window_boundary_keeps_events_just_inside(self) -> None:
        stream = events("api", (0, True), (9, False))
        [report] = evaluate_retry_budgets(
            stream, [RetryBudget("api", 0.4)], window_s=10
        )
        self.assertEqual(report.state, OPEN)
        self.assertEqual((report.requests, report.retries, report.ratio), (2, 1, 0.5))

    def test_zero_budget_opens_on_first_retry(self) -> None:
        stream = events("api", (0, False), (1, True))
        [report] = evaluate_retry_budgets(stream, [RetryBudget("api", 0)], window_s=5)
        self.assertEqual(
            report.transitions, (CircuitTransition("api", 1, OPEN, 2, 1, 0.5),)
        )

    def test_full_budget_never_opens(self) -> None:
        stream = events("api", (0, True), (1, True))
        [report] = evaluate_retry_budgets(stream, [RetryBudget("api", 1)], window_s=5)
        self.assertEqual(report.state, CLOSED)
        self.assertEqual(report.ratio, 1.0)

    def test_same_timestamp_events_are_evaluated_together(self) -> None:
        stream = events("api", (0, True), (0, False), (0, False))
        [report] = evaluate_retry_budgets(
            stream, [RetryBudget("api", 0.5)], window_s=5
        )
        self.assertEqual(report.transitions, ())

    def test_result_is_independent_of_input_order(self) -> None:
        stream = events("db", (3, True), (1, False), (2, True)) + events(
            "api", (5, True), (0, False), (5, False), (4, True)
        )
        budgets = [RetryBudget("db", 0.5), RetryBudget("api", 0.5)]
        forward = evaluate_retry_budgets(stream, budgets, window_s=10)
        backward = evaluate_retry_budgets(
            list(reversed(stream)), list(reversed(budgets)), window_s=10
        )
        self.assertEqual(forward, backward)
        self.assertEqual([report.service for report in forward], ["api", "db"])

    def test_services_are_tracked_independently(self) -> None:
        stream = events("api", (0, True)) + events("db", (0, False))
        reports = evaluate_retry_budgets(
            stream, [RetryBudget("api", 0.5), RetryBudget("db", 0.5)], window_s=5
        )
        self.assertEqual([report.state for report in reports], [OPEN, CLOSED])

    def test_rejects_invalid_window(self) -> None:
        for window_s in (0, -1, 1.5, True, "10"):
            with self.subTest(window_s=window_s):
                with self.assertRaisesRegex(ValueError, "window_s"):
                    evaluate_retry_budgets([], [], window_s=window_s)  # type: ignore[arg-type]

    def test_rejects_duplicate_budget(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate budget for service 'api'"):
            evaluate_retry_budgets(
                [], [RetryBudget("api", 0.1), RetryBudget("api", 0.2)], window_s=5
            )

    def test_rejects_event_without_budget(self) -> None:
        with self.assertRaisesRegex(ValueError, "no budget for service 'db'"):
            evaluate_retry_budgets(
                events("db", (0, False)), [RetryBudget("api", 0.1)], window_s=5
            )

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaisesRegex(ValueError, "budget must be a RetryBudget"):
            evaluate_retry_budgets([], [{"service": "api"}], window_s=5)  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "event must be a RetryEvent"):
            evaluate_retry_budgets(
                [{"service": "api", "timestamp": 0, "retry": False}],  # type: ignore[list-item]
                [RetryBudget("api", 0.1)],
                window_s=5,
            )


if __name__ == "__main__":
    unittest.main()
