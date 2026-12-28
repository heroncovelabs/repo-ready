import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_retry_budget_227 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    ServiceReport,
    evaluate_retry_budgets,
    parse_record,
)


def rec(service: str, timestamp: float, retry: bool = False) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


class TestRetryBudget(unittest.TestCase):
    def test_valid_budget_and_defaults(self) -> None:
        budget = RetryBudget("api", 0.2, 60)
        self.assertEqual(budget.min_requests, 1)
        self.assertEqual(RetryBudget("api", 0, 0.5, 3).max_retry_ratio, 0)
        self.assertEqual(RetryBudget("api", 1.0, 1).max_retry_ratio, 1.0)

    def test_invalid_budgets_raise(self) -> None:
        cases = [
            {"service": "", "max_retry_ratio": 0.1, "window_s": 10},
            {"service": "  ", "max_retry_ratio": 0.1, "window_s": 10},
            {"service": 7, "max_retry_ratio": 0.1, "window_s": 10},
            {"service": "a", "max_retry_ratio": -0.01, "window_s": 10},
            {"service": "a", "max_retry_ratio": 1.01, "window_s": 10},
            {"service": "a", "max_retry_ratio": float("nan"), "window_s": 10},
            {"service": "a", "max_retry_ratio": True, "window_s": 10},
            {"service": "a", "max_retry_ratio": "0.1", "window_s": 10},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": 0},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": -5},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": float("inf")},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": "10"},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": 10, "min_requests": 0},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": 10, "min_requests": 2.0},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": 10, "min_requests": True},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryBudget(**kwargs)  # type: ignore[arg-type]

    def test_budget_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            RetryBudget("api", 0.2, 60).window_s = 1  # type: ignore[misc]


class TestParseRecord(unittest.TestCase):
    def test_parses_valid_record(self) -> None:
        self.assertEqual(parse_record(rec("api", 1.5, True)), RequestRecord("api", 1.5, True))
        self.assertEqual(parse_record(rec("api", 0)), RequestRecord("api", 0, False))

    def test_malformed_records_raise(self) -> None:
        cases = [
            {"timestamp": 1, "retry": False},
            rec("", 1),
            rec(" ", 1),
            {"service": None, "timestamp": 1, "retry": False},
            {"service": "api", "retry": False},
            rec("api", -1),
            rec("api", float("nan")),
            rec("api", float("inf")),
            {"service": "api", "timestamp": "1", "retry": False},
            {"service": "api", "timestamp": True, "retry": False},
            {"service": "api", "timestamp": 1},
            {"service": "api", "timestamp": 1, "retry": 1},
            {"service": "api", "timestamp": 1, "retry": "yes"},
        ]
        for item in cases:
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_record(item)

    def test_non_mapping_raises(self) -> None:
        for item in (None, ["api", 1, False], "api"):
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_record(item)  # type: ignore[arg-type]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], []), [])
        self.assertEqual(
            evaluate_retry_budgets([], [RetryBudget("api", 0.1, 10)]),
            [ServiceReport("api", CLOSED, 0, 0, 0.0, ())],
        )

    def test_within_budget_stays_closed(self) -> None:
        records = [rec("api", t) for t in range(4)] + [rec("api", 4, True)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.2, 60)])
        self.assertEqual(report, ServiceReport("api", CLOSED, 5, 1, 0.2, ()))

    def test_ratio_at_budget_boundary_does_not_open(self) -> None:
        records = [rec("api", 0), rec("api", 1, True)]
        (at_limit,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.5, 60)])
        self.assertEqual(at_limit.state, CLOSED)
        (over,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.49, 60)])
        self.assertEqual(over.state, OPEN)

    def test_opens_and_closes_deterministically(self) -> None:
        records = [
            rec("api", 0),
            rec("api", 1, True),
            rec("api", 2, True),
            rec("api", 12),
            rec("api", 13),
        ]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.5, 10)])
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 2, OPEN, 3, 2, 2 / 3),
                CircuitTransition("api", 12, CLOSED, 1, 0, 0.0),
            ),
        )
        self.assertEqual(report.state, CLOSED)
        self.assertEqual((report.requests, report.retries), (2, 0))

    def test_window_excludes_records_exactly_window_old(self) -> None:
        records = [rec("api", 0, True), rec("api", 10)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.5, 10)])
        self.assertEqual((report.requests, report.retries), (1, 0))
        self.assertEqual(report.transitions[0], CircuitTransition("api", 0, OPEN, 1, 1, 1.0))
        self.assertEqual(report.transitions[-1], CircuitTransition("api", 10, CLOSED, 1, 0, 0.0))

        records = [rec("api", 0, True), rec("api", 9.5)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.4, 10)])
        self.assertEqual((report.requests, report.retries, report.state), (2, 1, OPEN))

    def test_min_requests_gates_opening(self) -> None:
        records = [rec("api", 0, True), rec("api", 1, True), rec("api", 2, True)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.0, 60, min_requests=3)])
        self.assertEqual(report.transitions, (CircuitTransition("api", 2, OPEN, 3, 3, 1.0),))

    def test_zero_budget_opens_on_first_retry(self) -> None:
        records = [rec("api", 0), rec("api", 1, True)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.0, 60)])
        self.assertEqual([t.timestamp for t in report.transitions], [1])

    def test_full_budget_never_opens(self) -> None:
        records = [rec("api", t, True) for t in range(5)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 1.0, 60)])
        self.assertEqual((report.state, report.transitions), (CLOSED, ()))

    def test_same_timestamp_records_applied_together(self) -> None:
        budgets = [RetryBudget("api", 0.5, 60)]
        records = [rec("api", 5, True), rec("api", 5), rec("api", 5)]
        for ordering in (records, records[::-1]):
            with self.subTest(ordering=ordering):
                (report,) = evaluate_retry_budgets(ordering, budgets)
                self.assertEqual(report.transitions, ())

    def test_services_are_independent_and_sorted(self) -> None:
        budgets = [RetryBudget("web", 0.1, 60), RetryBudget("api", 0.9, 60)]
        records = [rec("web", 0, True), rec("api", 0, True), rec("api", 1)]
        reports = evaluate_retry_budgets(records, budgets)
        self.assertEqual([r.service for r in reports], ["api", "web"])
        self.assertEqual([r.state for r in reports], [CLOSED, OPEN])

    def test_order_independent_of_input_order(self) -> None:
        budgets = [RetryBudget("api", 0.3, 5), RetryBudget("db", 0.5, 3, min_requests=2)]
        records = [
            rec("api", 3, True),
            rec("db", 1, True),
            rec("api", 0),
            rec("db", 2, True),
            rec("api", 1.5, True),
            rec("db", 7),
            rec("api", 9),
        ]
        forward = evaluate_retry_budgets(records, budgets)
        backward = evaluate_retry_budgets(list(reversed(records)), list(reversed(budgets)))
        self.assertEqual(forward, backward)

    def test_accepts_generators(self) -> None:
        records = (rec("api", t, t % 2 == 0) for t in range(4))
        budgets = (b for b in [RetryBudget("api", 0.6, 60)])
        (report,) = evaluate_retry_budgets(records, budgets)
        self.assertEqual((report.requests, report.retries, report.state), (4, 2, CLOSED))

    def test_unknown_service_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("cache", 0)], [RetryBudget("api", 0.1, 10)])

    def test_duplicate_budget_raises(self) -> None:
        budgets = [RetryBudget("api", 0.1, 10), RetryBudget("api", 0.2, 10)]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], budgets)

    def test_non_budget_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([{"service": "api", "timestamp": 0}], [RetryBudget("api", 0.1, 10)])

    def test_report_is_frozen(self) -> None:
        (report,) = evaluate_retry_budgets([], [RetryBudget("api", 0.1, 10)])
        with self.assertRaises(FrozenInstanceError):
            report.state = OPEN  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
