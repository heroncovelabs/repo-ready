import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_retry_budget_107 import (
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    ServiceBudgetReport,
    evaluate_retry_budgets,
)


def rec(service: str, timestamp: float, retry: bool) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


class TestRetryBudget(unittest.TestCase):
    def test_valid_budget_strips_service(self) -> None:
        budget = RetryBudget(service=" api ", max_retry_ratio=0.2, window_s=10)
        self.assertEqual(budget.service, "api")
        self.assertEqual(budget.min_requests, 1)

    def test_boundary_values_accepted(self) -> None:
        RetryBudget("a", 0, 0.001)
        RetryBudget("a", 1, 1e9, min_requests=1)

    def test_invalid_budgets_raise(self) -> None:
        cases = [
            {"service": "", "max_retry_ratio": 0.1, "window_s": 1},
            {"service": "  ", "max_retry_ratio": 0.1, "window_s": 1},
            {"service": 7, "max_retry_ratio": 0.1, "window_s": 1},
            {"service": "a", "max_retry_ratio": -0.01, "window_s": 1},
            {"service": "a", "max_retry_ratio": 1.01, "window_s": 1},
            {"service": "a", "max_retry_ratio": True, "window_s": 1},
            {"service": "a", "max_retry_ratio": "0.1", "window_s": 1},
            {"service": "a", "max_retry_ratio": float("nan"), "window_s": 1},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": 0},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": -5},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": float("inf")},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": 1, "min_requests": 0},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": 1, "min_requests": 2.0},
            {"service": "a", "max_retry_ratio": 0.1, "window_s": 1, "min_requests": True},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryBudget(**kwargs)  # type: ignore[arg-type]

    def test_budget_is_frozen(self) -> None:
        budget = RetryBudget("a", 0.1, 1)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 2  # type: ignore[misc]


class TestRequestRecord(unittest.TestCase):
    def test_from_mapping(self) -> None:
        self.assertEqual(
            RequestRecord.from_mapping(rec(" api ", 3, True)),
            RequestRecord(service="api", timestamp=3, retry=True),
        )

    def test_malformed_records_raise(self) -> None:
        cases = [
            {"timestamp": 1, "retry": False},
            {"service": "a", "retry": False},
            {"service": "a", "timestamp": 1},
            rec("", 1, False),
            rec("a", -1, False),
            rec("a", "1", False),
            rec("a", True, False),
            rec("a", float("nan"), False),
            rec("a", 1, 1),
            rec("a", 1, "yes"),
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                RequestRecord.from_mapping(raw)

    def test_non_mapping_raises(self) -> None:
        with self.assertRaises(ValueError):
            RequestRecord.from_mapping(["a", 1, True])  # type: ignore[arg-type]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], []), [])
        (report,) = evaluate_retry_budgets([], [RetryBudget("api", 0.1, 10)])
        self.assertEqual(report, ServiceBudgetReport("api", 0, 0, 0.0, False, ()))

    def test_within_budget_stays_closed(self) -> None:
        records = [rec("api", t, t == 3) for t in range(5)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.25, 10)])
        self.assertEqual((report.requests, report.retries), (5, 1))
        self.assertAlmostEqual(report.retry_ratio, 0.2)
        self.assertFalse(report.circuit_open)
        self.assertEqual(report.transitions, ())

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        records = [rec("api", 0, False), rec("api", 1, True)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.5, 10)])
        self.assertEqual(report.retry_ratio, 0.5)
        self.assertFalse(report.circuit_open)

    def test_opens_then_closes_as_window_slides(self) -> None:
        records = [
            rec("api", 0, False),
            rec("api", 1, True),
            rec("api", 2, True),
            rec("api", 12, False),
            rec("api", 13, False),
        ]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.5, 10)])
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 2, "open", 2 / 3),
                CircuitTransition("api", 12, "closed", 0.0),
            ),
        )
        self.assertFalse(report.circuit_open)
        self.assertEqual((report.requests, report.retries), (2, 0))

    def test_window_excludes_lower_bound(self) -> None:
        records = [rec("api", 0, True), rec("api", 10, False)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.0, 10)])
        self.assertEqual((report.requests, report.retries), (1, 0))
        self.assertEqual([t.state for t in report.transitions], ["open", "closed"])

    def test_min_requests_suppresses_early_open(self) -> None:
        records = [rec("api", 0, True), rec("api", 1, True), rec("api", 2, False)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.5, 10, min_requests=3)])
        self.assertTrue(report.circuit_open)
        self.assertEqual(report.transitions, (CircuitTransition("api", 2, "open", 2 / 3),))

    def test_full_retry_budget_never_opens(self) -> None:
        records = [rec("api", t, True) for t in range(3)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 1, 10)])
        self.assertEqual(report.retry_ratio, 1.0)
        self.assertFalse(report.circuit_open)

    def test_services_are_isolated_and_sorted(self) -> None:
        records = [rec("web", 0, True), rec("api", 0, False), rec("db", 0, True)]
        budgets = [RetryBudget("web", 0.5, 5), RetryBudget("db", 1, 5), RetryBudget("api", 0.5, 5)]
        reports = evaluate_retry_budgets(records, budgets)
        self.assertEqual([r.service for r in reports], ["api", "db", "web"])
        self.assertEqual([r.circuit_open for r in reports], [False, False, True])

    def test_order_independent_of_input_order(self) -> None:
        records = [rec("api", t % 7, t % 3 == 0) for t in range(20)] + [rec("web", 1, True)]
        budgets = [RetryBudget("api", 0.3, 4), RetryBudget("web", 0.5, 4)]
        forward = evaluate_retry_budgets(records, budgets)
        backward = evaluate_retry_budgets(list(reversed(records)), list(reversed(budgets)))
        self.assertEqual(forward, backward)

    def test_same_timestamp_replays_successes_first(self) -> None:
        records = [rec("api", 5, True), rec("api", 5, False)]
        (report,) = evaluate_retry_budgets(records, [RetryBudget("api", 0.5, 10)])
        self.assertEqual(report.transitions, ())

    def test_accepts_record_instances_and_generators(self) -> None:
        records = (RequestRecord("api", t, True) for t in range(2))
        (report,) = evaluate_retry_budgets(records, iter([RetryBudget("api", 0.5, 10)]))
        self.assertEqual(report.transitions, (CircuitTransition("api", 0, "open", 1.0),))

    def test_unknown_service_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("other", 0, False)], [RetryBudget("api", 0.5, 10)])

    def test_duplicate_budget_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [RetryBudget("api", 0.5, 10), RetryBudget(" api", 0.2, 5)])

    def test_non_budget_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([{"service": "api"}], [RetryBudget("api", 0.5, 10)])

    def test_report_is_frozen(self) -> None:
        (report,) = evaluate_retry_budgets([], [RetryBudget("api", 0.5, 10)])
        with self.assertRaises(FrozenInstanceError):
            report.circuit_open = True  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
