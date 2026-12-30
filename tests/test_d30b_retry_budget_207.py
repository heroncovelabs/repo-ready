import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_retry_budget_207 import (
    BudgetStatus,
    CircuitTransition,
    RetryRecord,
    ServiceBudget,
    evaluate_retry_budgets,
    parse_record,
)


def rec(service: str, timestamp: int, retry: bool) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


def states(report) -> list[tuple[str, int, str]]:
    return [(t.service, t.timestamp, t.state) for t in report.transitions]


class TestServiceBudget(unittest.TestCase):
    def test_valid_budget_defaults(self) -> None:
        budget = ServiceBudget("api", 0.25, 60)
        self.assertEqual(budget.min_requests, 1)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 10  # type: ignore[misc]

    def test_ratio_boundaries_accepted(self) -> None:
        ServiceBudget("api", 0, 1)
        ServiceBudget("api", 1, 1)
        ServiceBudget("api", 1.0, 1, min_requests=1)

    def test_invalid_budgets_rejected(self) -> None:
        cases = [
            {"service": "", "max_retry_ratio": 0.5, "window_s": 10},
            {"service": "api\n", "max_retry_ratio": 0.5, "window_s": 10},
            {"service": " api", "max_retry_ratio": 0.5, "window_s": 10},
            {"service": "-api", "max_retry_ratio": 0.5, "window_s": 10},
            {"service": 7, "max_retry_ratio": 0.5, "window_s": 10},
            {"service": "api", "max_retry_ratio": -0.01, "window_s": 10},
            {"service": "api", "max_retry_ratio": 1.01, "window_s": 10},
            {"service": "api", "max_retry_ratio": float("nan"), "window_s": 10},
            {"service": "api", "max_retry_ratio": float("inf"), "window_s": 10},
            {"service": "api", "max_retry_ratio": True, "window_s": 10},
            {"service": "api", "max_retry_ratio": "0.5", "window_s": 10},
            {"service": "api", "max_retry_ratio": 0.5, "window_s": 0},
            {"service": "api", "max_retry_ratio": 0.5, "window_s": -5},
            {"service": "api", "max_retry_ratio": 0.5, "window_s": 1.5},
            {"service": "api", "max_retry_ratio": 0.5, "window_s": True},
            {"service": "api", "max_retry_ratio": 0.5, "window_s": 10, "min_requests": 0},
            {"service": "api", "max_retry_ratio": 0.5, "window_s": 10, "min_requests": False},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ServiceBudget(**kwargs)  # type: ignore[arg-type]


class TestParseRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        self.assertEqual(parse_record(rec("api", 0, True)), RetryRecord("api", 0, True))

    def test_malformed_records_rejected(self) -> None:
        cases = [
            None,
            ["api", 1, True],
            {"service": "api", "timestamp": 1},
            {"service": "api", "timestamp": 1, "retry": True, "extra": 1},
            rec("", 1, True),
            rec("api\n", 1, True),
            rec("api", -1, True),
            rec("api", 1.0, True),  # type: ignore[arg-type]
            rec("api", "1", True),  # type: ignore[arg-type]
            rec("api", True, True),  # type: ignore[arg-type]
            rec("api", 1, 1),  # type: ignore[arg-type]
            rec("api", 1, "yes"),  # type: ignore[arg-type]
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_record(raw)


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        report = evaluate_retry_budgets([], [])
        self.assertEqual((report.as_of, report.statuses, report.transitions), (0, (), ()))

    def test_budget_without_records_is_closed(self) -> None:
        report = evaluate_retry_budgets([], [ServiceBudget("api", 0.5, 10)], as_of=100)
        self.assertEqual(report.statuses, (BudgetStatus("api", 0, 0, 0.0, 0.5, False),))
        self.assertEqual(report.transitions, ())

    def test_opens_when_ratio_exceeds_budget_and_closes_after_window(self) -> None:
        budget = ServiceBudget("api", 0.5, 10)
        records = [rec("api", 0, False), rec("api", 1, True), rec("api", 2, True), rec("api", 20, False)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(states(report), [("api", 2, "open"), ("api", 20, "closed")])
        self.assertEqual(report.transitions[0], CircuitTransition("api", 2, "open", 3, 2, 2 / 3))
        self.assertEqual(report.statuses, (BudgetStatus("api", 1, 0, 0.0, 0.5, False),))

    def test_ratio_exactly_on_budget_stays_closed(self) -> None:
        budget = ServiceBudget("api", 0.3, 100)
        records = [rec("api", t, t < 3) for t in range(10)]
        report = evaluate_retry_budgets(records, [budget])
        # Every ratio up to 3/9 exceeds the budget; 3/10 at t=9 is exactly on it.
        self.assertEqual(states(report), [("api", 0, "open"), ("api", 9, "closed")])
        self.assertAlmostEqual(report.statuses[0].retry_ratio, 0.3)
        self.assertFalse(report.statuses[0].circuit_open)

    def test_window_lower_bound_is_exclusive(self) -> None:
        budget = ServiceBudget("api", 0.5, 10)
        records = [rec("api", 0, True), rec("api", 10, False)]
        report = evaluate_retry_budgets(records, [budget])
        # The retry at t=0 has left the window at t=10.
        self.assertEqual(states(report), [("api", 0, "open"), ("api", 10, "closed")])
        self.assertEqual(report.statuses[0].requests, 1)

    def test_min_requests_holds_circuit_closed(self) -> None:
        budget = ServiceBudget("api", 0.0, 60, min_requests=3)
        records = [rec("api", 0, True), rec("api", 1, True), rec("api", 2, False)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(states(report), [("api", 2, "open")])
        self.assertTrue(report.statuses[0].circuit_open)

    def test_zero_budget_opens_on_first_retry(self) -> None:
        budget = ServiceBudget("api", 0, 60)
        report = evaluate_retry_budgets([rec("api", 5, False), rec("api", 6, True)], [budget])
        self.assertEqual(states(report), [("api", 6, "open")])

    def test_full_budget_never_opens(self) -> None:
        budget = ServiceBudget("api", 1, 60)
        report = evaluate_retry_budgets([rec("api", t, True) for t in range(5)], [budget])
        self.assertEqual(report.transitions, ())

    def test_same_timestamp_records_evaluated_together(self) -> None:
        budget = ServiceBudget("api", 0.5, 10)
        records = [rec("api", 1, True), rec("api", 1, False), rec("api", 1, False)]
        for ordering in (records, list(reversed(records))):
            with self.subTest(ordering=ordering):
                self.assertEqual(evaluate_retry_budgets(ordering, [budget]).transitions, ())

    def test_as_of_expires_window_and_closes_circuit(self) -> None:
        budget = ServiceBudget("api", 0.5, 10)
        report = evaluate_retry_budgets([rec("api", 0, True)], [budget], as_of=10)
        self.assertEqual(states(report), [("api", 0, "open"), ("api", 10, "closed")])
        self.assertEqual(report.as_of, 10)
        self.assertEqual(report.statuses[0].requests, 0)

    def test_deterministic_across_input_order_and_services(self) -> None:
        budgets = [ServiceBudget("web", 0.5, 10), ServiceBudget("db", 0.25, 10)]
        records = [
            rec("web", 3, True),
            rec("db", 3, True),
            RetryRecord("db", 1, False),
            rec("web", 1, True),
        ]
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual(report, evaluate_retry_budgets(list(reversed(records)), list(reversed(budgets))))
        self.assertEqual(states(report), [("web", 1, "open"), ("db", 3, "open")])
        self.assertEqual([s.service for s in report.statuses], ["db", "web"])

    def test_invalid_inputs_rejected(self) -> None:
        budget = ServiceBudget("api", 0.5, 10)
        with self.assertRaisesRegex(ValueError, "no budget"):
            evaluate_retry_budgets([rec("other", 0, True)], [budget])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_retry_budgets([], [budget, ServiceBudget("api", 0.1, 5)])
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("api", 5, True)], [budget], as_of=4)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [budget], as_of=-1)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [budget], as_of=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("api", 1, True), "bad"], [budget])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
