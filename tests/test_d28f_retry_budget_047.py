import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_retry_budget_047 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    ServiceBudget,
    ServiceStatus,
    evaluate_retry_budgets,
    parse_record,
)


def rec(timestamp: int, service: str, is_retry: bool) -> RequestRecord:
    return RequestRecord(timestamp=timestamp, service=service, is_retry=is_retry)


class TestServiceBudget(unittest.TestCase):
    def test_accepts_boundary_values(self) -> None:
        ServiceBudget("api", 0.0, 1)
        ServiceBudget("api", 1.0, 1, min_requests=1)
        ServiceBudget("api", 1, 60)

    def test_rejects_invalid_values(self) -> None:
        cases = [
            (("", 0.5, 10), ValueError),
            (("  ", 0.5, 10), ValueError),
            ((None, 0.5, 10), TypeError),
            (("api", -0.01, 10), ValueError),
            (("api", 1.01, 10), ValueError),
            (("api", float("nan"), 10), ValueError),
            (("api", True, 10), TypeError),
            (("api", "0.5", 10), TypeError),
            (("api", 0.5, 0), ValueError),
            (("api", 0.5, 1.5), TypeError),
            (("api", 0.5, True), TypeError),
        ]
        for args, error in cases:
            with self.subTest(args=args), self.assertRaises(error):
                ServiceBudget(*args)
        with self.assertRaises(ValueError):
            ServiceBudget("api", 0.5, 10, min_requests=0)

    def test_is_frozen(self) -> None:
        budget = ServiceBudget("api", 0.5, 10)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 20  # type: ignore[misc]


class TestParseRecord(unittest.TestCase):
    def test_parses_valid_mapping(self) -> None:
        self.assertEqual(
            parse_record({"timestamp": 5, "service": "api", "is_retry": True}),
            rec(5, "api", True),
        )

    def test_rejects_malformed_records(self) -> None:
        cases = [
            (["not", "a", "mapping"], TypeError),
            ({"timestamp": 1, "service": "api"}, ValueError),
            ({}, ValueError),
            ({"timestamp": -1, "service": "api", "is_retry": False}, ValueError),
            ({"timestamp": "1", "service": "api", "is_retry": False}, TypeError),
            ({"timestamp": False, "service": "api", "is_retry": False}, TypeError),
            ({"timestamp": 1, "service": "", "is_retry": False}, ValueError),
            ({"timestamp": 1, "service": 7, "is_retry": False}, TypeError),
            ({"timestamp": 1, "service": "api", "is_retry": 1}, TypeError),
        ]
        for raw, error in cases:
            with self.subTest(raw=raw), self.assertRaises(error):
                parse_record(raw)  # type: ignore[arg-type]

    def test_missing_fields_are_named(self) -> None:
        with self.assertRaisesRegex(ValueError, "service, is_retry"):
            parse_record({"timestamp": 1})


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        report = evaluate_retry_budgets([], [])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.statuses, ())

    def test_budget_without_records_stays_closed(self) -> None:
        report = evaluate_retry_budgets([], [ServiceBudget("api", 0.5, 10)])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.statuses, (ServiceStatus("api", CLOSED, 0, 0, 0.0),))

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        records = [rec(0, "api", False), rec(1, "api", True), rec(2, "api", True)]
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5, 10)])
        # 1/2 is exactly at the budget and does not open; 2/3 exceeds it.
        self.assertEqual(report.transitions, (CircuitTransition(2, "api", OPEN, 2, 3, 2 / 3),))
        self.assertEqual(report.statuses, (ServiceStatus("api", OPEN, 2, 3, 2 / 3),))

    def test_min_requests_defers_opening(self) -> None:
        records = [rec(0, "api", True), rec(1, "api", True), rec(2, "api", False)]
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5, 10, min_requests=3)])
        self.assertEqual(report.transitions, (CircuitTransition(2, "api", OPEN, 2, 3, 2 / 3),))

    def test_closes_when_ratio_recovers(self) -> None:
        records = [
            rec(0, "api", True),
            rec(1, "api", False),
            rec(2, "api", False),
        ]
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5, 10)])
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(0, "api", OPEN, 1, 1, 1.0),
                CircuitTransition(1, "api", CLOSED, 1, 2, 0.5),
            ),
        )
        self.assertEqual(report.statuses[0].state, CLOSED)

    def test_window_eviction_is_half_open(self) -> None:
        records = [rec(0, "api", True), rec(10, "api", False), rec(19, "api", False)]
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.0, 10)])
        # The retry at t=0 leaves the window exactly at t=10.
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(0, "api", OPEN, 1, 1, 1.0),
                CircuitTransition(10, "api", CLOSED, 0, 1, 0.0),
            ),
        )
        self.assertEqual(report.statuses, (ServiceStatus("api", CLOSED, 0, 2, 0.0),))

    def test_full_budget_never_opens(self) -> None:
        records = [rec(t, "api", True) for t in range(5)]
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 1.0, 3)])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.statuses, (ServiceStatus("api", CLOSED, 3, 3, 1.0),))

    def test_services_are_tracked_independently(self) -> None:
        records = [rec(0, "db", True), rec(0, "api", False), rec(1, "api", True)]
        budgets = [ServiceBudget("db", 0.5, 5), ServiceBudget("api", 0.5, 5)]
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual(report.transitions, (CircuitTransition(0, "db", OPEN, 1, 1, 1.0),))
        self.assertEqual([s.service for s in report.statuses], ["api", "db"])
        self.assertEqual([s.state for s in report.statuses], [CLOSED, OPEN])

    def test_ordering_is_deterministic(self) -> None:
        records = [
            rec(3, "api", True),
            rec(1, "db", True),
            rec(1, "api", True),
            rec(2, "api", False),
        ]
        budgets = [ServiceBudget("db", 0.5, 10), ServiceBudget("api", 0.5, 10)]
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(1, "api", OPEN, 1, 1, 1.0),
                CircuitTransition(1, "db", OPEN, 1, 1, 1.0),
                CircuitTransition(2, "api", CLOSED, 1, 2, 0.5),
                CircuitTransition(3, "api", OPEN, 2, 3, 2 / 3),
            ),
        )
        self.assertEqual(report, evaluate_retry_budgets(list(reversed(records)), reversed(budgets)))

    def test_same_timestamp_keeps_input_order(self) -> None:
        records = [rec(0, "api", True), rec(0, "api", False)]
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5, 10)])
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(0, "api", OPEN, 1, 1, 1.0),
                CircuitTransition(0, "api", CLOSED, 1, 2, 0.5),
            ),
        )

    def test_accepts_mapping_records(self) -> None:
        records = [{"timestamp": 0, "service": "api", "is_retry": True}]
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5, 10)])
        self.assertEqual(report.transitions, (CircuitTransition(0, "api", OPEN, 1, 1, 1.0),))

    def test_rejects_unknown_service(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 0 references unknown service 'db'"):
            evaluate_retry_budgets([rec(0, "db", True)], [ServiceBudget("api", 0.5, 10)])

    def test_rejects_duplicate_budget(self) -> None:
        budgets = [ServiceBudget("api", 0.5, 10), ServiceBudget("api", 0.2, 5)]
        with self.assertRaisesRegex(ValueError, "duplicate budget"):
            evaluate_retry_budgets([], budgets)

    def test_rejects_non_budget_entries(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]

    def test_rejects_malformed_mapping_record(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([{"timestamp": 0}], [ServiceBudget("api", 0.5, 10)])


if __name__ == "__main__":
    unittest.main()
