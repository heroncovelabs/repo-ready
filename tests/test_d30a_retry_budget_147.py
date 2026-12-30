import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_retry_budget_147 import (
    CircuitTransition,
    RequestRecord,
    ServiceBudget,
    ServiceStatus,
    evaluate_retry_budget,
    parse_budget,
    parse_record,
)


def rec(timestamp: int, service: str, retry: bool) -> RequestRecord:
    return RequestRecord(timestamp=timestamp, service=service, retry=retry)


class TestEvaluateRetryBudget(unittest.TestCase):
    def test_opens_when_ratio_exceeds_budget_and_closes_after_window(self) -> None:
        records = [rec(0, "api", False), rec(1, "api", True), rec(2, "api", True)]
        report = evaluate_retry_budget(records, [ServiceBudget("api", 0.5)], window_s=10)
        self.assertEqual(
            report.transitions,
            (CircuitTransition(2, "api", "open", 3, 2),),
        )
        self.assertEqual(report.statuses, (ServiceStatus("api", 3, 2, "open"),))

        later = records + [rec(12, "api", False)]
        report = evaluate_retry_budget(later, [ServiceBudget("api", 0.5)], window_s=10)
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(2, "api", "open", 3, 2),
                CircuitTransition(12, "api", "closed", 1, 0),
            ),
        )

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        records = [rec(0, "api", False), rec(0, "api", True)]
        report = evaluate_retry_budget(records, [ServiceBudget("api", 0.5)], window_s=5)
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.statuses[0].state, "closed")
        self.assertEqual(report.statuses[0].retry_ratio, 0.5)

    def test_exact_fraction_comparison_at_float_boundary(self) -> None:
        # 0.1 as a float is slightly above 1/10, so 1 retry in 10 stays closed.
        records = [rec(0, "api", i == 0) for i in range(10)]
        report = evaluate_retry_budget(records, [ServiceBudget("api", 0.1)], window_s=1)
        self.assertEqual(report.transitions, ())

    def test_window_boundary_is_exclusive_of_oldest_edge(self) -> None:
        budget = [ServiceBudget("api", 0.0)]
        report = evaluate_retry_budget(
            [rec(0, "api", True), rec(4, "api", False)], budget, window_s=5
        )
        self.assertEqual(report.statuses, (ServiceStatus("api", 2, 1, "open"),))
        report = evaluate_retry_budget(
            [rec(0, "api", True), rec(5, "api", False)], budget, window_s=5
        )
        self.assertEqual(report.statuses, (ServiceStatus("api", 1, 0, "closed"),))
        self.assertEqual(
            [t.state for t in report.transitions], ["open", "closed"]
        )

    def test_min_requests_gates_opening(self) -> None:
        budget = [ServiceBudget("api", 0.0, min_requests=3)]
        report = evaluate_retry_budget(
            [rec(0, "api", True), rec(1, "api", True)], budget, window_s=60
        )
        self.assertEqual(report.transitions, ())
        report = evaluate_retry_budget(
            [rec(0, "api", True), rec(1, "api", True), rec(2, "api", False)],
            budget,
            window_s=60,
        )
        self.assertEqual(report.transitions, (CircuitTransition(2, "api", "open", 3, 2),))

    def test_eviction_closes_idle_service_at_other_service_timestamp(self) -> None:
        budgets = [ServiceBudget("api", 0.0), ServiceBudget("db", 0.5)]
        records = [rec(0, "api", True), rec(3, "db", False)]
        report = evaluate_retry_budget(records, budgets, window_s=2)
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(0, "api", "open", 1, 1),
                CircuitTransition(3, "api", "closed", 0, 0),
            ),
        )
        self.assertEqual(
            report.statuses,
            (ServiceStatus("api", 0, 0, "closed"), ServiceStatus("db", 1, 0, "closed")),
        )

    def test_result_is_independent_of_input_order(self) -> None:
        budgets = [ServiceBudget("db", 0.25), ServiceBudget("api", 0.5)]
        records = [
            rec(1, "db", True),
            rec(1, "api", True),
            rec(0, "api", False),
            rec(2, "db", False),
            rec(1, "db", False),
            rec(0, "api", True),
        ]
        forward = evaluate_retry_budget(records, budgets, window_s=3)
        backward = evaluate_retry_budget(reversed(records), reversed(budgets), window_s=3)
        self.assertEqual(forward, backward)
        self.assertEqual([s.service for s in forward.statuses], ["api", "db"])
        self.assertEqual(
            forward.transitions,
            (
                CircuitTransition(1, "api", "open", 3, 2),
                CircuitTransition(1, "db", "open", 2, 1),
            ),
        )

    def test_empty_records_report_all_budgets_closed(self) -> None:
        report = evaluate_retry_budget([], [ServiceBudget("b", 0.1), ServiceBudget("a", 1)], 1)
        self.assertEqual(report.transitions, ())
        self.assertEqual(
            report.statuses,
            (ServiceStatus("a", 0, 0, "closed"), ServiceStatus("b", 0, 0, "closed")),
        )
        self.assertEqual(report.statuses[0].retry_ratio, 0.0)

    def test_empty_budgets_and_records(self) -> None:
        report = evaluate_retry_budget([], [], window_s=1)
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.statuses, ())

    def test_full_budget_never_opens(self) -> None:
        records = [rec(i, "api", True) for i in range(5)]
        report = evaluate_retry_budget(records, [ServiceBudget("api", 1.0)], window_s=10)
        self.assertEqual(report.transitions, ())

    def test_accepts_mappings(self) -> None:
        report = evaluate_retry_budget(
            [{"timestamp": 0, "service": "api", "retry": True}],
            [{"service": "api", "max_retry_ratio": 0}],
            window_s=1,
        )
        self.assertEqual(report.transitions, (CircuitTransition(0, "api", "open", 1, 1),))

    def test_results_are_frozen(self) -> None:
        report = evaluate_retry_budget([], [ServiceBudget("api", 0.5)], 1)
        with self.assertRaises(FrozenInstanceError):
            report.statuses[0].state = "open"  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_window_validation(self) -> None:
        budgets = [ServiceBudget("api", 0.5)]
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                evaluate_retry_budget([], budgets, window_s=bad)
        for bad in (True, 1.5, "10", None):
            with self.assertRaises(TypeError):
                evaluate_retry_budget([], budgets, window_s=bad)  # type: ignore[arg-type]

    def test_unknown_service_and_duplicate_budget(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget([rec(0, "db", False)], [ServiceBudget("api", 0.5)], 1)
        with self.assertRaises(ValueError):
            evaluate_retry_budget(
                [], [ServiceBudget("api", 0.5), ServiceBudget("api", 0.1)], 1
            )

    def test_non_mapping_entries_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget([("api", 0, True)], [ServiceBudget("api", 0.5)], 1)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_retry_budget([], ["api"], 1)  # type: ignore[list-item]

    def test_record_field_validation(self) -> None:
        with self.assertRaises(ValueError):
            rec(-1, "api", False)
        for bad in (True, 1.0, "1", None):
            with self.assertRaises(TypeError):
                rec(bad, "api", False)  # type: ignore[arg-type]
        for bad in (0, 1, "yes", None):
            with self.assertRaises(TypeError):
                rec(0, "api", bad)  # type: ignore[arg-type]

    def test_service_name_validation(self) -> None:
        for bad in ("", "API", "-api", "api\n", " api", "api svc", "a" * 64):
            with self.assertRaises(ValueError, msg=repr(bad)):
                rec(0, bad, False)
            with self.assertRaises(ValueError, msg=repr(bad)):
                ServiceBudget(bad, 0.5)
        with self.assertRaises(TypeError):
            rec(0, None, False)  # type: ignore[arg-type]
        self.assertEqual(rec(0, "a" * 63, False).service, "a" * 63)
        self.assertEqual(rec(0, "svc-1.v2_x", False).service, "svc-1.v2_x")

    def test_budget_field_validation(self) -> None:
        for bad in (-0.01, 1.01, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ServiceBudget("api", bad)
        for bad in (True, "0.5", None):
            with self.assertRaises(TypeError):
                ServiceBudget("api", bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ServiceBudget("api", 0.5, min_requests=0)
        with self.assertRaises(TypeError):
            ServiceBudget("api", 0.5, min_requests=2.0)  # type: ignore[arg-type]
        self.assertEqual(ServiceBudget("api", 0).max_retry_ratio, 0)
        self.assertEqual(ServiceBudget("api", 1).max_retry_ratio, 1)


class TestParsers(unittest.TestCase):
    def test_parse_record(self) -> None:
        self.assertEqual(
            parse_record({"timestamp": 3, "service": "api", "retry": True}),
            rec(3, "api", True),
        )
        with self.assertRaises(ValueError):
            parse_record({"timestamp": 3, "service": "api"})
        with self.assertRaises(ValueError):
            parse_record({"timestamp": 3, "service": "api", "retry": True, "x": 1})
        with self.assertRaises(TypeError):
            parse_record([("timestamp", 3)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_record({"timestamp": "3", "service": "api", "retry": True})

    def test_parse_budget(self) -> None:
        self.assertEqual(
            parse_budget({"service": "api", "max_retry_ratio": 0.2}),
            ServiceBudget("api", 0.2, 1),
        )
        self.assertEqual(
            parse_budget({"service": "api", "max_retry_ratio": 0.2, "min_requests": 5}),
            ServiceBudget("api", 0.2, 5),
        )
        with self.assertRaises(ValueError):
            parse_budget({"service": "api"})
        with self.assertRaises(ValueError):
            parse_budget({"service": "api", "max_retry_ratio": 0.2, "extra": 1})
        with self.assertRaises(ValueError):
            parse_budget({"service": "api", "max_retry_ratio": 2})


if __name__ == "__main__":
    unittest.main()
