import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_retry_budget_187 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    CIRCUITS,
    ErrorBudget,
    RetryRecord,
    ServiceRetryStatus,
    evaluate_retry_budgets,
)

NOW = 1000.0


def rec(service: str, at: float, retried: bool) -> RetryRecord:
    return RetryRecord(service=service, at=at, retried=retried)


class TestDataclasses(unittest.TestCase):
    def test_circuit_constants(self) -> None:
        self.assertEqual(CIRCUITS, ("closed", "open"))
        self.assertEqual(CIRCUIT_CLOSED, "closed")
        self.assertEqual(CIRCUIT_OPEN, "open")

    def test_records_are_frozen(self) -> None:
        record = rec("api", 1.0, False)
        with self.assertRaises(FrozenInstanceError):
            record.retried = True  # type: ignore[misc]

    def test_budget_accepts_boundary_ratios(self) -> None:
        self.assertEqual(ErrorBudget("api", 0).max_retry_ratio, 0.0)
        self.assertEqual(ErrorBudget("api", 1).max_retry_ratio, 1.0)
        self.assertEqual(ErrorBudget("api", 0.25).max_retry_ratio, 0.25)

    def test_record_accepts_int_timestamp(self) -> None:
        self.assertEqual(rec("api", 5, True).at, 5)

    def test_budget_rejects_bad_service(self) -> None:
        with self.assertRaises(TypeError):
            ErrorBudget(None, 0.1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ErrorBudget("  ", 0.1)

    def test_budget_rejects_bad_ratio(self) -> None:
        for bad in (-0.1, 1.5, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ErrorBudget("api", bad)
        for bad in ("0.1", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ErrorBudget("api", bad)  # type: ignore[arg-type]

    def test_record_rejects_bad_fields(self) -> None:
        with self.assertRaises(TypeError):
            RetryRecord(service=1, at=1.0, retried=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryRecord(service="", at=1.0, retried=False)
        with self.assertRaises(TypeError):
            RetryRecord(service="api", at="1", retried=False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryRecord(service="api", at=True, retried=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryRecord(service="api", at=float("nan"), retried=False)
        with self.assertRaises(TypeError):
            RetryRecord(service="api", at=1.0, retried=1)  # type: ignore[arg-type]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs_yield_no_statuses(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], [], now=NOW), [])

    def test_no_records_is_closed_with_zero_ratio(self) -> None:
        result = evaluate_retry_budgets([], [ErrorBudget("api", 0.0)], now=NOW)
        self.assertEqual(
            result,
            [
                ServiceRetryStatus(
                    service="api",
                    requests=0,
                    retries=0,
                    retry_ratio=0.0,
                    max_retry_ratio=0.0,
                    circuit=CIRCUIT_CLOSED,
                )
            ],
        )

    def test_ratio_within_budget_stays_closed(self) -> None:
        records = [rec("api", 999, True), rec("api", 998, False), rec("api", 997, False)]
        (status,) = evaluate_retry_budgets(records, [ErrorBudget("api", 0.5)], now=NOW)
        self.assertEqual(status.requests, 3)
        self.assertEqual(status.retries, 1)
        self.assertAlmostEqual(status.retry_ratio, 1 / 3)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        records = [rec("api", 999, True), rec("api", 998, False)]
        (status,) = evaluate_retry_budgets(records, [ErrorBudget("api", 0.5)], now=NOW)
        self.assertEqual(status.retry_ratio, 0.5)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)

    def test_ratio_above_budget_opens_circuit(self) -> None:
        records = [rec("api", 999, True), rec("api", 998, True), rec("api", 997, False)]
        (status,) = evaluate_retry_budgets(records, [ErrorBudget("api", 0.5)], now=NOW)
        self.assertEqual(status.circuit, CIRCUIT_OPEN)
        self.assertEqual(status.max_retry_ratio, 0.5)

    def test_min_requests_gates_opening(self) -> None:
        records = [rec("api", 999, True)]
        budget = [ErrorBudget("api", 0.1)]
        (status,) = evaluate_retry_budgets(records, budget, now=NOW, min_requests=2)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)
        (status,) = evaluate_retry_budgets(records, budget, now=NOW, min_requests=1)
        self.assertEqual(status.circuit, CIRCUIT_OPEN)

    def test_window_bounds_are_half_open(self) -> None:
        budget = [ErrorBudget("api", 0.0)]
        # window is (now - 60, now]: 940 is excluded, 941 and 1000 are included
        records = [rec("api", 940, True), rec("api", 941, True), rec("api", 1000, False)]
        (status,) = evaluate_retry_budgets(records, budget, now=NOW, window_seconds=60)
        self.assertEqual(status.requests, 2)
        self.assertEqual(status.retries, 1)
        self.assertEqual(status.circuit, CIRCUIT_OPEN)

    def test_records_outside_window_are_ignored(self) -> None:
        records = [rec("api", 1001, True), rec("api", 10, True)]
        (status,) = evaluate_retry_budgets(records, [ErrorBudget("api", 0.0)], now=NOW)
        self.assertEqual(status.requests, 0)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)

    def test_records_for_unbudgeted_services_are_ignored(self) -> None:
        records = [rec("db", 999, True), rec("api", 999, False)]
        result = evaluate_retry_budgets(records, [ErrorBudget("api", 0.0)], now=NOW)
        self.assertEqual([s.service for s in result], ["api"])
        self.assertEqual(result[0].requests, 1)

    def test_output_sorted_by_service(self) -> None:
        budgets = [ErrorBudget("zeta", 0.5), ErrorBudget("alpha", 0.5), ErrorBudget("mid", 0.5)]
        result = evaluate_retry_budgets([], budgets, now=NOW)
        self.assertEqual([s.service for s in result], ["alpha", "mid", "zeta"])

    def test_record_order_does_not_change_result(self) -> None:
        budgets = [ErrorBudget("api", 0.4)]
        records = [rec("api", 990, True), rec("api", 991, False), rec("api", 992, True)]
        forward = evaluate_retry_budgets(records, budgets, now=NOW)
        backward = evaluate_retry_budgets(list(reversed(records)), budgets, now=NOW)
        self.assertEqual(forward, backward)

    def test_accepts_iterators(self) -> None:
        records = iter([rec("api", 999, True)])
        budgets = iter([ErrorBudget("api", 0.0)])
        (status,) = evaluate_retry_budgets(records, budgets, now=NOW)
        self.assertEqual(status.circuit, CIRCUIT_OPEN)

    def test_integer_now_and_window_are_accepted(self) -> None:
        (status,) = evaluate_retry_budgets(
            [rec("api", 5, True)], [ErrorBudget("api", 0.0)], now=10, window_seconds=10
        )
        self.assertEqual(status.requests, 1)

    def test_invalid_now_and_window(self) -> None:
        budgets = [ErrorBudget("api", 0.0)]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], budgets, now="1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], budgets, now=float("inf"))
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], budgets, now=NOW, window_seconds=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], budgets, now=NOW, window_seconds=0)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], budgets, now=NOW, window_seconds=-5)

    def test_invalid_min_requests(self) -> None:
        budgets = [ErrorBudget("api", 0.0)]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], budgets, now=NOW, min_requests=0)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], budgets, now=NOW, min_requests=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], budgets, now=NOW, min_requests=True)  # type: ignore[arg-type]

    def test_malformed_records_and_budgets_rejected(self) -> None:
        budget = [ErrorBudget("api", 0.0)]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([{"service": "api"}], budget, now=NOW)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [("api", 0.0)], now=NOW)  # type: ignore[list-item]

    def test_duplicate_budget_service_rejected(self) -> None:
        budgets = [ErrorBudget("api", 0.1), ErrorBudget("api", 0.2)]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], budgets, now=NOW)


if __name__ == "__main__":
    unittest.main()
