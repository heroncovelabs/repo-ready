import unittest

from repo_ready.d29a_retry_budget_157 import (
    BudgetStatus,
    CircuitState,
    RetryBudget,
    RetryRecord,
    evaluate_budget,
    evaluate_budgets,
)


def rec(service: str, ts: float, retry: bool = False) -> RetryRecord:
    return RetryRecord(service=service, timestamp=ts, is_retry=retry)


class TestRetryRecord(unittest.TestCase):
    def test_normalises_int_timestamp_to_float(self) -> None:
        record = rec("api", 5)
        self.assertIsInstance(record.timestamp, float)
        self.assertEqual(record.timestamp, 5.0)

    def test_rejects_empty_or_blank_service(self) -> None:
        for bad in ("", "   "):
            with self.subTest(service=bad), self.assertRaises(ValueError):
                rec(bad, 1.0)

    def test_rejects_non_str_service(self) -> None:
        with self.assertRaises(TypeError):
            rec(None, 1.0)  # type: ignore[arg-type]

    def test_rejects_bool_and_non_numeric_timestamp(self) -> None:
        for bad in (True, "1", None):
            with self.subTest(timestamp=bad), self.assertRaises(TypeError):
                RetryRecord(service="api", timestamp=bad, is_retry=False)  # type: ignore[arg-type]

    def test_rejects_non_finite_timestamp(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(timestamp=bad), self.assertRaises(ValueError):
                rec("api", bad)

    def test_rejects_non_bool_is_retry(self) -> None:
        for bad in (1, 0, "yes", None):
            with self.subTest(is_retry=bad), self.assertRaises(TypeError):
                RetryRecord(service="api", timestamp=1.0, is_retry=bad)  # type: ignore[arg-type]


class TestRetryBudgetValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        budget = RetryBudget(service="api", max_retry_ratio=0.5, window_seconds=10)
        self.assertEqual(budget.min_requests, 1)
        self.assertEqual(budget.window_seconds, 10.0)

    def test_ratio_boundaries_are_accepted(self) -> None:
        for ratio in (0, 0.0, 1, 1.0):
            with self.subTest(ratio=ratio):
                budget = RetryBudget("api", ratio, 1.0)
                self.assertIsInstance(budget.max_retry_ratio, float)

    def test_ratio_out_of_range_rejected(self) -> None:
        for bad in (-0.01, 1.01, 2):
            with self.subTest(ratio=bad), self.assertRaises(ValueError):
                RetryBudget("api", bad, 1.0)

    def test_ratio_type_and_finiteness_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudget("api", True, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryBudget("api", float("nan"), 1.0)

    def test_window_must_be_positive_and_finite(self) -> None:
        for bad in (0, 0.0, -1, float("inf")):
            with self.subTest(window=bad), self.assertRaises(ValueError):
                RetryBudget("api", 0.5, bad)
        with self.assertRaises(TypeError):
            RetryBudget("api", 0.5, "10")  # type: ignore[arg-type]

    def test_min_requests_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget("api", 0.5, 1.0, min_requests=0)
        with self.assertRaises(ValueError):
            RetryBudget("api", 0.5, 1.0, min_requests=-3)
        for bad in (True, 2.0, "2"):
            with self.subTest(min_requests=bad), self.assertRaises(TypeError):
                RetryBudget("api", 0.5, 1.0, min_requests=bad)  # type: ignore[arg-type]

    def test_service_validated(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget("", 0.5, 1.0)
        with self.assertRaises(TypeError):
            RetryBudget(3, 0.5, 1.0)  # type: ignore[arg-type]


class TestEvaluateBudget(unittest.TestCase):
    def setUp(self) -> None:
        self.budget = RetryBudget("api", max_retry_ratio=0.5, window_seconds=10.0)

    def test_empty_records_give_closed_zero_status(self) -> None:
        status = evaluate_budget([], self.budget, now=100.0)
        self.assertEqual(
            status,
            BudgetStatus("api", 0, 0, 0.0, CircuitState.CLOSED),
        )

    def test_ratio_at_limit_keeps_circuit_closed(self) -> None:
        records = [rec("api", 1.0), rec("api", 2.0, True)]
        status = evaluate_budget(records, self.budget, now=5.0)
        self.assertEqual(status.total, 2)
        self.assertEqual(status.retries, 1)
        self.assertEqual(status.retry_ratio, 0.5)
        self.assertIs(status.circuit, CircuitState.CLOSED)

    def test_ratio_above_limit_opens_circuit(self) -> None:
        records = [rec("api", 1.0), rec("api", 2.0, True), rec("api", 3.0, True)]
        status = evaluate_budget(records, self.budget, now=5.0)
        self.assertAlmostEqual(status.retry_ratio, 2 / 3)
        self.assertIs(status.circuit, CircuitState.OPEN)

    def test_window_lower_bound_is_exclusive_upper_inclusive(self) -> None:
        # window is (now - 10, now] = (-5, 5] for now=5
        records = [
            rec("api", -5.0, True),  # excluded: exactly at lower bound
            rec("api", -4.9, True),  # included
            rec("api", 5.0, False),  # included: exactly at now
            rec("api", 5.1, True),  # excluded: after now
        ]
        status = evaluate_budget(records, self.budget, now=5.0)
        self.assertEqual(status.total, 2)
        self.assertEqual(status.retries, 1)

    def test_old_retries_slide_out_of_window(self) -> None:
        records = [rec("api", 0.0, True), rec("api", 1.0, True), rec("api", 12.0)]
        early = evaluate_budget(records, self.budget, now=5.0)
        self.assertIs(early.circuit, CircuitState.OPEN)
        later = evaluate_budget(records, self.budget, now=15.0)
        self.assertEqual(later.total, 1)
        self.assertEqual(later.retries, 0)
        self.assertIs(later.circuit, CircuitState.CLOSED)

    def test_other_services_are_ignored(self) -> None:
        records = [rec("api", 1.0), rec("web", 1.0, True), rec("web", 2.0, True)]
        status = evaluate_budget(records, self.budget, now=5.0)
        self.assertEqual(status.total, 1)
        self.assertEqual(status.retries, 0)
        self.assertIs(status.circuit, CircuitState.CLOSED)

    def test_min_requests_prevents_early_trip(self) -> None:
        budget = RetryBudget("api", 0.5, 10.0, min_requests=3)
        records = [rec("api", 1.0, True), rec("api", 2.0, True)]
        status = evaluate_budget(records, budget, now=5.0)
        self.assertEqual(status.retry_ratio, 1.0)
        self.assertIs(status.circuit, CircuitState.CLOSED)
        more = records + [rec("api", 3.0)]
        self.assertIs(evaluate_budget(more, budget, now=5.0).circuit, CircuitState.OPEN)

    def test_zero_ratio_opens_on_first_retry(self) -> None:
        budget = RetryBudget("api", 0.0, 10.0)
        self.assertIs(
            evaluate_budget([rec("api", 1.0)], budget, now=5.0).circuit,
            CircuitState.CLOSED,
        )
        self.assertIs(
            evaluate_budget([rec("api", 1.0, True)], budget, now=5.0).circuit,
            CircuitState.OPEN,
        )

    def test_full_ratio_never_opens(self) -> None:
        budget = RetryBudget("api", 1.0, 10.0)
        records = [rec("api", 1.0, True), rec("api", 2.0, True)]
        self.assertIs(evaluate_budget(records, budget, now=5.0).circuit, CircuitState.CLOSED)

    def test_accepts_any_iterable(self) -> None:
        records = (rec("api", float(i), i % 2 == 0) for i in range(4))
        status = evaluate_budget(records, self.budget, now=5.0)
        self.assertEqual(status.total, 4)
        self.assertEqual(status.retries, 2)

    def test_is_deterministic_for_same_input(self) -> None:
        records = [rec("api", 1.0, True), rec("api", 2.0)]
        first = evaluate_budget(records, self.budget, now=5.0)
        second = evaluate_budget(list(records), self.budget, now=5.0)
        self.assertEqual(first, second)

    def test_invalid_budget_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_budget([], "api", now=1.0)  # type: ignore[arg-type]

    def test_invalid_now_rejected(self) -> None:
        for bad in (True, "5", None):
            with self.subTest(now=bad), self.assertRaises(TypeError):
                evaluate_budget([], self.budget, now=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_budget([], self.budget, now=float("nan"))

    def test_malformed_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_budget([("api", 1.0, False)], self.budget, now=5.0)  # type: ignore[list-item]


class TestEvaluateBudgets(unittest.TestCase):
    def test_empty_budgets_give_empty_tuple(self) -> None:
        self.assertEqual(evaluate_budgets([rec("api", 1.0)], [], now=5.0), ())

    def test_empty_records_still_report_each_budget(self) -> None:
        budgets = [RetryBudget("web", 0.5, 10.0), RetryBudget("api", 0.5, 10.0)]
        statuses = evaluate_budgets([], budgets, now=5.0)
        self.assertEqual([s.service for s in statuses], ["api", "web"])
        self.assertTrue(all(s.circuit is CircuitState.CLOSED for s in statuses))

    def test_output_sorted_by_service_regardless_of_input_order(self) -> None:
        budgets = [
            RetryBudget("zeta", 0.5, 10.0),
            RetryBudget("alpha", 0.5, 10.0),
            RetryBudget("mid", 0.5, 10.0),
        ]
        records = [rec("alpha", 1.0, True), rec("zeta", 1.0)]
        forward = evaluate_budgets(records, budgets, now=5.0)
        backward = evaluate_budgets(records[::-1], budgets[::-1], now=5.0)
        self.assertEqual(forward, backward)
        self.assertEqual([s.service for s in forward], ["alpha", "mid", "zeta"])
        self.assertIs(forward[0].circuit, CircuitState.OPEN)
        self.assertIs(forward[2].circuit, CircuitState.CLOSED)

    def test_duplicate_service_rejected(self) -> None:
        budgets = [RetryBudget("api", 0.5, 10.0), RetryBudget("api", 0.1, 5.0)]
        with self.assertRaises(ValueError):
            evaluate_budgets([], budgets, now=5.0)

    def test_non_budget_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_budgets([], ["api"], now=5.0)  # type: ignore[list-item]

    def test_invalid_records_and_now_rejected(self) -> None:
        budgets = [RetryBudget("api", 0.5, 10.0)]
        with self.assertRaises(TypeError):
            evaluate_budgets([object()], budgets, now=5.0)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_budgets([], budgets, now="5")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
