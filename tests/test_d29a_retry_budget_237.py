import dataclasses
import unittest

from repo_ready.d29a_retry_budget_237 import (
    BudgetConfig,
    CircuitState,
    CircuitStatus,
    ErrorBudget,
    RequestRecord,
    RetryBudgetError,
    evaluate_services,
    evaluate_window,
    next_circuit_state,
)


def rec(service="api", ts=10.0, retry=False, error=False):
    return RequestRecord(service, ts, retry, error)


BUDGET = ErrorBudget("api", max_retry_ratio=0.5, max_error_ratio=0.5)
CONFIG = BudgetConfig(window_seconds=10.0, min_requests=1, cooldown_seconds=5.0)


class TestRequestRecord(unittest.TestCase):
    def test_happy_path_and_int_timestamp_normalised(self) -> None:
        r = RequestRecord("api", 3, True, False)
        self.assertEqual(r.timestamp, 3.0)
        self.assertIsInstance(r.timestamp, float)

    def test_rejects_non_str_service(self) -> None:
        with self.assertRaises(TypeError):
            RequestRecord(["api"], 1.0, False, False)

    def test_rejects_blank_service(self) -> None:
        with self.assertRaises(RetryBudgetError):
            RequestRecord("   ", 1.0, False, False)

    def test_rejects_bool_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            RequestRecord("api", True, False, False)

    def test_rejects_non_finite_timestamp(self) -> None:
        for ts in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(ts=ts):
                with self.assertRaises(RetryBudgetError):
                    RequestRecord("api", ts, False, False)

    def test_rejects_overflowing_int_timestamp(self) -> None:
        with self.assertRaises(RetryBudgetError):
            RequestRecord("api", 10**400, False, False)

    def test_rejects_str_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            RequestRecord("api", "1.0", False, False)

    def test_rejects_non_bool_flags(self) -> None:
        with self.assertRaises(TypeError):
            RequestRecord("api", 1.0, 1, False)
        with self.assertRaises(TypeError):
            RequestRecord("api", 1.0, False, None)


class TestErrorBudget(unittest.TestCase):
    def test_happy_path(self) -> None:
        b = ErrorBudget("api", 0.0, 1.0)
        self.assertEqual((b.max_retry_ratio, b.max_error_ratio), (0.0, 1.0))

    def test_rejects_ratio_out_of_range(self) -> None:
        for value in (-0.1, 1.1):
            with self.subTest(value=value):
                with self.assertRaises(RetryBudgetError):
                    ErrorBudget("api", value, 0.5)
                with self.assertRaises(RetryBudgetError):
                    ErrorBudget("api", 0.5, value)

    def test_rejects_bool_ratio(self) -> None:
        with self.assertRaises(TypeError):
            ErrorBudget("api", True, 0.5)

    def test_rejects_nan_ratio(self) -> None:
        with self.assertRaises(RetryBudgetError):
            ErrorBudget("api", float("nan"), 0.5)

    def test_rejects_empty_service(self) -> None:
        with self.assertRaises(RetryBudgetError):
            ErrorBudget("", 0.5, 0.5)


class TestBudgetConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        c = BudgetConfig(window_seconds=60)
        self.assertEqual((c.window_seconds, c.min_requests, c.cooldown_seconds), (60.0, 1, 0.0))

    def test_rejects_non_positive_window(self) -> None:
        for value in (0, -1.0):
            with self.subTest(value=value):
                with self.assertRaises(RetryBudgetError):
                    BudgetConfig(window_seconds=value)

    def test_rejects_non_finite_window(self) -> None:
        with self.assertRaises(RetryBudgetError):
            BudgetConfig(window_seconds=float("inf"))

    def test_rejects_bool_or_float_min_requests(self) -> None:
        with self.assertRaises(TypeError):
            BudgetConfig(window_seconds=1, min_requests=True)
        with self.assertRaises(TypeError):
            BudgetConfig(window_seconds=1, min_requests=2.0)

    def test_rejects_zero_min_requests(self) -> None:
        with self.assertRaises(RetryBudgetError):
            BudgetConfig(window_seconds=1, min_requests=0)

    def test_rejects_negative_cooldown(self) -> None:
        with self.assertRaises(RetryBudgetError):
            BudgetConfig(window_seconds=1, cooldown_seconds=-0.5)


class TestEvaluateWindow(unittest.TestCase):
    def test_happy_path_counts_and_ratios(self) -> None:
        records = [
            rec(ts=5, retry=True),
            rec(ts=6, error=True),
            rec(ts=7),
            rec(ts=8, retry=True, error=True),
        ]
        report = evaluate_window(records, BUDGET, CONFIG, now=10.0)
        self.assertEqual((report.requests, report.retries, report.errors), (4, 2, 2))
        self.assertEqual(report.retry_ratio, 0.5)
        self.assertEqual(report.error_ratio, 0.5)
        self.assertFalse(report.breached)  # equal to the limit is not a breach

    def test_empty_window_has_zero_ratios_and_no_breach(self) -> None:
        report = evaluate_window([], BUDGET, CONFIG, now=10.0)
        self.assertEqual((report.requests, report.retry_ratio, report.error_ratio), (0, 0.0, 0.0))
        self.assertFalse(report.breached)

    def test_retry_breach_strictly_above_limit(self) -> None:
        records = [rec(ts=5, retry=True), rec(ts=6, retry=True), rec(ts=7)]
        report = evaluate_window(records, BUDGET, CONFIG, now=10.0)
        self.assertTrue(report.retry_breached)
        self.assertFalse(report.error_breached)
        self.assertTrue(report.breached)

    def test_error_breach_strictly_above_limit(self) -> None:
        records = [rec(ts=5, error=True), rec(ts=6, error=True), rec(ts=7)]
        report = evaluate_window(records, BUDGET, CONFIG, now=10.0)
        self.assertTrue(report.error_breached)
        self.assertFalse(report.retry_breached)

    def test_window_lower_bound_is_exclusive_and_upper_inclusive(self) -> None:
        records = [
            rec(ts=0.0, retry=True),  # exactly now - window: excluded
            rec(ts=0.5),
            rec(ts=10.0),  # exactly now: included
        ]
        report = evaluate_window(records, BUDGET, CONFIG, now=10.0)
        self.assertEqual(report.requests, 2)
        self.assertEqual(report.retries, 0)

    def test_min_requests_suppresses_breach(self) -> None:
        config = BudgetConfig(window_seconds=10.0, min_requests=3)
        report = evaluate_window([rec(ts=5, retry=True, error=True)], BUDGET, config, now=10.0)
        self.assertEqual(report.retry_ratio, 1.0)
        self.assertFalse(report.breached)

    def test_min_requests_met_allows_breach(self) -> None:
        config = BudgetConfig(window_seconds=10.0, min_requests=2)
        records = [rec(ts=5, retry=True), rec(ts=6, retry=True)]
        self.assertTrue(evaluate_window(records, BUDGET, config, now=10.0).retry_breached)

    def test_records_are_order_independent(self) -> None:
        a = [rec(ts=5, retry=True), rec(ts=6), rec(ts=5, error=True)]
        b = list(reversed(a))
        self.assertEqual(
            evaluate_window(a, BUDGET, CONFIG, 10.0),
            evaluate_window(b, BUDGET, CONFIG, 10.0),
        )

    def test_record_for_other_service_rejected(self) -> None:
        with self.assertRaises(RetryBudgetError):
            evaluate_window([rec(service="db")], BUDGET, CONFIG, now=10.0)

    def test_future_record_rejected(self) -> None:
        with self.assertRaises(RetryBudgetError):
            evaluate_window([rec(ts=11.0)], BUDGET, CONFIG, now=10.0)

    def test_rejects_non_list_records(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_window(rec(), BUDGET, CONFIG, now=10.0)
        with self.assertRaises(TypeError):
            evaluate_window("abc", BUDGET, CONFIG, now=10.0)

    def test_rejects_non_record_entry_even_if_outside_window(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_window([rec(ts=0.0), ["not", "a", "record"]], BUDGET, CONFIG, now=10.0)

    def test_rejects_unhashable_nested_values_without_type_error_leak(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_window([[1, 2]], BUDGET, CONFIG, now=10.0)

    def test_rejects_wrong_budget_and_config_types(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_window([], "api", CONFIG, now=10.0)
        with self.assertRaises(TypeError):
            evaluate_window([], BUDGET, {"window_seconds": 10}, now=10.0)

    def test_rejects_bad_now(self) -> None:
        for value in (True, "10", None, float("nan")):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, RetryBudgetError)):
                    evaluate_window([], BUDGET, CONFIG, now=value)

    def test_rejects_overflowing_now(self) -> None:
        with self.assertRaises(RetryBudgetError):
            evaluate_window([], BUDGET, CONFIG, now=10**400)


class TestEvaluateServices(unittest.TestCase):
    def test_reports_sorted_by_service_name(self) -> None:
        budgets = [ErrorBudget("web", 0.5, 0.5), ErrorBudget("api", 0.5, 0.5)]
        records = [rec(service="web", ts=5), rec(service="api", ts=6, retry=True)]
        reports = evaluate_services(records, budgets, CONFIG, now=10.0)
        self.assertEqual([r.service for r in reports], ["api", "web"])
        self.assertEqual(reports[0].retries, 1)
        self.assertEqual(reports[1].requests, 1)

    def test_budgeted_service_without_records_still_reported(self) -> None:
        reports = evaluate_services([], [BUDGET], CONFIG, now=10.0)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0].requests, 0)

    def test_empty_budgets_with_no_records_returns_empty_tuple(self) -> None:
        self.assertEqual(evaluate_services([], [], CONFIG, now=10.0), ())

    def test_record_without_budget_rejected(self) -> None:
        with self.assertRaises(RetryBudgetError):
            evaluate_services([rec(service="db")], [BUDGET], CONFIG, now=10.0)

    def test_duplicate_budget_rejected(self) -> None:
        with self.assertRaises(RetryBudgetError):
            evaluate_services([], [BUDGET, ErrorBudget("api", 0.1, 0.1)], CONFIG, now=10.0)

    def test_rejects_non_list_budgets(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_services([], BUDGET, CONFIG, now=10.0)
        with self.assertRaises(TypeError):
            evaluate_services([], "api", CONFIG, now=10.0)

    def test_rejects_non_budget_entry(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_services([], [("api", 0.5, 0.5)], CONFIG, now=10.0)

    def test_rejects_non_list_records(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_services({"api": 1}, [BUDGET], CONFIG, now=10.0)


class TestNextCircuitState(unittest.TestCase):
    def _report(self, retry_breached: bool, error_breached: bool = False, end: float = 10.0):
        return evaluate_window(
            [rec(ts=end - 1, retry=retry_breached, error=error_breached)]
            if retry_breached or error_breached
            else [rec(ts=end - 1)],
            BUDGET,
            CONFIG,
            now=end,
        )

    def test_closed_stays_closed_when_healthy(self) -> None:
        status = next_circuit_state(CircuitStatus(), self._report(False), CONFIG, 10.0)
        self.assertEqual(status, CircuitStatus(CircuitState.CLOSED, None))

    def test_closed_opens_on_retry_breach(self) -> None:
        status = next_circuit_state(CircuitStatus(), self._report(True), CONFIG, 10.0)
        self.assertEqual(status, CircuitStatus(CircuitState.OPEN, 10.0))

    def test_closed_opens_on_error_breach(self) -> None:
        report = evaluate_window(
            [rec(ts=5, error=True), rec(ts=6, error=True)], BUDGET, CONFIG, now=10.0
        )
        status = next_circuit_state(CircuitStatus(), report, CONFIG, 10.0)
        self.assertEqual(status.state, CircuitState.OPEN)

    def test_open_holds_until_cooldown_elapsed_even_if_healthy(self) -> None:
        opened = CircuitStatus(CircuitState.OPEN, 10.0)
        healthy = self._report(False, end=12.0)
        self.assertEqual(next_circuit_state(opened, healthy, CONFIG, 14.9), opened)

    def test_open_after_cooldown_closes_when_healthy(self) -> None:
        opened = CircuitStatus(CircuitState.OPEN, 10.0)
        healthy = self._report(False, end=15.0)
        status = next_circuit_state(opened, healthy, CONFIG, 15.0)
        self.assertEqual(status, CircuitStatus(CircuitState.CLOSED, None))

    def test_open_after_cooldown_reopens_at_now_when_still_breached(self) -> None:
        opened = CircuitStatus(CircuitState.OPEN, 10.0)
        breached = self._report(True, end=15.0)
        status = next_circuit_state(opened, breached, CONFIG, 15.0)
        self.assertEqual(status, CircuitStatus(CircuitState.OPEN, 15.0))

    def test_zero_cooldown_reevaluates_immediately(self) -> None:
        config = BudgetConfig(window_seconds=10.0)
        opened = CircuitStatus(CircuitState.OPEN, 10.0)
        status = next_circuit_state(opened, self._report(False), config, 10.0)
        self.assertEqual(status.state, CircuitState.CLOSED)

    def test_now_before_report_end_rejected(self) -> None:
        with self.assertRaises(RetryBudgetError):
            next_circuit_state(CircuitStatus(), self._report(True), CONFIG, 9.0)

    def test_rejects_wrong_argument_types(self) -> None:
        report = self._report(True)
        with self.assertRaises(TypeError):
            next_circuit_state(CircuitState.CLOSED, report, CONFIG, 10.0)
        with self.assertRaises(TypeError):
            next_circuit_state(CircuitStatus(), {"breached": True}, CONFIG, 10.0)
        with self.assertRaises(TypeError):
            next_circuit_state(CircuitStatus(), report, None, 10.0)


class TestCircuitStatus(unittest.TestCase):
    def test_open_requires_opened_at(self) -> None:
        with self.assertRaises(RetryBudgetError):
            CircuitStatus(CircuitState.OPEN, None)

    def test_closed_rejects_opened_at(self) -> None:
        with self.assertRaises(RetryBudgetError):
            CircuitStatus(CircuitState.CLOSED, 1.0)

    def test_rejects_non_enum_state(self) -> None:
        with self.assertRaises(TypeError):
            CircuitStatus("open", 1.0)

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            CircuitStatus().state = CircuitState.OPEN  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
