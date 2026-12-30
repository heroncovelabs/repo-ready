import dataclasses
import unittest

from repo_ready.d30a_retry_budget_087 import (
    AttemptRecord,
    BudgetStatus,
    RetryBudget,
    evaluate_retry_budget,
    evaluate_retry_budgets,
)


def rec(service: str, ts: float, retry: bool = False) -> AttemptRecord:
    return AttemptRecord(service=service, timestamp=ts, is_retry=retry)


def budget(service: str = "api", window: float = 60.0, ratio: float = 0.5, min_requests: int = 1) -> RetryBudget:
    return RetryBudget(service=service, window_seconds=window, max_retry_ratio=ratio, min_requests=min_requests)


class TestHappyPath(unittest.TestCase):
    def test_counts_attempts_and_retry_ratio_in_window(self) -> None:
        records = [rec("api", 10), rec("api", 20, True), rec("api", 30, True), rec("api", 40)]
        status = evaluate_retry_budget(budget(ratio=0.5), records, now=50)
        self.assertEqual(status, BudgetStatus("api", 4, 2, 0.5, "closed", None))

    def test_window_lower_bound_is_exclusive(self) -> None:
        # window (now - 60, now] = (40, 100]: ts=40 is excluded, ts=41 is included
        records = [rec("api", 40, True), rec("api", 41)]
        status = evaluate_retry_budget(budget(window=60), records, now=100)
        self.assertEqual((status.attempts, status.retries), (1, 0))

    def test_record_exactly_at_now_is_included(self) -> None:
        status = evaluate_retry_budget(budget(), [rec("api", 100, True)], now=100)
        self.assertEqual((status.attempts, status.retries), (1, 1))

    def test_circuit_opens_when_ratio_exceeds_budget(self) -> None:
        records = [rec("api", 1), rec("api", 2, True), rec("api", 3, True)]
        status = evaluate_retry_budget(budget(ratio=0.5), records, now=5)
        self.assertEqual(status.state, "open")
        self.assertEqual(status.transition, "opened")

    def test_ratio_exactly_at_budget_stays_closed(self) -> None:
        records = [rec("api", 1), rec("api", 2, True)]
        status = evaluate_retry_budget(budget(ratio=0.5), records, now=5)
        self.assertEqual(status.state, "closed")
        self.assertIsNone(status.transition)

    def test_open_circuit_closes_when_ratio_recovers(self) -> None:
        records = [rec("api", 1), rec("api", 2, True), rec("api", 3, True), rec("api", 4), rec("api", 5), rec("api", 6)]
        status = evaluate_retry_budget(budget(ratio=0.5), records, now=7, previous_state="open")
        self.assertEqual(status.state, "closed")
        self.assertEqual(status.transition, "closed")

    def test_open_circuit_stays_open_without_transition(self) -> None:
        records = [rec("api", 1, True), rec("api", 2, True)]
        status = evaluate_retry_budget(budget(ratio=0.5), records, now=5, previous_state="open")
        self.assertEqual(status.state, "open")
        self.assertIsNone(status.transition)

    def test_open_circuit_closes_when_window_drains_below_min_requests(self) -> None:
        records = [rec("api", 1, True), rec("api", 2, True)]
        status = evaluate_retry_budget(budget(window=10, min_requests=2), records, now=100, previous_state="open")
        self.assertEqual(status.attempts, 0)
        self.assertEqual(status.state, "closed")
        self.assertEqual(status.transition, "closed")

    def test_min_requests_gates_opening(self) -> None:
        records = [rec("api", 1, True), rec("api", 2, True)]
        status = evaluate_retry_budget(budget(ratio=0.5, min_requests=3), records, now=5)
        self.assertEqual(status.state, "closed")
        self.assertIsNone(status.transition)

    def test_old_retries_slide_out_of_window(self) -> None:
        records = [rec("api", 1, True), rec("api", 2, True), rec("api", 100)]
        before = evaluate_retry_budget(budget(window=60, ratio=0.5), records[:2], now=50)
        after = evaluate_retry_budget(budget(window=60, ratio=0.5), records, now=100, previous_state="open")
        self.assertEqual(before.state, "open")
        self.assertEqual(after.state, "closed")
        self.assertEqual(after.transition, "closed")

    def test_ratio_of_zero_budget_opens_on_any_retry(self) -> None:
        status = evaluate_retry_budget(budget(ratio=0.0), [rec("api", 1, True)], now=2)
        self.assertEqual(status.state, "open")

    def test_ratio_of_one_never_opens(self) -> None:
        records = [rec("api", t, True) for t in range(1, 10)]
        status = evaluate_retry_budget(budget(ratio=1.0), records, now=10)
        self.assertEqual(status.state, "closed")

    def test_accepts_int_numbers(self) -> None:
        b = RetryBudget(service="api", window_seconds=60, max_retry_ratio=1, min_requests=2)
        self.assertEqual(b.window_seconds, 60.0)
        self.assertEqual(b.max_retry_ratio, 1.0)
        status = evaluate_retry_budget(b, [rec("api", 0)], now=1)
        self.assertEqual(status.attempts, 1)

    def test_accepts_generator_of_records(self) -> None:
        status = evaluate_retry_budget(budget(), (rec("api", t) for t in (1, 2)), now=3)
        self.assertEqual(status.attempts, 2)

    def test_records_of_other_services_are_ignored(self) -> None:
        records = [rec("api", 1, True), rec("db", 2, True), rec("db", 3)]
        status = evaluate_retry_budget(budget("api"), records, now=5)
        self.assertEqual((status.attempts, status.retries), (1, 1))


class TestEmptyAndBoundary(unittest.TestCase):
    def test_no_records_has_no_ratio_and_is_closed(self) -> None:
        status = evaluate_retry_budget(budget(), [], now=10)
        self.assertEqual(status, BudgetStatus("api", 0, 0, None, "closed", None))

    def test_empty_budgets_yield_empty_tuple(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], [rec("api", 1)], now=2), ())

    def test_zero_timestamp_and_zero_now_are_valid(self) -> None:
        status = evaluate_retry_budget(budget(), [rec("api", 0.0)], now=0)
        self.assertEqual(status.attempts, 1)

    def test_tiny_window_only_counts_current_instant(self) -> None:
        status = evaluate_retry_budget(budget(window=1e-9), [rec("api", 5.0), rec("api", 4.0)], now=5.0)
        self.assertEqual(status.attempts, 1)

    def test_float_ratio_uses_exact_comparison(self) -> None:
        # 1 retry in 10 attempts equals the 0.1 budget exactly; must not open.
        records = [rec("api", float(t), t == 1) for t in range(1, 11)]
        status = evaluate_retry_budget(budget(ratio=0.1), records, now=20)
        self.assertEqual(status.state, "closed")

    def test_retry_ratio_is_float(self) -> None:
        status = evaluate_retry_budget(budget(), [rec("api", 1, True), rec("api", 2)], now=3)
        self.assertIsInstance(status.retry_ratio, float)


class TestMultiService(unittest.TestCase):
    def test_statuses_sorted_by_service_name(self) -> None:
        budgets = [budget("zeta"), budget("alpha"), budget("mid")]
        statuses = evaluate_retry_budgets(budgets, [], now=1)
        self.assertEqual([s.service for s in statuses], ["alpha", "mid", "zeta"])

    def test_order_of_inputs_does_not_change_result(self) -> None:
        budgets = [budget("b"), budget("a")]
        records = [rec("a", 1, True), rec("b", 2), rec("a", 3)]
        first = evaluate_retry_budgets(budgets, records, now=5)
        second = evaluate_retry_budgets(list(reversed(budgets)), list(reversed(records)), now=5)
        self.assertEqual(first, second)

    def test_previous_states_drive_transitions_per_service(self) -> None:
        budgets = [budget("a", ratio=0.5), budget("b", ratio=0.5)]
        records = [rec("a", 1), rec("b", 1, True)]
        statuses = evaluate_retry_budgets(budgets, records, now=2, previous_states={"a": "open", "b": "closed"})
        by_name = {s.service: s for s in statuses}
        self.assertEqual(by_name["a"].transition, "closed")
        self.assertEqual(by_name["b"].transition, "opened")

    def test_missing_previous_state_counts_as_closed(self) -> None:
        statuses = evaluate_retry_budgets([budget("a", ratio=0.0)], [rec("a", 1, True)], now=2, previous_states={})
        self.assertEqual(statuses[0].transition, "opened")

    def test_duplicate_budget_service_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_retry_budgets([budget("a"), budget("a")], [], now=1)


class TestValidation(unittest.TestCase):
    def test_attempt_record_rejects_bad_service(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service=1, timestamp=1, is_retry=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AttemptRecord(service="  ", timestamp=1, is_retry=False)

    def test_attempt_record_rejects_bool_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="a", timestamp=True, is_retry=False)  # type: ignore[arg-type]

    def test_attempt_record_rejects_string_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="a", timestamp="1", is_retry=False)  # type: ignore[arg-type]

    def test_attempt_record_rejects_non_finite_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord(service="a", timestamp=float("nan"), is_retry=False)
        with self.assertRaises(ValueError):
            AttemptRecord(service="a", timestamp=float("inf"), is_retry=False)

    def test_attempt_record_rejects_huge_int_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord(service="a", timestamp=10 ** 400, is_retry=False)

    def test_attempt_record_rejects_negative_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord(service="a", timestamp=-0.5, is_retry=False)

    def test_attempt_record_rejects_non_bool_is_retry(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="a", timestamp=1, is_retry=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            AttemptRecord(service="a", timestamp=1, is_retry=["x"])  # type: ignore[arg-type]

    def test_attempt_record_is_frozen(self) -> None:
        r = rec("a", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.timestamp = 2  # type: ignore[misc]

    def test_budget_rejects_bad_service(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudget(service=None, window_seconds=1, max_retry_ratio=0.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryBudget(service="", window_seconds=1, max_retry_ratio=0.5)

    def test_budget_rejects_non_positive_window(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget(service="a", window_seconds=0, max_retry_ratio=0.5)
        with self.assertRaises(ValueError):
            RetryBudget(service="a", window_seconds=-1, max_retry_ratio=0.5)

    def test_budget_rejects_bool_and_nonfinite_window(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudget(service="a", window_seconds=True, max_retry_ratio=0.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryBudget(service="a", window_seconds=float("inf"), max_retry_ratio=0.5)
        with self.assertRaises(ValueError):
            RetryBudget(service="a", window_seconds=10 ** 400, max_retry_ratio=0.5)

    def test_budget_rejects_ratio_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget(service="a", window_seconds=1, max_retry_ratio=-0.01)
        with self.assertRaises(ValueError):
            RetryBudget(service="a", window_seconds=1, max_retry_ratio=1.01)
        with self.assertRaises(ValueError):
            RetryBudget(service="a", window_seconds=1, max_retry_ratio=float("nan"))

    def test_budget_rejects_non_numeric_ratio(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudget(service="a", window_seconds=1, max_retry_ratio="0.5")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudget(service="a", window_seconds=1, max_retry_ratio=None)  # type: ignore[arg-type]

    def test_budget_rejects_bad_min_requests(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudget(service="a", window_seconds=1, max_retry_ratio=0.5, min_requests=0)
        with self.assertRaises(TypeError):
            RetryBudget(service="a", window_seconds=1, max_retry_ratio=0.5, min_requests=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudget(service="a", window_seconds=1, max_retry_ratio=0.5, min_requests=False)  # type: ignore[arg-type]

    def test_evaluate_rejects_wrong_budget_type(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget("api", [], now=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([{"service": "api"}], [], now=1)  # type: ignore[list-item]

    def test_evaluate_rejects_wrong_record_type(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), [("api", 1, False)], now=2)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [None], now=2)  # type: ignore[list-item]

    def test_evaluate_rejects_string_as_records(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), "api", now=2)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], "abc", now=2)  # type: ignore[arg-type]

    def test_evaluate_rejects_non_iterable_budgets(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(budget(), [], now=2)  # type: ignore[arg-type]

    def test_evaluate_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget(), [], now="10")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budget(budget(), [], now=float("nan"))
        with self.assertRaises(ValueError):
            evaluate_retry_budget(budget(), [], now=10 ** 400)

    def test_record_after_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget(budget(), [rec("api", 11)], now=10)

    def test_future_record_of_other_service_is_still_checked(self) -> None:
        # Every record is validated, even ones that cannot change this result.
        with self.assertRaises(TypeError):
            evaluate_retry_budget(budget("api"), [rec("db", 1), "junk"], now=10)  # type: ignore[list-item]

    def test_invalid_previous_state_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget(budget(), [], now=1, previous_state="half-open")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budget(budget(), [], now=1, previous_state="")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budget(budget(), [], now=1, previous_state=[])  # type: ignore[arg-type]

    def test_previous_states_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [], now=1, previous_states=[("api", "open")])  # type: ignore[arg-type]

    def test_previous_states_values_validated(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [], now=1, previous_states={"api": "nope"})
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [], now=1, previous_states={"api": None})
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [], now=1, previous_states={1: "open"})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
