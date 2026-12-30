import math
import unittest

from repo_ready.d30b_retry_budget_027 import (
    CircuitState,
    RetryRecord,
    ServiceBudget,
    evaluate_retry_budgets,
)


def budget(**overrides: object) -> ServiceBudget:
    values: dict[str, object] = {
        "service": "api",
        "window_seconds": 10,
        "max_retry_ratio": 0.5,
        "min_samples": 2,
        "cooldown_seconds": 5,
    }
    values.update(overrides)
    return ServiceBudget(**values)  # type: ignore[arg-type]


def rec(ts: float, is_retry: bool = False, service: str = "api") -> RetryRecord:
    return RetryRecord(service=service, timestamp=ts, is_retry=is_retry)


def one(budgets: list, records: list, now: float) -> CircuitState:
    return evaluate_retry_budgets(budgets, records, now)[0]


class TestHappyPaths(unittest.TestCase):
    def test_no_budgets_and_no_records_returns_empty(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], [], 0), [])

    def test_budget_without_records_is_closed_and_empty(self) -> None:
        state = one([budget()], [], 100)
        self.assertEqual(
            state,
            CircuitState("api", "closed", 0.0, 0, None, 0),
        )

    def test_ratio_within_budget_stays_closed(self) -> None:
        records = [rec(1), rec(2, is_retry=True), rec(3), rec(4)]
        state = one([budget()], records, 4)
        self.assertEqual(state.state, "closed")
        self.assertEqual(state.samples, 4)
        self.assertEqual(state.retry_ratio, 0.25)
        self.assertEqual(state.trips, 0)

    def test_ratio_above_budget_opens_circuit(self) -> None:
        records = [rec(1), rec(2, is_retry=True), rec(3, is_retry=True)]
        state = one([budget()], records, 3)
        self.assertEqual(state.state, "open")
        self.assertEqual(state.opened_at, 3.0)
        self.assertEqual(state.trips, 1)
        self.assertAlmostEqual(state.retry_ratio, 2 / 3)

    def test_circuit_closes_after_cooldown_when_window_recovers(self) -> None:
        records = [rec(1), rec(2, is_retry=True), rec(3, is_retry=True)]
        # Window (t-10, t]: at t=13 the retries at 2 and 3 are still inside,
        # so only after they expire does the window fall back within budget.
        still_open = one([budget()], records, 9)
        self.assertEqual(still_open.state, "open")
        closed = one([budget()], records, 14)
        self.assertEqual(closed.state, "closed")
        self.assertIsNone(closed.opened_at)
        self.assertEqual(closed.trips, 1)

    def test_open_circuit_waits_for_cooldown(self) -> None:
        records = [rec(1), rec(2, is_retry=True), rec(3, is_retry=True)]
        state = one([budget(window_seconds=2, cooldown_seconds=100)], records, 50)
        self.assertEqual(state.state, "open")
        self.assertEqual(state.samples, 0)
        self.assertEqual(state.retry_ratio, 0.0)

    def test_reopens_and_counts_trips(self) -> None:
        # Window is (t-10, t]; min_samples=2; budget 0.4; no cooldown.
        # t=0: 1 sample, not enough. t=1: 1/2 > 0.4 -> open (trip 1).
        # t=20: window holds 1 sample, not enough -> close.
        # t=21: 1/2 > 0.4 -> open again (trip 2) at 21.
        strict = budget(max_retry_ratio=0.4, cooldown_seconds=0)
        records = [rec(0, is_retry=True), rec(1), rec(20, is_retry=True), rec(21)]
        state = one([strict], records, 21)
        self.assertEqual(state.trips, 2)
        self.assertEqual(state.state, "open")
        self.assertEqual(state.opened_at, 21.0)

    def test_multiple_services_sorted_by_name(self) -> None:
        budgets = [budget(service="zeta"), budget(service="alpha")]
        records = [
            rec(1, service="zeta"),
            rec(1, service="alpha", is_retry=True),
            rec(2, service="alpha", is_retry=True),
        ]
        states = evaluate_retry_budgets(budgets, records, 2)
        self.assertEqual([s.service for s in states], ["alpha", "zeta"])
        self.assertEqual(states[0].state, "open")
        self.assertEqual(states[1].state, "closed")

    def test_ties_at_same_timestamp_are_order_independent(self) -> None:
        a = [rec(5), rec(5, is_retry=True), rec(5, is_retry=True)]
        b = list(reversed(a))
        self.assertEqual(
            evaluate_retry_budgets([budget()], a, 5),
            evaluate_retry_budgets([budget()], b, 5),
        )

    def test_records_after_now_are_ignored(self) -> None:
        records = [rec(1), rec(2, is_retry=True), rec(3, is_retry=True), rec(100)]
        state = one([budget()], records, 3)
        self.assertEqual(state.samples, 3)
        self.assertEqual(state.state, "open")

    def test_accepts_generators_and_tuples(self) -> None:
        states = evaluate_retry_budgets(
            (b for b in [budget()]), (r for r in [rec(1)]), 1
        )
        self.assertEqual(states[0].samples, 1)

    def test_boundary_ratio_equal_to_budget_is_not_open(self) -> None:
        records = [rec(1), rec(2, is_retry=True)]
        state = one([budget(max_retry_ratio=0.5)], records, 2)
        self.assertEqual(state.state, "closed")

    def test_window_boundary_is_exclusive_at_start(self) -> None:
        # Window at t=10 with length 10 is (0, 10]: a record at 0 is excluded.
        records = [rec(0, is_retry=True), rec(10), rec(10)]
        state = one([budget(window_seconds=10)], records, 10)
        self.assertEqual(state.samples, 2)
        self.assertEqual(state.retry_ratio, 0.0)

    def test_min_samples_gate_prevents_opening(self) -> None:
        state = one([budget(min_samples=3)], [rec(1, is_retry=True), rec(2, is_retry=True)], 2)
        self.assertEqual(state.state, "closed")

    def test_zero_cooldown_allows_immediate_close(self) -> None:
        records = [rec(1, is_retry=True), rec(2, is_retry=True)]
        state = one([budget(window_seconds=1.5, cooldown_seconds=0)], records, 3)
        self.assertEqual(state.state, "closed")
        self.assertEqual(state.trips, 1)

    def test_retry_ratio_ignores_expired_retries(self) -> None:
        records = [rec(0, is_retry=True), rec(20), rec(21)]
        state = one([budget(window_seconds=5)], records, 21)
        self.assertEqual(state.retry_ratio, 0.0)
        self.assertEqual(state.samples, 2)

    def test_int_and_float_inputs_are_equivalent(self) -> None:
        as_int = one([budget(max_retry_ratio=1)], [rec(1)], 2)
        as_float = one([budget(max_retry_ratio=1.0)], [rec(1.0)], 2.0)
        self.assertEqual(as_int, as_float)


class TestServiceBudgetValidation(unittest.TestCase):
    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=None)
        with self.assertRaises(TypeError):
            budget(service=["api"])

    def test_service_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="")
        with self.assertRaises(ValueError):
            budget(service="   ")

    def test_window_must_be_positive_finite_number(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=0)
        with self.assertRaises(ValueError):
            budget(window_seconds=-1)
        with self.assertRaises(ValueError):
            budget(window_seconds=math.nan)
        with self.assertRaises(ValueError):
            budget(window_seconds=math.inf)
        with self.assertRaises(ValueError):
            budget(window_seconds=10**400)

    def test_window_rejects_bool_and_str(self) -> None:
        with self.assertRaises(TypeError):
            budget(window_seconds=True)
        with self.assertRaises(TypeError):
            budget(window_seconds="10")

    def test_ratio_must_be_in_zero_one(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=0)
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=1.01)
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=-0.1)
        with self.assertRaises(TypeError):
            budget(max_retry_ratio=False)

    def test_min_samples_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_samples=0)
        with self.assertRaises(TypeError):
            budget(min_samples=1.0)
        with self.assertRaises(TypeError):
            budget(min_samples=True)

    def test_cooldown_must_be_non_negative(self) -> None:
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-1)
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=None)
        self.assertEqual(budget(cooldown_seconds=0).cooldown_seconds, 0.0)


class TestRetryRecordValidation(unittest.TestCase):
    def test_timestamp_must_be_finite(self) -> None:
        with self.assertRaises(ValueError):
            rec(math.nan)
        with self.assertRaises(ValueError):
            rec(math.inf)
        with self.assertRaises(ValueError):
            rec(10**400)

    def test_timestamp_rejects_non_numbers(self) -> None:
        with self.assertRaises(TypeError):
            rec("1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rec(True)

    def test_is_retry_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryRecord("api", 1, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryRecord("api", 1, None)  # type: ignore[arg-type]

    def test_service_must_be_non_blank_str(self) -> None:
        with self.assertRaises(TypeError):
            RetryRecord(None, 1, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryRecord(" ", 1, False)


class TestEvaluateValidation(unittest.TestCase):
    def test_budgets_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(5, [], 0)  # type: ignore[arg-type]

    def test_records_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], None, 0)  # type: ignore[arg-type]

    def test_string_is_not_a_collection_of_objects(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets("api", [], 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], "abc", 0)  # type: ignore[arg-type]

    def test_budget_list_must_hold_service_budgets(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([{"service": "api"}], [], 0)  # type: ignore[list-item]

    def test_record_list_must_hold_retry_records(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [("api", 1, False)], 1)  # type: ignore[list-item]

    def test_duplicate_budget_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget(), budget()], [], 0)

    def test_record_without_budget_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [rec(1, service="other")], 1)

    def test_now_must_be_finite_number(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [], math.nan)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [], "5")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [], False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [], 10**400)

    def test_none_is_not_an_empty_budget_list(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(None, [], 0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
