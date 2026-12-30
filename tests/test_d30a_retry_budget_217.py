import unittest

from repo_ready.d30a_retry_budget_217 import (
    CLOSED,
    OPEN,
    BudgetStatus,
    CircuitTransition,
    RetryBudgetError,
    RetryEvent,
    ServiceBudget,
    circuit_transitions,
    evaluate_window,
    parse_event,
)


def _events(service: str, *pairs: tuple[int, bool]) -> list[RetryEvent]:
    return [RetryEvent(service, timestamp, retry) for timestamp, retry in pairs]


class TestValidation(unittest.TestCase):
    def test_event_rejects_bad_fields(self) -> None:
        for bad in (
            ("", 0, False),
            ("-api", 0, False),
            ("api\n", 0, False),
            ("a b", 0, False),
            ("a" * 65, 0, False),
            (None, 0, False),
            ("api", -1, False),
            ("api", 1.0, False),
            ("api", True, False),
            ("api", "1", False),
            ("api", 0, 1),
            ("api", 0, None),
        ):
            with self.subTest(bad=bad), self.assertRaises(RetryBudgetError):
                RetryEvent(*bad)

    def test_event_accepts_boundaries(self) -> None:
        self.assertEqual(RetryEvent("a", 0, True).timestamp, 0)
        self.assertEqual(RetryEvent("A1._-" + "x" * 59, 5, False).service[:2], "A1")

    def test_budget_rejects_bad_fields(self) -> None:
        for bad in (
            ("api", -0.01, 1),
            ("api", 1.01, 1),
            ("api", float("nan"), 1),
            ("api", float("inf"), 1),
            ("api", True, 1),
            ("api", "0.5", 1),
            ("api", 0.5, 0),
            ("api", 0.5, True),
            ("api", 0.5, 1.5),
            ("", 0.5, 1),
        ):
            with self.subTest(bad=bad), self.assertRaises(RetryBudgetError):
                ServiceBudget(*bad)

    def test_budget_accepts_ratio_boundaries(self) -> None:
        self.assertEqual(ServiceBudget("api", 0).max_retry_ratio, 0)
        self.assertEqual(ServiceBudget("api", 1.0).max_retry_ratio, 1.0)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RetryBudgetError, ValueError))


class TestParseEvent(unittest.TestCase):
    def test_parses_valid_record(self) -> None:
        record = {"service": "api", "timestamp": 3, "retry": True}
        self.assertEqual(parse_event(record), RetryEvent("api", 3, True))

    def test_rejects_malformed_records(self) -> None:
        for bad in (
            {},
            {"service": "api", "timestamp": 3},
            {"service": "api", "timestamp": 3, "retry": True, "extra": 1},
            {"service": "api", "timestamp": "3", "retry": True},
            {"service": "api", "timestamp": 3, "retry": "yes"},
            {"service": "", "timestamp": 3, "retry": False},
            [("service", "api")],
            None,
        ):
            with self.subTest(bad=bad), self.assertRaises(RetryBudgetError):
                parse_event(bad)  # type: ignore[arg-type]


class TestEvaluateWindow(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_window([], [], 10, 0), ())
        self.assertEqual(
            evaluate_window([], [ServiceBudget("api", 0.2)], 10, 0),
            (BudgetStatus("api", 0, 0, 0.0, CLOSED),),
        )

    def test_opens_only_when_ratio_exceeds_budget(self) -> None:
        budget = ServiceBudget("api", 0.5, min_attempts=4)
        at_limit = _events("api", (1, False), (2, False), (3, True), (4, True))
        over = at_limit + _events("api", (5, True))
        self.assertEqual(
            evaluate_window(at_limit, [budget], 10, 5),
            (BudgetStatus("api", 4, 2, 0.5, CLOSED),),
        )
        self.assertEqual(
            evaluate_window(over, [budget], 10, 5),
            (BudgetStatus("api", 5, 3, 0.6, OPEN),),
        )

    def test_min_attempts_holds_circuit_closed(self) -> None:
        budget = ServiceBudget("api", 0.0, min_attempts=3)
        events = _events("api", (1, True), (2, True))
        self.assertEqual(evaluate_window(events, [budget], 10, 2)[0].state, CLOSED)
        events += _events("api", (3, True))
        self.assertEqual(evaluate_window(events, [budget], 10, 3)[0].state, OPEN)

    def test_window_bounds_are_half_open(self) -> None:
        budget = ServiceBudget("api", 0.5)
        events = _events("api", (0, True), (10, False), (11, True))
        status = evaluate_window(events, [budget], 10, 10)[0]
        self.assertEqual((status.attempts, status.retries), (1, 0))

    def test_ratio_one_never_opens(self) -> None:
        budget = ServiceBudget("api", 1.0)
        events = _events("api", (1, True), (2, True))
        self.assertEqual(evaluate_window(events, [budget], 5, 2)[0].state, CLOSED)

    def test_output_sorted_and_order_independent(self) -> None:
        budgets = [ServiceBudget("zeta", 0.1), ServiceBudget("alpha", 0.9)]
        events = _events("zeta", (1, True), (2, False)) + _events("alpha", (1, True))
        forward = evaluate_window(events, budgets, 5, 2)
        backward = evaluate_window(list(reversed(events)), list(reversed(budgets)), 5, 2)
        self.assertEqual(forward, backward)
        self.assertEqual([s.service for s in forward], ["alpha", "zeta"])
        self.assertEqual([s.state for s in forward], [OPEN, OPEN])

    def test_rejects_invalid_arguments(self) -> None:
        budget = ServiceBudget("api", 0.5)
        for window_s, now in ((0, 1), (-1, 1), (True, 1), (1.5, 1), (5, -1), (5, 2.0)):
            with self.subTest(window_s=window_s, now=now), self.assertRaises(RetryBudgetError):
                evaluate_window([], [budget], window_s, now)  # type: ignore[arg-type]

    def test_rejects_unknown_service_duplicates_and_wrong_types(self) -> None:
        budget = ServiceBudget("api", 0.5)
        with self.assertRaises(RetryBudgetError):
            evaluate_window([RetryEvent("other", 1, False)], [budget], 5, 1)
        with self.assertRaises(RetryBudgetError):
            evaluate_window([], [budget, ServiceBudget("api", 0.1)], 5, 1)
        with self.assertRaises(RetryBudgetError):
            evaluate_window([{"service": "api", "timestamp": 1, "retry": False}], [budget], 5, 1)  # type: ignore[list-item]
        with self.assertRaises(RetryBudgetError):
            evaluate_window([], ["api"], 5, 1)  # type: ignore[list-item]


class TestCircuitTransitions(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(circuit_transitions([], [], 10), ())
        self.assertEqual(circuit_transitions([], [ServiceBudget("api", 0.5)], 10), ())

    def test_opens_then_closes_as_retries_expire(self) -> None:
        budget = ServiceBudget("api", 0.5, min_attempts=2)
        events = _events("api", (0, False), (1, True), (2, True), (20, False))
        self.assertEqual(
            circuit_transitions(events, [budget], 10),
            (
                CircuitTransition(2, "api", CLOSED, OPEN, 2 / 3),
                CircuitTransition(20, "api", OPEN, CLOSED, 0.0),
            ),
        )

    def test_expiry_detected_on_other_service_event(self) -> None:
        budgets = [ServiceBudget("api", 0.0), ServiceBudget("db", 0.5)]
        events = _events("api", (0, True)) + _events("db", (5, False))
        self.assertEqual(
            circuit_transitions(events, budgets, 5),
            (
                CircuitTransition(0, "api", CLOSED, OPEN, 1.0),
                CircuitTransition(5, "api", OPEN, CLOSED, 0.0),
            ),
        )

    def test_same_timestamp_events_applied_together(self) -> None:
        budget = ServiceBudget("api", 0.5)
        events = _events("api", (3, True), (3, False))
        self.assertEqual(circuit_transitions(events, [budget], 10), ())

    def test_deterministic_regardless_of_input_order(self) -> None:
        budgets = [ServiceBudget("b", 0.0), ServiceBudget("a", 0.0)]
        events = _events("b", (1, True), (4, False)) + _events("a", (1, True), (2, False))
        expected = (
            CircuitTransition(1, "a", CLOSED, OPEN, 1.0),
            CircuitTransition(1, "b", CLOSED, OPEN, 1.0),
        )
        self.assertEqual(circuit_transitions(events, budgets, 10), expected)
        self.assertEqual(circuit_transitions(events[::-1], budgets[::-1], 10), expected)

    def test_window_of_one_second(self) -> None:
        budget = ServiceBudget("api", 0.0)
        events = _events("api", (1, True), (2, False), (3, True))
        self.assertEqual(
            [(t.timestamp, t.current) for t in circuit_transitions(events, [budget], 1)],
            [(1, OPEN), (2, CLOSED), (3, OPEN)],
        )

    def test_rejects_invalid_arguments(self) -> None:
        budget = ServiceBudget("api", 0.5)
        for window_s in (0, -5, True, 2.5, None):
            with self.subTest(window_s=window_s), self.assertRaises(RetryBudgetError):
                circuit_transitions([], [budget], window_s)  # type: ignore[arg-type]
        with self.assertRaises(RetryBudgetError):
            circuit_transitions([RetryEvent("other", 0, True)], [budget], 5)


if __name__ == "__main__":
    unittest.main()
