import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_retry_budget_087 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RetryBudget,
    evaluate_retry_budgets,
)


def req(service: str, timestamp: int, retry: bool = False) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


def states(transitions: list[CircuitTransition]) -> list[tuple[str, int, str]]:
    return [(t.service, t.timestamp, t.state) for t in transitions]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_opens_and_closes_with_counts(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=10)
        records = [req("api", 0), req("api", 1, True), req("api", 2, True), req("api", 12)]
        transitions = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            transitions,
            [
                CircuitTransition("api", 2, OPEN, requests=3, retries=2, retry_ratio=2 / 3),
                CircuitTransition("api", 12, CLOSED, requests=1, retries=0, retry_ratio=0.0),
            ],
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], []), [])
        budget = RetryBudget("api", max_retry_ratio=0.1, window_s=5)
        self.assertEqual(evaluate_retry_budgets([], [budget]), [])

    def test_within_budget_emits_nothing(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=60)
        records = [req("api", t, retry=t % 2 == 1) for t in range(10)]
        self.assertEqual(evaluate_retry_budgets(records, [budget]), [])

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.3, window_s=100)
        records = [req("api", 0, retry=i < 3) for i in range(10)]
        self.assertEqual(evaluate_retry_budgets(records, [budget]), [])
        records.append(req("api", 1, True))
        self.assertEqual(states(evaluate_retry_budgets(records, [budget])), [("api", 1, OPEN)])

    def test_window_excludes_its_start(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.4, window_s=10)
        records = [req("api", 0, True), req("api", 10)]
        self.assertEqual(
            states(evaluate_retry_budgets(records, [budget])),
            [("api", 0, OPEN), ("api", 10, CLOSED)],
        )
        records = [req("api", 0, True), req("api", 9)]
        self.assertEqual(states(evaluate_retry_budgets(records, [budget])), [("api", 0, OPEN)])

    def test_min_requests_gates_opening(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.0, window_s=10, min_requests=3)
        records = [req("api", 0, True), req("api", 1, True)]
        self.assertEqual(evaluate_retry_budgets(records, [budget]), [])
        records.append(req("api", 2))
        self.assertEqual(states(evaluate_retry_budgets(records, [budget])), [("api", 2, OPEN)])

    def test_closes_when_window_drops_below_min_requests(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.0, window_s=5, min_requests=2)
        records = [req("api", 0, True), req("api", 1, True), req("api", 7, True)]
        self.assertEqual(
            states(evaluate_retry_budgets(records, [budget])),
            [("api", 1, OPEN), ("api", 7, CLOSED)],
        )

    def test_full_ratio_budget_never_opens(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=1, window_s=5)
        records = [req("api", t, True) for t in range(5)]
        self.assertEqual(evaluate_retry_budgets(records, [budget]), [])

    def test_same_timestamp_is_evaluated_together(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=5)
        records = [req("api", 0, True), req("api", 0), req("api", 0)]
        self.assertEqual(evaluate_retry_budgets(records, [budget]), [])
        self.assertEqual(evaluate_retry_budgets(records[::-1], [budget]), [])

    def test_per_service_budgets_are_independent(self) -> None:
        budgets = [
            RetryBudget("billing", max_retry_ratio=0.2, window_s=10),
            RetryBudget("search", max_retry_ratio=0.8, window_s=10),
        ]
        records = [req("search", 0, True), req("billing", 0, True), req("search", 1)]
        self.assertEqual(
            states(evaluate_retry_budgets(records, budgets)),
            [("billing", 0, OPEN), ("search", 0, OPEN), ("search", 1, CLOSED)],
        )

    def test_order_independent_of_input_order(self) -> None:
        budgets = [
            RetryBudget("a", max_retry_ratio=0.25, window_s=3),
            RetryBudget("b", max_retry_ratio=0.5, window_s=4, min_requests=2),
        ]
        records = [
            req("b", 3, True),
            req("a", 5),
            req("a", 1, True),
            req("b", 2, True),
            req("a", 2),
            req("b", 9),
            req("a", 9),
        ]
        forward = evaluate_retry_budgets(records, budgets)
        backward = evaluate_retry_budgets(records[::-1], budgets[::-1])
        self.assertEqual(forward, backward)
        self.assertEqual(
            states(forward),
            [("a", 1, OPEN), ("b", 3, OPEN), ("a", 5, CLOSED), ("b", 9, CLOSED)],
        )

    def test_accepts_generators(self) -> None:
        budgets = (RetryBudget(s, max_retry_ratio=0.0, window_s=1) for s in ("x", "y"))
        records = (req(s, 0, True) for s in ("y", "x"))
        self.assertEqual(states(evaluate_retry_budgets(records, budgets)), [("x", 0, OPEN), ("y", 0, OPEN)])

    def test_malformed_records_raise(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=10)
        for record in (
            None,
            ["api", 0, True],
            {"timestamp": 0, "retry": False},
            {"service": "", "timestamp": 0, "retry": False},
            {"service": " api", "timestamp": 0, "retry": False},
            {"service": "api\n", "timestamp": 0, "retry": False},
            {"service": 1, "timestamp": 0, "retry": False},
            {"service": "api", "retry": False},
            {"service": "api", "timestamp": -1, "retry": False},
            {"service": "api", "timestamp": 1.0, "retry": False},
            {"service": "api", "timestamp": "1", "retry": False},
            {"service": "api", "timestamp": True, "retry": False},
            {"service": "api", "timestamp": 0},
            {"service": "api", "timestamp": 0, "retry": 1},
            {"service": "api", "timestamp": 0, "retry": "yes"},
            {"service": "other", "timestamp": 0, "retry": False},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                evaluate_retry_budgets([record], [budget])  # type: ignore[list-item]

    def test_invalid_budget_collections_raise(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=10)
        for budgets in ([budget, RetryBudget("api", max_retry_ratio=0.1, window_s=1)], [{"service": "api"}]):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                evaluate_retry_budgets([], budgets)  # type: ignore[arg-type]

    def test_transition_is_frozen(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.0, window_s=1)
        (transition,) = evaluate_retry_budgets([req("api", 0, True)], [budget])
        with self.assertRaises(FrozenInstanceError):
            transition.state = CLOSED  # type: ignore[misc]


class TestRetryBudget(unittest.TestCase):
    def test_boundary_values_accepted(self) -> None:
        for ratio in (0, 0.0, 0.5, 1, 1.0):
            with self.subTest(ratio=ratio):
                self.assertEqual(RetryBudget("api", ratio, window_s=1).max_retry_ratio, ratio)
        self.assertEqual(RetryBudget("api", 0.5, window_s=1, min_requests=1).min_requests, 1)

    def test_invalid_values_raise(self) -> None:
        for kwargs in (
            {"service": ""},
            {"service": "  "},
            {"service": "api "},
            {"service": None},
            {"max_retry_ratio": -0.01},
            {"max_retry_ratio": 1.01},
            {"max_retry_ratio": float("nan")},
            {"max_retry_ratio": float("inf")},
            {"max_retry_ratio": True},
            {"max_retry_ratio": "0.5"},
            {"window_s": 0},
            {"window_s": -5},
            {"window_s": 1.5},
            {"window_s": True},
            {"min_requests": 0},
            {"min_requests": 2.0},
            {"min_requests": False},
        ):
            params = {"service": "api", "max_retry_ratio": 0.5, "window_s": 10, "min_requests": 1}
            params.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryBudget(**params)  # type: ignore[arg-type]

    def test_budget_is_frozen(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=10)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
