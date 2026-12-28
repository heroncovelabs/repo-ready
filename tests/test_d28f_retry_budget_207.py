import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_retry_budget_207 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    RetryBudgetReport,
    ServiceBudgetState,
    evaluate_retry_budgets,
    parse_records,
)


def requests(service: str, *events: tuple[float, bool]) -> list[RequestRecord]:
    return [RequestRecord(service, timestamp, retry) for timestamp, retry in events]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_opens_when_ratio_exceeds_budget(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=10, min_requests=2)
        records = requests("api", (0, False), (1, True), (2, True))
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions,
            (CircuitTransition("api", 2, OPEN, requests=3, retries=2, retry_ratio=2 / 3),),
        )
        self.assertEqual(
            report.services,
            (ServiceBudgetState("api", OPEN, 3, 2, 2 / 3, opened_at=2),),
        )

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.3, window_s=60)
        records = requests("api", *[(t, t >= 7) for t in range(10)])
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].retry_ratio, 0.3)
        self.assertEqual(report.services[0].state, CLOSED)

    def test_min_requests_guards_small_windows(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=10, min_requests=3)
        report = evaluate_retry_budgets(requests("api", (0, True), (1, True)), [budget])
        self.assertEqual(report.transitions, ())
        report = evaluate_retry_budgets(requests("api", (0, True), (1, True), (2, True)), [budget])
        self.assertEqual([t.timestamp for t in report.transitions], [2])

    def test_zero_ratio_budget_opens_on_first_retry(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0, window_s=10)
        report = evaluate_retry_budgets(requests("api", (0, False), (1, True)), [budget])
        self.assertEqual([(t.timestamp, t.state) for t in report.transitions], [(1, OPEN)])

    def test_full_ratio_budget_never_opens(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=1, window_s=10)
        report = evaluate_retry_budgets(requests("api", (0, True), (1, True)), [budget])
        self.assertEqual(report.transitions, ())

    def test_window_excludes_records_at_lower_bound(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=10)
        records = requests("api", (0, True), (0, True), (10, False))
        report = evaluate_retry_budgets(records, [budget])
        (state,) = report.services
        self.assertEqual((state.requests, state.retries, state.retry_ratio), (1, 0, 0.0))

    def test_window_includes_records_inside_bound(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=10)
        records = requests("api", (0.5, True), (10, False))
        (state,) = evaluate_retry_budgets(records, [budget]).services
        self.assertEqual((state.requests, state.retries), (2, 1))

    def test_closes_after_cooldown_once_within_budget(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=5, cooldown_s=10)
        records = requests("api", (0, True), (6, False), (10, False))
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            [(t.timestamp, t.state) for t in report.transitions],
            [(0, OPEN), (10, CLOSED)],
        )
        self.assertEqual(report.services[0].state, CLOSED)
        self.assertIsNone(report.services[0].opened_at)

    def test_stays_open_while_over_budget_after_cooldown(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=5, cooldown_s=2)
        records = requests("api", (0, True), (3, True), (4, True), (9, False))
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            [(t.timestamp, t.state) for t in report.transitions],
            [(0, OPEN), (9, CLOSED)],
        )

    def test_reopens_after_closing(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=1)
        records = requests("api", (0, True), (1, False), (2, True))
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            [(t.timestamp, t.state) for t in report.transitions],
            [(0, OPEN), (1, CLOSED), (2, OPEN)],
        )

    def test_services_are_tracked_independently(self) -> None:
        budgets = [
            RetryBudget("search", max_retry_ratio=0.5, window_s=10),
            RetryBudget("billing", max_retry_ratio=0.1, window_s=10),
        ]
        records = requests("billing", (0, False), (1, True)) + requests("search", (0, False), (1, True))
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual([(t.service, t.state) for t in report.transitions], [("billing", OPEN)])
        self.assertEqual(
            [(s.service, s.state) for s in report.services],
            [("billing", OPEN), ("search", CLOSED)],
        )

    def test_result_independent_of_input_order(self) -> None:
        budgets = [
            RetryBudget("a", max_retry_ratio=0.4, window_s=3),
            RetryBudget("b", max_retry_ratio=0.2, window_s=5, min_requests=2),
        ]
        records = requests("a", (0, False), (1, True), (1, False), (4, False), (5, True)) + requests(
            "b", (1, True), (1, False), (2, True), (8, False)
        )
        forward = evaluate_retry_budgets(records, budgets)
        backward = evaluate_retry_budgets(list(reversed(records)), list(reversed(budgets)))
        self.assertEqual(forward, backward)
        self.assertEqual(
            [(t.service, t.timestamp, t.state) for t in forward.transitions],
            [("b", 1, OPEN), ("a", 5, OPEN), ("b", 8, CLOSED)],
        )

    def test_first_attempts_replay_before_retries_at_same_timestamp(self) -> None:
        budget = RetryBudget("api", max_retry_ratio=0.5, window_s=10)
        records = requests("api", (0, True), (0, False))
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.transitions, ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], []), RetryBudgetReport((), ()))
        report = evaluate_retry_budgets(iter([]), [RetryBudget("api", 0.5, 10)])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services, (ServiceBudgetState("api", CLOSED, 0, 0, 0.0, None),))

    def test_accepts_generators(self) -> None:
        budgets = (RetryBudget(name, 0.5, 10) for name in ("b", "a"))
        records = (RequestRecord("a", t, True) for t in (0, 1))
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual([s.service for s in report.services], ["a", "b"])
        self.assertEqual(len(report.transitions), 1)

    def test_duplicate_budget_raises(self) -> None:
        budgets = [RetryBudget("api", 0.5, 10), RetryBudget(" api ", 0.2, 5)]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], budgets)

    def test_record_without_budget_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([RequestRecord("other", 0)], [RetryBudget("api", 0.5, 10)])

    def test_wrong_types_raise(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([{"service": "api", "timestamp": 0}], [budget])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]

    def test_report_is_frozen(self) -> None:
        report = evaluate_retry_budgets(requests("api", (0, True)), [RetryBudget("api", 0.5, 10)])
        with self.assertRaises(FrozenInstanceError):
            report.transitions[0].state = CLOSED  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.services[0].state = CLOSED  # type: ignore[misc]


class TestRetryBudget(unittest.TestCase):
    def test_defaults_and_stripped_service(self) -> None:
        budget = RetryBudget(" api ", max_retry_ratio=0.25, window_s=30)
        self.assertEqual(budget.service, "api")
        self.assertEqual((budget.min_requests, budget.cooldown_s), (1, 0))

    def test_invalid_values_raise(self) -> None:
        cases = [
            {"service": ""},
            {"service": "  "},
            {"service": 3},
            {"max_retry_ratio": -0.1},
            {"max_retry_ratio": 1.01},
            {"max_retry_ratio": float("nan")},
            {"max_retry_ratio": "0.5"},
            {"max_retry_ratio": True},
            {"window_s": 0},
            {"window_s": -1},
            {"window_s": float("inf")},
            {"min_requests": 0},
            {"min_requests": 1.5},
            {"min_requests": True},
            {"cooldown_s": -1},
            {"cooldown_s": None},
        ]
        for override in cases:
            kwargs = {"service": "api", "max_retry_ratio": 0.5, "window_s": 10, **override}
            with self.subTest(override=override), self.assertRaises(ValueError):
                RetryBudget(**kwargs)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 20  # type: ignore[misc]


class TestRequestRecord(unittest.TestCase):
    def test_invalid_values_raise(self) -> None:
        for args in (
            ("", 0, False),
            ("api", -1, False),
            ("api", float("nan"), False),
            ("api", "1", False),
            ("api", 0, 1),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                RequestRecord(*args)  # type: ignore[arg-type]


class TestParseRecords(unittest.TestCase):
    def test_parses_mappings(self) -> None:
        records = parse_records(
            [
                {"service": " api ", "timestamp": 1.5, "retry": True},
                {"service": "api", "timestamp": 0},
            ]
        )
        self.assertEqual(records, [RequestRecord("api", 1.5, True), RequestRecord("api", 0, False)])

    def test_empty_input(self) -> None:
        self.assertEqual(parse_records([]), [])

    def test_malformed_records_raise(self) -> None:
        for item in (
            {"timestamp": 0},
            {"service": "api"},
            {"service": None, "timestamp": 0},
            {"service": "api", "timestamp": "soon"},
            {"service": "api", "timestamp": 0, "retry": "yes"},
            ["api", 0],
            None,
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_records([item])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
