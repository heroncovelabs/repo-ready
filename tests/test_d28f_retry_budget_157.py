import unittest

from repo_ready.d28f_retry_budget_157 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudgetError,
    RetryBudgetPolicy,
    evaluate_retry_budgets,
)


def policy(service="api", ratio=0.5, window=10, cooldown=5, minimum=1):
    return RetryBudgetPolicy(service, ratio, window, cooldown, minimum)


def records(*pairs, service="api"):
    return [RequestRecord(service, time, retry) for time, retry in pairs]


def evaluate(rows, as_of=None, **kwargs):
    return evaluate_retry_budgets([policy(**kwargs)], rows, as_of)[0]


class TestEvaluate(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], []), ())
        report = evaluate([])
        self.assertEqual((report.state, report.requests, report.retry_ratio), (CLOSED, 0, 0.0))
        self.assertEqual(report.transitions, ())

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        report = evaluate(records((1, False), (2, True)))
        self.assertEqual((report.state, report.retry_ratio), (CLOSED, 0.5))

    def test_ratio_above_budget_opens(self) -> None:
        report = evaluate(records((1, False), (2, True), (3, True)))
        self.assertEqual(report.state, OPEN)
        self.assertEqual(report.transitions, (CircuitTransition(3, OPEN, 3, 2),))

    def test_min_requests(self) -> None:
        self.assertEqual(evaluate(records((1, True), (2, True)), minimum=3).state, CLOSED)
        rows = records((1, True), (2, True), (3, True))
        self.assertEqual(evaluate(rows, minimum=3).state, OPEN)

    def test_window_boundary(self) -> None:
        rows = records((0, False), (10, True))
        self.assertEqual(evaluate(rows).state, OPEN)  # the record at 0 has expired
        rows = records((1, False), (10, True))
        self.assertEqual(evaluate(rows).state, CLOSED)
        self.assertEqual(evaluate(rows, as_of=11).requests, 1)
        self.assertEqual(evaluate(rows, as_of=20).requests, 0)

    def test_cooldown_boundary_and_rejected(self) -> None:
        rows = records((1, True), (5, True))
        report = evaluate(rows)
        self.assertEqual((report.state, report.rejected), (OPEN, 1))
        self.assertEqual(evaluate(rows, as_of=5).state, OPEN)
        report = evaluate(rows, as_of=6)
        self.assertEqual((report.state, report.requests, report.retries), (CLOSED, 0, 0))
        self.assertEqual(report.transitions[-1], CircuitTransition(6, CLOSED, 0, 0))

    def test_reopens_after_close(self) -> None:
        report = evaluate(records((1, True), (6, True)))
        self.assertEqual([t.state for t in report.transitions], [OPEN, CLOSED, OPEN])
        self.assertEqual((report.requests, report.rejected), (1, 0))

    def test_input_order_does_not_matter(self) -> None:
        rows = records((1, True), (1, False), (2, False))
        self.assertEqual(evaluate(rows), evaluate(rows[::-1]))
        self.assertEqual(evaluate(rows).transitions, ())

    def test_services_are_independent_and_sorted(self) -> None:
        reports = evaluate_retry_budgets(
            [policy("web"), policy("api")], records((1, True), service="web")
        )
        self.assertEqual([(r.service, r.state) for r in reports], [("api", CLOSED), ("web", OPEN)])


class TestInvalidInput(unittest.TestCase):
    def test_policy_fields(self) -> None:
        for kwargs in (
            {"service": ""},
            {"service": " api"},
            {"service": 1},
            {"ratio": -0.0001},
            {"ratio": 1.0001},
            {"ratio": float("nan")},
            {"ratio": True},
            {"ratio": "0.5"},
            {"window": 0},
            {"window": 1.5},
            {"cooldown": 0},
            {"minimum": 0},
            {"minimum": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(RetryBudgetError):
                policy(**kwargs)

    def test_record_fields(self) -> None:
        for args in (("", 1, True), ("api", -1, True), ("api", 1.0, True), ("api", 1, 1)):
            with self.subTest(args=args), self.assertRaises(RetryBudgetError):
                RequestRecord(*args)

    def test_evaluate_arguments(self) -> None:
        for args in (
            ([policy(), policy()], []),
            ([], records((1, True))),
            ([policy()], [("api", 1, True)]),
            ([policy()], ""),
            ({}, []),
            (None, []),
            ([policy()], records((5, True)), 4),
            ([policy()], [], -1),
        ):
            with self.subTest(args=args), self.assertRaises(RetryBudgetError):
                evaluate_retry_budgets(*args)


if __name__ == "__main__":
    unittest.main()
