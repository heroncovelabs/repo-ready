import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_retry_budget_127 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    ServiceStatus,
    evaluate_retry_budgets,
    parse_record,
)


def rec(service: str, timestamp: int, is_retry: bool) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "is_retry": is_retry}


class TestRetryBudget(unittest.TestCase):
    def test_valid_budget_normalises(self) -> None:
        budget = RetryBudget(service=" api ", window_s=60, max_retry_ratio=1, min_requests=3)
        self.assertEqual(budget.service, "api")
        self.assertEqual(budget.max_retry_ratio, 1.0)
        self.assertIsInstance(budget.max_retry_ratio, float)
        self.assertEqual(RetryBudget("api", 1, 0.0).min_requests, 1)

    def test_invalid_budget_raises(self) -> None:
        for kwargs in (
            {"service": "", "window_s": 60, "max_retry_ratio": 0.5},
            {"service": "  ", "window_s": 60, "max_retry_ratio": 0.5},
            {"service": 3, "window_s": 60, "max_retry_ratio": 0.5},
            {"service": "api", "window_s": 0, "max_retry_ratio": 0.5},
            {"service": "api", "window_s": -1, "max_retry_ratio": 0.5},
            {"service": "api", "window_s": 1.5, "max_retry_ratio": 0.5},
            {"service": "api", "window_s": True, "max_retry_ratio": 0.5},
            {"service": "api", "window_s": "60", "max_retry_ratio": 0.5},
            {"service": "api", "window_s": 60, "max_retry_ratio": -0.01},
            {"service": "api", "window_s": 60, "max_retry_ratio": 1.01},
            {"service": "api", "window_s": 60, "max_retry_ratio": float("nan")},
            {"service": "api", "window_s": 60, "max_retry_ratio": float("inf")},
            {"service": "api", "window_s": 60, "max_retry_ratio": False},
            {"service": "api", "window_s": 60, "max_retry_ratio": "0.5"},
            {"service": "api", "window_s": 60, "max_retry_ratio": 0.5, "min_requests": 0},
            {"service": "api", "window_s": 60, "max_retry_ratio": 0.5, "min_requests": True},
            {"service": "api", "window_s": 60, "max_retry_ratio": 0.5, "min_requests": 2.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryBudget(**kwargs)  # type: ignore[arg-type]

    def test_budget_is_frozen(self) -> None:
        budget = RetryBudget("api", 60, 0.5)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 1  # type: ignore[misc]


class TestParseRecord(unittest.TestCase):
    def test_parses_mapping_and_passes_through_records(self) -> None:
        self.assertEqual(parse_record(rec(" api ", 0, True)), RequestRecord("api", 0, True))
        record = RequestRecord("api", 5, False)
        self.assertIs(parse_record(record), record)

    def test_malformed_records_raise(self) -> None:
        for item in (
            None,
            "api,1,true",
            ["api", 1, True],
            {},
            {"service": "api", "timestamp": 1},
            {"service": "api", "timestamp": 1, "is_retry": False, "extra": 1},
            rec("", 1, False),
            rec(" ", 1, False),
            rec(None, 1, False),  # type: ignore[arg-type]
            rec("api", -1, False),
            rec("api", 1.0, False),  # type: ignore[arg-type]
            rec("api", "1", False),  # type: ignore[arg-type]
            rec("api", True, False),  # type: ignore[arg-type]
            rec("api", 1, 1),  # type: ignore[arg-type]
            rec("api", 1, "true"),  # type: ignore[arg-type]
            rec("api", 1, None),  # type: ignore[arg-type]
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_record(item)  # type: ignore[arg-type]

    def test_direct_construction_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            RequestRecord("api", -5, False)
        with self.assertRaises(ValueError):
            RequestRecord("api", 0, 0)  # type: ignore[arg-type]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        report = evaluate_retry_budgets([], [])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services, ())

    def test_budget_without_records_is_closed(self) -> None:
        report = evaluate_retry_budgets([], [RetryBudget("api", 60, 0.5)])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services, (ServiceStatus("api", CLOSED, 0, 0, 0.0),))

    def test_opens_and_closes(self) -> None:
        budget = RetryBudget("api", window_s=10, max_retry_ratio=0.5, min_requests=2)
        records = [
            rec("api", 0, False),
            rec("api", 1, True),
            rec("api", 2, True),
            rec("api", 12, False),
        ]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 2, OPEN, 2, 3, 2 / 3),
                CircuitTransition("api", 12, CLOSED, 0, 1, 0.0),
            ),
        )
        self.assertEqual(report.services, (ServiceStatus("api", CLOSED, 0, 1, 0.0),))

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        budget = RetryBudget("api", 60, 0.5)
        report = evaluate_retry_budgets([rec("api", 0, False), rec("api", 1, True)], [budget])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].ratio, 0.5)
        self.assertEqual(report.services[0].state, CLOSED)

    def test_decimal_ratio_boundary(self) -> None:
        budget = RetryBudget("api", 1000, 0.57)
        records = [rec("api", i, i < 57) for i in range(100)]
        self.assertEqual(evaluate_retry_budgets(records, [budget]).services[0].state, CLOSED)

    def test_min_requests_boundary(self) -> None:
        budget = RetryBudget("api", 60, 0.0, min_requests=3)
        records = [rec("api", 0, True), rec("api", 1, True)]
        self.assertEqual(evaluate_retry_budgets(records, [budget]).transitions, ())
        records.append(rec("api", 2, True))
        (transition,) = evaluate_retry_budgets(records, [budget]).transitions
        self.assertEqual((transition.timestamp, transition.state, transition.requests), (2, OPEN, 3))

    def test_zero_ratio_budget_opens_on_first_retry(self) -> None:
        report = evaluate_retry_budgets([rec("api", 0, True)], [RetryBudget("api", 60, 0.0)])
        self.assertEqual(report.transitions, (CircuitTransition("api", 0, OPEN, 1, 1, 1.0),))

    def test_full_ratio_budget_never_opens(self) -> None:
        records = [rec("api", i, True) for i in range(5)]
        report = evaluate_retry_budgets(records, [RetryBudget("api", 60, 1.0)])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].ratio, 1.0)

    def test_window_edge_is_exclusive(self) -> None:
        budget = RetryBudget("api", window_s=10, max_retry_ratio=0.4)
        report = evaluate_retry_budgets([rec("api", 0, True), rec("api", 10, False)], [budget])
        self.assertEqual(report.services, (ServiceStatus("api", CLOSED, 0, 1, 0.0),))
        report = evaluate_retry_budgets([rec("api", 0, True), rec("api", 9, False)], [budget])
        self.assertEqual(report.services, (ServiceStatus("api", OPEN, 1, 2, 0.5),))
        self.assertEqual(
            report.transitions,
            (CircuitTransition("api", 0, OPEN, 1, 1, 1.0),),
        )

    def test_services_are_independent_and_sorted(self) -> None:
        budgets = [RetryBudget("web", 60, 0.5), RetryBudget("api", 60, 0.5), RetryBudget("db", 60, 0.5)]
        records = [rec("web", 5, False), rec("api", 3, True), rec("web", 6, True)]
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual([s.service for s in report.services], ["api", "db", "web"])
        self.assertEqual([s.state for s in report.services], [OPEN, CLOSED, CLOSED])
        self.assertEqual(report.transitions, (CircuitTransition("api", 3, OPEN, 1, 1, 1.0),))

    def test_order_independent_of_input_order(self) -> None:
        budgets = [RetryBudget("a", 5, 0.4, min_requests=2), RetryBudget("b", 5, 0.4, min_requests=2)]
        records = [
            rec("a", 1, True),
            rec("a", 1, False),
            rec("b", 1, True),
            rec("b", 2, True),
            rec("a", 7, False),
            rec("b", 9, False),
        ]
        forward = evaluate_retry_budgets(records, budgets)
        backward = evaluate_retry_budgets(list(reversed(records)), list(reversed(budgets)))
        self.assertEqual(forward, backward)
        self.assertEqual(
            [(t.service, t.timestamp, t.state) for t in forward.transitions],
            [("a", 1, OPEN), ("b", 2, OPEN), ("a", 7, CLOSED), ("b", 9, CLOSED)],
        )

    def test_same_instant_first_attempts_before_retries(self) -> None:
        budget = RetryBudget("api", 60, 0.5, min_requests=1)
        records = [rec("api", 0, True), rec("api", 0, False)]
        # The first attempt is replayed first, so the ratio only reaches 0.5.
        self.assertEqual(evaluate_retry_budgets(records, [budget]).transitions, ())

    def test_accepts_generators_and_record_objects(self) -> None:
        budgets = (b for b in [RetryBudget("api", 60, 0.0)])
        records = (r for r in [RequestRecord("api", 0, False), rec("api", 1, True)])
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual(report.services[0].state, OPEN)

    def test_invalid_inputs_raise(self) -> None:
        budget = RetryBudget("api", 60, 0.5)
        cases = (
            ([rec("other", 0, False)], [budget]),
            ([rec("api", 0, False)], [budget, RetryBudget(" api", 30, 0.1)]),
            ([rec("api", 0, False)], [{"service": "api", "window_s": 60, "max_retry_ratio": 0.5}]),
            ([rec("api", 0, False), {"service": "api"}], [budget]),
            ([rec("api", -1, False)], [budget]),
        )
        for records, budgets in cases:
            with self.subTest(records=records, budgets=budgets), self.assertRaises(ValueError):
                evaluate_retry_budgets(records, budgets)  # type: ignore[arg-type]

    def test_report_is_frozen(self) -> None:
        report = evaluate_retry_budgets([rec("api", 0, True)], [RetryBudget("api", 60, 0.0)])
        with self.assertRaises(FrozenInstanceError):
            report.transitions = ()  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.services[0].state = CLOSED  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
