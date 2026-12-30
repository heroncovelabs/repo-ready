import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_retry_budget_187 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    RetryBudgetReport,
    ServiceBudgetStatus,
    evaluate_retry_budgets,
    parse_records,
)


def make(service: str, timestamp: int, normal: int = 0, retries: int = 0) -> list[RequestRecord]:
    return [RequestRecord(service, timestamp, False)] * normal + [RequestRecord(service, timestamp, True)] * retries


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], []), RetryBudgetReport(statuses=(), transitions=()))

    def test_budget_without_records_is_closed(self) -> None:
        report = evaluate_retry_budgets([], [RetryBudget("api", window_s=60, max_retry_ratio=0.1)])
        self.assertEqual(report.statuses, (ServiceBudgetStatus("api", CLOSED, 0, 0),))
        self.assertEqual(report.statuses[0].ratio, 0.0)
        self.assertEqual(report.transitions, ())

    def test_opens_and_closes(self) -> None:
        budget = RetryBudget("api", window_s=10, max_retry_ratio=0.25, min_requests=4)
        records = make("api", 0, normal=3) + make("api", 1, retries=1) + make("api", 2, retries=1) + make("api", 20, 1)
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 2, OPEN, requests=5, retries=2),
                CircuitTransition("api", 20, CLOSED, requests=1, retries=0),
            ),
        )
        self.assertEqual(report.statuses, (ServiceBudgetStatus("api", CLOSED, 1, 0),))
        self.assertEqual(report.open_services, ())

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.3)
        at_limit = evaluate_retry_budgets(make("api", 5, normal=7, retries=3), [budget])
        self.assertEqual(at_limit.statuses[0].state, CLOSED)
        self.assertEqual(at_limit.statuses[0].ratio, 0.3)
        over = evaluate_retry_budgets(make("api", 5, normal=6, retries=4), [budget])
        self.assertEqual(over.statuses[0].state, OPEN)
        self.assertEqual(over.open_services, ("api",))

    def test_ratio_extremes(self) -> None:
        records = make("api", 0, normal=99, retries=1)
        strict = evaluate_retry_budgets(records, [RetryBudget("api", window_s=1, max_retry_ratio=0)])
        self.assertEqual(strict.statuses[0].state, OPEN)
        all_retries = make("api", 0, retries=5)
        lenient = evaluate_retry_budgets(all_retries, [RetryBudget("api", window_s=1, max_retry_ratio=1)])
        self.assertEqual(lenient.statuses[0].state, CLOSED)
        none = evaluate_retry_budgets(make("api", 0, normal=5), [RetryBudget("api", window_s=1, max_retry_ratio=0)])
        self.assertEqual(none.statuses[0].state, CLOSED)

    def test_min_requests_boundary(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.5, min_requests=3)
        below = evaluate_retry_budgets(make("api", 0, retries=2), [budget])
        self.assertEqual(below.statuses[0].state, CLOSED)
        at = evaluate_retry_budgets(make("api", 0, retries=3), [budget])
        self.assertEqual(at.statuses[0].state, OPEN)

    def test_window_edges(self) -> None:
        budget = RetryBudget("api", window_s=10, max_retry_ratio=0.5)
        evicted = evaluate_retry_budgets(make("api", 0, retries=3) + make("api", 10, normal=1), [budget])
        self.assertEqual(evicted.statuses, (ServiceBudgetStatus("api", CLOSED, 1, 0),))
        kept = evaluate_retry_budgets(make("api", 0, retries=3) + make("api", 9, normal=1), [budget])
        self.assertEqual(kept.statuses, (ServiceBudgetStatus("api", OPEN, 4, 3),))

    def test_cooldown_delays_closing(self) -> None:
        budget = RetryBudget("api", window_s=5, max_retry_ratio=0.5, cooldown_s=30)
        records = make("api", 0, retries=2) + make("api", 10, normal=1) + make("api", 29, 1) + make("api", 30, 1)
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            [(t.timestamp, t.state) for t in report.transitions],
            [(0, OPEN), (30, CLOSED)],
        )

    def test_reopens_after_closing(self) -> None:
        budget = RetryBudget("api", window_s=5, max_retry_ratio=0.5)
        records = make("api", 0, retries=1) + make("api", 10, normal=1) + make("api", 20, retries=1)
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            [(t.timestamp, t.state) for t in report.transitions],
            [(0, OPEN), (10, CLOSED), (20, OPEN)],
        )

    def test_order_independent(self) -> None:
        budgets = [
            RetryBudget("web", window_s=10, max_retry_ratio=0.5),
            RetryBudget("api", window_s=10, max_retry_ratio=0.5),
        ]
        # A retry arriving first at a shared timestamp must not open the circuit early.
        records = make("web", 3, retries=1, normal=1) + make("api", 3, retries=2) + make("api", 1, normal=2)
        forward = evaluate_retry_budgets(records, budgets)
        backward = evaluate_retry_budgets(list(reversed(records)), list(reversed(budgets)))
        self.assertEqual(forward, backward)
        self.assertEqual([s.service for s in forward.statuses], ["api", "web"])
        self.assertEqual(forward.statuses[1].state, CLOSED)
        self.assertEqual(forward.transitions, ())

    def test_transitions_sorted_by_timestamp_then_service(self) -> None:
        budgets = [RetryBudget(name, window_s=10, max_retry_ratio=0) for name in ("c", "b", "a")]
        records = make("c", 1, retries=1) + make("b", 2, retries=1) + make("a", 2, retries=1)
        report = evaluate_retry_budgets(iter(records), iter(budgets))
        self.assertEqual([(t.timestamp, t.service) for t in report.transitions], [(1, "c"), (2, "a"), (2, "b")])

    def test_unknown_service_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets(make("db", 0, 1), [RetryBudget("api", window_s=1, max_retry_ratio=0.1)])

    def test_duplicate_budget_raises(self) -> None:
        budget = RetryBudget("api", window_s=1, max_retry_ratio=0.1)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [budget, RetryBudget("api", window_s=2, max_retry_ratio=0.2)])

    def test_wrong_types_raise(self) -> None:
        budget = RetryBudget("api", window_s=1, max_retry_ratio=0.1)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([{"service": "api", "timestamp": 0, "retry": False}], [budget])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]


class TestRetryBudgetValidation(unittest.TestCase):
    def test_valid_defaults(self) -> None:
        budget = RetryBudget("svc.v1_core-2", window_s=1, max_retry_ratio=1)
        self.assertEqual((budget.min_requests, budget.cooldown_s), (1, 0))

    def test_invalid_fields_raise(self) -> None:
        cases = [
            {"service": ""},
            {"service": " api"},
            {"service": "api\n"},
            {"service": "-api"},
            {"service": "a b"},
            {"service": 3},
            {"window_s": 0},
            {"window_s": -1},
            {"window_s": 1.5},
            {"window_s": True},
            {"window_s": "10"},
            {"max_retry_ratio": -0.01},
            {"max_retry_ratio": 1.01},
            {"max_retry_ratio": float("nan")},
            {"max_retry_ratio": float("inf")},
            {"max_retry_ratio": True},
            {"max_retry_ratio": "0.1"},
            {"max_retry_ratio": None},
            {"min_requests": 0},
            {"min_requests": False},
            {"cooldown_s": -1},
            {"cooldown_s": 1.0},
        ]
        for override in cases:
            fields = {"service": "api", "window_s": 10, "max_retry_ratio": 0.1, **override}
            with self.subTest(override=override), self.assertRaises(ValueError):
                RetryBudget(**fields)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        budget = RetryBudget("api", window_s=1, max_retry_ratio=0.1)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 2  # type: ignore[misc]


class TestParseRecords(unittest.TestCase):
    def test_parses_records(self) -> None:
        items = [
            {"service": "api", "timestamp": 0, "retry": False},
            {"service": "api", "timestamp": 7, "retry": True},
        ]
        self.assertEqual(parse_records(items), [RequestRecord("api", 0, False), RequestRecord("api", 7, True)])

    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(parse_records([]), [])
        items = ({"service": s, "timestamp": 1, "retry": False} for s in ("b", "a"))
        self.assertEqual([r.service for r in parse_records(items)], ["b", "a"])

    def test_malformed_records_raise(self) -> None:
        cases = [
            ["api", 0, False],
            None,
            {"service": "api", "timestamp": 0},
            {"service": "api", "timestamp": 0, "retry": False, "extra": 1},
            {"service": "", "timestamp": 0, "retry": False},
            {"service": "api ", "timestamp": 0, "retry": False},
            {"service": None, "timestamp": 0, "retry": False},
            {"service": "api", "timestamp": -1, "retry": False},
            {"service": "api", "timestamp": 1.0, "retry": False},
            {"service": "api", "timestamp": "1", "retry": False},
            {"service": "api", "timestamp": True, "retry": False},
            {"service": "api", "timestamp": 0, "retry": 1},
            {"service": "api", "timestamp": 0, "retry": "true"},
            {"service": "api", "timestamp": 0, "retry": None},
        ]
        for item in cases:
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_records([item])  # type: ignore[list-item]

    def test_error_names_record_index(self) -> None:
        items = [{"service": "api", "timestamp": 0, "retry": False}, {"service": "api", "timestamp": -5, "retry": False}]
        with self.assertRaisesRegex(ValueError, "record 1"):
            parse_records(items)

    def test_record_is_frozen(self) -> None:
        record = RequestRecord("api", 0, False)
        with self.assertRaises(FrozenInstanceError):
            record.is_retry = True  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
