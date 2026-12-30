import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_retry_budget_227 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    ServiceState,
    evaluate_retry_budgets,
    parse_record,
)


def rec(service: str, timestamp: float, retry: bool = False) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


def summary(report) -> list[tuple[str, float, str]]:
    return [(t.service, t.timestamp, t.state) for t in report.transitions]


class TestRetryBudget(unittest.TestCase):
    def test_valid_budgets(self) -> None:
        budget = RetryBudget("api", 0.2, 60)
        self.assertEqual(budget.min_requests, 1)
        RetryBudget("a.b_c-1", 0, 1, min_requests=5)
        RetryBudget("x", 0.999, 3600)

    def test_invalid_service(self) -> None:
        for bad in ("", " api", "api ", "api\n", "-api", "a b", "api/v1", 3, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryBudget(bad, 0.1, 60)  # type: ignore[arg-type]

    def test_invalid_ratio(self) -> None:
        for bad in (-0.01, 1, 1.0, 1.5, math.nan, math.inf, True, "0.1", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryBudget("api", bad, 60)  # type: ignore[arg-type]

    def test_invalid_window_and_min_requests(self) -> None:
        for bad in (0, -1, 1.5, True, "60", None):
            with self.subTest(window_s=bad), self.assertRaises(ValueError):
                RetryBudget("api", 0.1, bad)  # type: ignore[arg-type]
            with self.subTest(min_requests=bad), self.assertRaises(ValueError):
                RetryBudget("api", 0.1, 60, min_requests=bad)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            RetryBudget("api", 0.1, 60).window_s = 5  # type: ignore[misc]


class TestParseRecord(unittest.TestCase):
    def test_mapping_and_instance(self) -> None:
        record = parse_record(rec("api", 1.5, True))
        self.assertEqual(record, RequestRecord("api", 1.5, True))
        self.assertIs(parse_record(record), record)

    def test_malformed_records(self) -> None:
        for bad in (
            None,
            ["api", 1, False],
            {},
            {"service": "api", "timestamp": 1},
            {"service": "api", "timestamp": 1, "retry": False, "extra": 1},
            rec("api ", 1),
            rec("", 1),
            rec("api", -1),
            rec("api", math.inf),
            rec("api", math.nan),
            rec("api", "1"),
            rec("api", True),
            rec("api", 1, 1),  # type: ignore[arg-type]
            rec("api", 1, "yes"),  # type: ignore[arg-type]
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_record(bad)  # type: ignore[arg-type]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        report = evaluate_retry_budgets([], [])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.states, ())

        report = evaluate_retry_budgets([], [RetryBudget("api", 0.5, 10)])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.states, (ServiceState("api", CLOSED, 0, 0, 0.0),))

    def test_opens_and_closes(self) -> None:
        budget = RetryBudget("api", 0.5, 10, min_requests=2)
        records = [
            rec("api", 0),
            rec("api", 1, True),  # 1/2 == budget: stays closed
            rec("api", 2, True),  # 2/3 > budget: opens
            rec("api", 3),  # 2/4 == budget: closes
        ]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 2, OPEN, 3, 2, 2 / 3),
                CircuitTransition("api", 3, CLOSED, 4, 2, 0.5),
            ),
        )
        self.assertEqual(report.states, (ServiceState("api", CLOSED, 4, 2, 0.5),))

    def test_min_requests_boundary(self) -> None:
        budget = RetryBudget("api", 0.0, 60, min_requests=3)
        records = [rec("api", 0, True), rec("api", 1, True), rec("api", 2, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(summary(report), [("api", 2, OPEN)])

    def test_window_is_half_open(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        records = [rec("api", 0, True), rec("api", 9), rec("api", 10)]
        report = evaluate_retry_budgets(records, [budget])
        # At t=0 the lone retry opens; at t=9 it is still inside (1/2 closes);
        # at t=10 the t=0 record falls out of (0, 10].
        self.assertEqual(summary(report), [("api", 0, OPEN), ("api", 9, CLOSED)])
        self.assertEqual(report.states, (ServiceState("api", CLOSED, 2, 0, 0.0),))

    def test_eviction_reopens_and_recloses(self) -> None:
        budget = RetryBudget("api", 0.25, 6, min_requests=2)
        records = [rec("api", t) for t in range(4)] + [rec("api", 6, True), rec("api", 7, True)]
        report = evaluate_retry_budgets(records, [budget])
        # t=6 window (0, 6]: 1, 2, 3 + retry -> 1/4 == budget; t=7 window (1, 7]: 2/4.
        self.assertEqual(summary(report), [("api", 7, OPEN)])
        report = evaluate_retry_budgets(records + [rec("api", 20)], [budget])
        self.assertEqual(summary(report), [("api", 7, OPEN), ("api", 20, CLOSED)])
        self.assertEqual(report.states[0].requests, 1)

    def test_same_timestamp_is_one_batch(self) -> None:
        budget = RetryBudget("api", 0.5, 10, min_requests=1)
        records = [rec("api", 5, True), rec("api", 5), rec("api", 5)]
        for ordering in (records, records[::-1]):
            with self.subTest(ordering=ordering):
                report = evaluate_retry_budgets(ordering, [budget])
                self.assertEqual(report.transitions, ())
                self.assertEqual(report.states[0].retries, 1)

    def test_services_are_independent_and_ordered(self) -> None:
        budgets = [RetryBudget("web", 0.0, 10), RetryBudget("api", 0.0, 10)]
        records = [rec("web", 1, True), rec("api", 1, True), rec("api", 0)]
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual(summary(report), [("api", 1, OPEN), ("web", 1, OPEN)])
        self.assertEqual([s.service for s in report.states], ["api", "web"])

    def test_order_independent_of_input_order(self) -> None:
        budgets = [RetryBudget("a", 0.3, 4, min_requests=2), RetryBudget("b", 0.5, 3)]
        records = [
            rec("a", 0),
            rec("b", 0.5, True),
            rec("a", 1, True),
            rec("b", 1),
            rec("a", 2, True),
            rec("b", 4),
            rec("a", 7),
        ]
        forward = evaluate_retry_budgets(records, budgets)
        backward = evaluate_retry_budgets(reversed(records), list(reversed(budgets)))
        self.assertEqual(forward, backward)
        self.assertEqual(
            summary(forward),
            [("b", 0.5, OPEN), ("a", 1, OPEN), ("b", 1, CLOSED), ("a", 7, CLOSED)],
        )

    def test_accepts_generators_and_record_instances(self) -> None:
        budgets = (b for b in [RetryBudget("api", 0.0, 10)])
        records = (RequestRecord("api", t, t == 2) for t in range(3))
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual(summary(report), [("api", 2, OPEN)])

    def test_int_and_float_timestamps_share_a_batch(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        report = evaluate_retry_budgets([rec("api", 1, True), rec("api", 1.0)], [budget])
        self.assertEqual(report.transitions, ())

    def test_invalid_inputs(self) -> None:
        budget = RetryBudget("api", 0.1, 10)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("other", 1)], [budget])
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [budget, RetryBudget("api", 0.2, 5)])
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("api", 1), {"service": "api"}], [budget])

    def test_results_are_frozen(self) -> None:
        report = evaluate_retry_budgets([rec("api", 0, True)], [RetryBudget("api", 0.0, 1)])
        with self.assertRaises(FrozenInstanceError):
            report.transitions[0].state = CLOSED  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.states[0].state = CLOSED  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
