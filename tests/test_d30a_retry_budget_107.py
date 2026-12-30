import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_retry_budget_107 import (
    STATE_CLOSED,
    STATE_OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudgetPolicy,
    evaluate_retry_budgets,
    parse_record,
    parse_records,
)


def rec(service: str, timestamp: int, is_retry: bool = False) -> RequestRecord:
    return RequestRecord(service, timestamp, is_retry)


def summary(transitions: tuple[CircuitTransition, ...]) -> list[tuple[str, int, str]]:
    return [(t.service, t.timestamp, t.state) for t in transitions]


class TestRetryBudgetPolicy(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        RetryBudgetPolicy(window_s=1, max_retry_ratio=0)
        RetryBudgetPolicy(window_s=1, max_retry_ratio=1, min_requests=1, cooldown_s=0)
        self.assertEqual(RetryBudgetPolicy(60, 0.7).budget.as_integer_ratio(), (7, 10))

    def test_rejects_invalid_values(self) -> None:
        cases = [
            {"window_s": 0, "max_retry_ratio": 0.5},
            {"window_s": -1, "max_retry_ratio": 0.5},
            {"window_s": 1.5, "max_retry_ratio": 0.5},
            {"window_s": True, "max_retry_ratio": 0.5},
            {"window_s": 10, "max_retry_ratio": -0.01},
            {"window_s": 10, "max_retry_ratio": 1.01},
            {"window_s": 10, "max_retry_ratio": float("nan")},
            {"window_s": 10, "max_retry_ratio": float("inf")},
            {"window_s": 10, "max_retry_ratio": True},
            {"window_s": 10, "max_retry_ratio": "0.5"},
            {"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 0},
            {"window_s": 10, "max_retry_ratio": 0.5, "min_requests": False},
            {"window_s": 10, "max_retry_ratio": 0.5, "cooldown_s": -1},
            {"window_s": 10, "max_retry_ratio": 0.5, "cooldown_s": 1.0},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryBudgetPolicy(**kwargs)

    def test_is_frozen(self) -> None:
        policy = RetryBudgetPolicy(10, 0.5)
        with self.assertRaises(FrozenInstanceError):
            policy.window_s = 5  # type: ignore[misc]


class TestRecords(unittest.TestCase):
    def test_parse_record(self) -> None:
        record = parse_record({"service": "api.v2-edge_1", "timestamp": 0, "retry": True})
        self.assertEqual(record, RequestRecord("api.v2-edge_1", 0, True))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            None,
            [("service", "api"), ("timestamp", 1), ("retry", False)],
            {"service": "api", "timestamp": 1},
            {"service": "api", "timestamp": 1, "retry": False, "extra": 1},
            {"service": "", "timestamp": 1, "retry": False},
            {"service": "API", "timestamp": 1, "retry": False},
            {"service": "api\n", "timestamp": 1, "retry": False},
            {"service": "api-", "timestamp": 1, "retry": False},
            {"service": "-api", "timestamp": 1, "retry": False},
            {"service": "a" * 65, "timestamp": 1, "retry": False},
            {"service": 7, "timestamp": 1, "retry": False},
            {"service": "api", "timestamp": -1, "retry": False},
            {"service": "api", "timestamp": 1.0, "retry": False},
            {"service": "api", "timestamp": "1", "retry": False},
            {"service": "api", "timestamp": True, "retry": False},
            {"service": "api", "timestamp": 1, "retry": 1},
            {"service": "api", "timestamp": 1, "retry": "yes"},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_record(raw)

    def test_parse_records_reports_index(self) -> None:
        self.assertEqual(parse_records([]), [])
        raws = [
            {"service": "api", "timestamp": 1, "retry": False},
            {"service": "api", "timestamp": 2},
        ]
        with self.assertRaisesRegex(ValueError, r"^record 1: "):
            parse_records(raws)

    def test_direct_construction_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            RequestRecord("api", 1, 0)  # type: ignore[arg-type]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = evaluate_retry_budgets([], {"api": RetryBudgetPolicy(10, 0.5)})
        self.assertEqual(report.statuses, ())
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.open_services, ())

    def test_within_budget_stays_closed(self) -> None:
        records = [rec("api", 1), rec("api", 2), rec("api", 3), rec("api", 4, True)]
        report = evaluate_retry_budgets(records, {"api": RetryBudgetPolicy(10, 0.25)})
        self.assertEqual(report.transitions, ())
        (status,) = report.statuses
        self.assertEqual((status.requests, status.retries, status.state), (4, 1, STATE_CLOSED))
        self.assertEqual(status.retry_ratio, 0.25)

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        records = [rec("api", t, t < 7) for t in range(10)]
        report = evaluate_retry_budgets(
            records, {"api": RetryBudgetPolicy(100, 0.7, min_requests=10)}
        )
        self.assertEqual(report.transitions, ())

    def test_opens_when_budget_exceeded(self) -> None:
        records = [rec("api", 1), rec("api", 2, True), rec("api", 3, True)]
        report = evaluate_retry_budgets(records, {"api": RetryBudgetPolicy(10, 0.5)})
        self.assertEqual(summary(report.transitions), [("api", 3, STATE_OPEN)])
        transition = report.transitions[0]
        self.assertEqual((transition.requests, transition.retries), (3, 2))
        self.assertEqual(report.open_services, ("api",))

    def test_min_requests_delays_opening(self) -> None:
        records = [rec("api", 1, True), rec("api", 2, True), rec("api", 3, True)]
        report = evaluate_retry_budgets(
            records, {"api": RetryBudgetPolicy(10, 0.5, min_requests=3)}
        )
        self.assertEqual(summary(report.transitions), [("api", 3, STATE_OPEN)])

    def test_zero_budget_opens_on_first_retry(self) -> None:
        report = evaluate_retry_budgets(
            [rec("api", 5), rec("api", 6, True)], {"api": RetryBudgetPolicy(10, 0)}
        )
        self.assertEqual(summary(report.transitions), [("api", 6, STATE_OPEN)])

    def test_full_budget_never_opens(self) -> None:
        records = [rec("api", t, True) for t in range(5)]
        report = evaluate_retry_budgets(records, {"api": RetryBudgetPolicy(10, 1.0)})
        self.assertEqual(report.transitions, ())

    def test_window_boundary_is_exclusive(self) -> None:
        # The retry at t=0 leaves the 10s window exactly at t=10.
        records = [rec("api", 0, True), rec("api", 9), rec("api", 10)]
        report = evaluate_retry_budgets(records, {"api": RetryBudgetPolicy(10, 0.4)})
        self.assertEqual(
            summary(report.transitions), [("api", 0, STATE_OPEN), ("api", 10, STATE_CLOSED)]
        )
        (status,) = report.statuses
        self.assertEqual((status.requests, status.retries), (2, 0))

    def test_cooldown_holds_circuit_open(self) -> None:
        records = [rec("api", 0, True), rec("api", 2), rec("api", 4), rec("api", 5)]
        policy = RetryBudgetPolicy(100, 0.5, cooldown_s=5)
        report = evaluate_retry_budgets(records, {"api": policy})
        # Ratio is back within budget at t=2 but the cooldown ends at t=5.
        self.assertEqual(
            summary(report.transitions), [("api", 0, STATE_OPEN), ("api", 5, STATE_CLOSED)]
        )

    def test_reopens_after_closing(self) -> None:
        records = [
            rec("api", 0, True),
            rec("api", 1),
            rec("api", 2),
            rec("api", 3, True),
            rec("api", 4, True),
        ]
        report = evaluate_retry_budgets(records, {"api": RetryBudgetPolicy(100, 0.5)})
        self.assertEqual(
            summary(report.transitions),
            [("api", 0, STATE_OPEN), ("api", 1, STATE_CLOSED), ("api", 4, STATE_OPEN)],
        )

    def test_per_service_budgets_and_default(self) -> None:
        records = [
            rec("db", 1, True),
            rec("api", 1, True),
            rec("cache", 1, True),
        ]
        policies = {"api": RetryBudgetPolicy(10, 0.0), "db": RetryBudgetPolicy(10, 1.0)}
        report = evaluate_retry_budgets(
            records, policies, default_policy=RetryBudgetPolicy(10, 0.5)
        )
        self.assertEqual([s.service for s in report.statuses], ["api", "cache", "db"])
        self.assertEqual(
            summary(report.transitions), [("api", 1, STATE_OPEN), ("cache", 1, STATE_OPEN)]
        )
        self.assertEqual(report.open_services, ("api", "cache"))
        self.assertEqual(report.statuses[2].max_retry_ratio, 1.0)

    def test_order_independent_and_stable_for_ties(self) -> None:
        records = [
            rec("web", 3, True),
            rec("api", 2),
            rec("web", 1),
            rec("api", 2, True),
            rec("api", 2, True),
        ]
        policies = {"api": RetryBudgetPolicy(10, 0.5), "web": RetryBudgetPolicy(10, 0.4)}
        forward = evaluate_retry_budgets(records, policies)
        backward = evaluate_retry_budgets(list(reversed(records)), policies)
        self.assertEqual(
            summary(forward.transitions), [("api", 2, STATE_OPEN), ("web", 3, STATE_OPEN)]
        )
        self.assertEqual(forward.statuses, backward.statuses)
        # Equal-timestamp records keep their input order, so the reversed
        # input reaches the open threshold on its first (retry) record.
        self.assertEqual(backward.transitions[0].requests, 1)
        self.assertEqual(forward.transitions[0].requests, 3)

    def test_accepts_generator(self) -> None:
        report = evaluate_retry_budgets(
            (rec("api", t) for t in range(3)), {"api": RetryBudgetPolicy(10, 0.5)}
        )
        self.assertEqual(report.statuses[0].requests, 3)

    def test_missing_policy_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no retry budget policy"):
            evaluate_retry_budgets([rec("api", 1)], {})

    def test_rejects_invalid_arguments(self) -> None:
        policy = RetryBudgetPolicy(10, 0.5)
        raw = {"service": "api", "timestamp": 1, "retry": False}
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([raw], {"api": policy})  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [("api", policy)])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], {"Bad Name": policy})
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], {"api": {"window_s": 10}})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], {}, default_policy="strict")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
