import random
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_retry_budget_027 import (
    CircuitTransition,
    RetryBudgetPolicy,
    RetryBudgetReport,
    RetryRecord,
    ServiceBudgetStatus,
    evaluate_retry_budgets,
    parse_retry_record,
)


def rec(service: str, ts: int, retry: bool) -> dict[str, object]:
    return {"service": service, "ts": ts, "retry": retry}


class TestPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryBudgetPolicy(window_s=30)
        self.assertEqual((policy.min_requests, policy.cooldown_s), (1, 0))

    def test_invalid_values_raise(self) -> None:
        for kwargs in (
            {"window_s": 0},
            {"window_s": -5},
            {"window_s": 1.5},
            {"window_s": True},
            {"window_s": 10, "min_requests": 0},
            {"window_s": 10, "cooldown_s": -1},
            {"window_s": 10, "cooldown_s": "5"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryBudgetPolicy(**kwargs)  # type: ignore[arg-type]

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            RetryBudgetPolicy(window_s=10).window_s = 20  # type: ignore[misc]


class TestParseRetryRecord(unittest.TestCase):
    def test_parses_and_strips_service(self) -> None:
        self.assertEqual(
            parse_retry_record({"service": " api ", "ts": 0, "retry": True, "extra": 1}),
            RetryRecord(service="api", ts=0, retry=True),
        )

    def test_malformed_records_raise(self) -> None:
        for item in (
            {"ts": 1, "retry": False},
            {"service": "  ", "ts": 1, "retry": False},
            {"service": 3, "ts": 1, "retry": False},
            {"service": "api", "retry": False},
            {"service": "api", "ts": -1, "retry": False},
            {"service": "api", "ts": 1.0, "retry": False},
            {"service": "api", "ts": True, "retry": False},
            {"service": "api", "ts": 1},
            {"service": "api", "ts": 1, "retry": 1},
            {"service": "api", "ts": 1, "retry": "yes"},
            ["api", 1, False],
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_retry_record(item)  # type: ignore[arg-type]


class TestEvaluateRetryBudgets(unittest.TestCase):
    POLICY = RetryBudgetPolicy(window_s=10, min_requests=4, cooldown_s=5)
    RECORDS = [
        rec("api", 0, False),
        rec("api", 1, False),
        rec("api", 2, True),
        rec("api", 3, False),
        rec("api", 4, True),
        rec("api", 6, False),
        rec("api", 12, False),
    ]

    def test_open_then_close_after_cooldown(self) -> None:
        report = evaluate_retry_budgets(self.RECORDS, {"api": 0.25}, self.POLICY)
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 4, "open", requests=5, retries=2, retry_ratio=0.4),
                CircuitTransition("api", 12, "closed", requests=4, retries=1, retry_ratio=0.25),
            ),
        )
        self.assertEqual(
            report.statuses,
            (
                ServiceBudgetStatus(
                    service="api",
                    as_of=12,
                    requests=4,
                    retries=1,
                    retry_ratio=0.25,
                    budget=0.25,
                    state="closed",
                    opened_at=None,
                ),
            ),
        )

    def test_stays_open_during_cooldown(self) -> None:
        report = evaluate_retry_budgets(self.RECORDS[:6], {"api": 0.25}, self.POLICY)
        (status,) = report.statuses
        self.assertEqual((status.state, status.opened_at), ("open", 4))
        self.assertEqual([t.state for t in report.transitions], ["open"])

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        report = evaluate_retry_budgets(self.RECORDS[:4], {"api": 0.25}, self.POLICY)
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.statuses[0].retry_ratio, 0.25)
        self.assertEqual(report.statuses[0].state, "closed")

    def test_window_excludes_records_at_lower_edge(self) -> None:
        policy = RetryBudgetPolicy(window_s=10)
        report = evaluate_retry_budgets(
            [rec("api", 0, True), rec("api", 10, False)], {"api": 1.0}, policy
        )
        self.assertEqual((report.statuses[0].requests, report.statuses[0].retries), (1, 0))
        report = evaluate_retry_budgets(
            [rec("api", 1, True), rec("api", 10, False)], {"api": 1.0}, policy
        )
        self.assertEqual((report.statuses[0].requests, report.statuses[0].retries), (2, 1))

    def test_min_requests_gates_opening(self) -> None:
        policy = RetryBudgetPolicy(window_s=60, min_requests=3)
        records = [rec("api", 0, True), rec("api", 1, True)]
        self.assertEqual(evaluate_retry_budgets(records, {"api": 0.0}, policy).transitions, ())
        report = evaluate_retry_budgets(records + [rec("api", 2, False)], {"api": 0.0}, policy)
        self.assertEqual(
            report.transitions,
            (CircuitTransition("api", 2, "open", requests=3, retries=2, retry_ratio=2 / 3),),
        )

    def test_closes_when_window_drops_below_min_requests(self) -> None:
        policy = RetryBudgetPolicy(window_s=5, min_requests=2)
        records = [rec("api", 0, True), rec("api", 1, True), rec("api", 10, True)]
        report = evaluate_retry_budgets(records, {"api": 0.5}, policy)
        self.assertEqual(
            [(t.ts, t.state, t.requests) for t in report.transitions],
            [(1, "open", 2), (10, "closed", 1)],
        )

    def test_budget_extremes(self) -> None:
        policy = RetryBudgetPolicy(window_s=10)
        records = [rec("api", 0, True), rec("api", 1, True)]
        self.assertEqual(evaluate_retry_budgets(records, {"api": 1.0}, policy).transitions, ())
        report = evaluate_retry_budgets(records, {"api": 0}, policy)
        self.assertEqual([(t.ts, t.state) for t in report.transitions], [(0, "open")])
        self.assertEqual(report.statuses[0].budget, 0.0)

    def test_services_are_tracked_independently_and_sorted(self) -> None:
        policy = RetryBudgetPolicy(window_s=10)
        records = [rec("search", 0, True), rec("auth", 0, False), rec("auth", 1, True)]
        report = evaluate_retry_budgets(records, {"auth": 0.5, "search": 0.5}, policy)
        self.assertEqual([s.service for s in report.statuses], ["auth", "search"])
        self.assertEqual([s.state for s in report.statuses], ["closed", "open"])
        self.assertEqual([t.service for t in report.transitions], ["search"])

    def test_default_budget_applies_to_unlisted_services(self) -> None:
        policy = RetryBudgetPolicy(window_s=10)
        report = evaluate_retry_budgets(
            [rec("api", 0, True), rec("db", 0, True)], {"api": 1.0}, policy, default_budget=0.5
        )
        self.assertEqual(
            [(s.service, s.budget, s.state) for s in report.statuses],
            [("api", 1.0, "closed"), ("db", 0.5, "open")],
        )

    def test_order_independent_of_input_order(self) -> None:
        records = self.RECORDS + [rec("api", 4, False), rec("db", 4, True), rec("db", 2, False)]
        shuffled = list(records)
        random.Random(27).shuffle(shuffled)
        budgets = {"api": 0.25, "db": 0.5}
        self.assertEqual(
            evaluate_retry_budgets(records, budgets, self.POLICY),
            evaluate_retry_budgets(shuffled, budgets, self.POLICY),
        )

    def test_same_timestamp_replays_non_retries_first(self) -> None:
        policy = RetryBudgetPolicy(window_s=10)
        records = [rec("api", 5, True), rec("api", 5, False)]
        report = evaluate_retry_budgets(records, {"api": 0.5}, policy)
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.statuses[0].retry_ratio, 0.5)

    def test_empty_and_generator_input(self) -> None:
        policy = RetryBudgetPolicy(window_s=10)
        self.assertEqual(evaluate_retry_budgets([], {}, policy), RetryBudgetReport((), ()))
        records = (rec("api", ts, False) for ts in (3, 1))
        report = evaluate_retry_budgets(records, {"api": 0.1}, policy)
        self.assertEqual((report.statuses[0].requests, report.statuses[0].as_of), (2, 3))

    def test_budget_keys_are_stripped(self) -> None:
        policy = RetryBudgetPolicy(window_s=10)
        report = evaluate_retry_budgets([rec("api", 0, True)], {" api ": 0.0}, policy)
        self.assertEqual(report.statuses[0].state, "open")

    def test_missing_budget_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("api", 0, False)], {}, RetryBudgetPolicy(window_s=10))

    def test_invalid_budgets_raise(self) -> None:
        policy = RetryBudgetPolicy(window_s=10)
        for budgets in ({"api": 1.5}, {"api": -0.1}, {"api": "0.5"}, {"api": True}, {"": 0.5}, {1: 0.5}, {"api": 0.5, " api ": 0.1}):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                evaluate_retry_budgets([], budgets, policy)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], {}, policy, default_budget=2.0)

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets(
                [rec("api", 0, False), {"service": "api", "ts": "1", "retry": False}],
                {"api": 0.5},
                RetryBudgetPolicy(window_s=10),
            )

    def test_invalid_policy_and_keyword_only(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], {}, {"window_s": 10})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], {}, RetryBudgetPolicy(window_s=10), 0.5)  # type: ignore[misc]

    def test_report_is_frozen(self) -> None:
        report = evaluate_retry_budgets(self.RECORDS, {"api": 0.25}, self.POLICY)
        with self.assertRaises(FrozenInstanceError):
            report.statuses[0].state = "open"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
