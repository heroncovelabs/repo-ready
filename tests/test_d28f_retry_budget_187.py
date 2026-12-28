import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_retry_budget_187 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RetryBudgetPolicy,
    RetryRecord,
    ServiceBudgetStatus,
    evaluate_retry_budgets,
    parse_record,
)

POLICY = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=2)


def rec(service: str, timestamp: float, retry: bool = False) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


class TestRetryBudgetPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryBudgetPolicy(window_s=5, max_retry_ratio=0.2)
        self.assertEqual(policy.min_requests, 1)
        self.assertEqual(policy.cooldown_s, 0.0)

    def test_boundary_values_accepted(self) -> None:
        RetryBudgetPolicy(window_s=0.001, max_retry_ratio=0)
        RetryBudgetPolicy(window_s=1, max_retry_ratio=1, min_requests=1, cooldown_s=0)

    def test_invalid_values_rejected(self) -> None:
        cases = [
            {"window_s": 0, "max_retry_ratio": 0.5},
            {"window_s": -1, "max_retry_ratio": 0.5},
            {"window_s": float("inf"), "max_retry_ratio": 0.5},
            {"window_s": "10", "max_retry_ratio": 0.5},
            {"window_s": True, "max_retry_ratio": 0.5},
            {"window_s": 10, "max_retry_ratio": -0.1},
            {"window_s": 10, "max_retry_ratio": 1.01},
            {"window_s": 10, "max_retry_ratio": float("nan")},
            {"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 0},
            {"window_s": 10, "max_retry_ratio": 0.5, "min_requests": 1.5},
            {"window_s": 10, "max_retry_ratio": 0.5, "min_requests": True},
            {"window_s": 10, "max_retry_ratio": 0.5, "cooldown_s": -1},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryBudgetPolicy(**kwargs)

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            POLICY.window_s = 1  # type: ignore[misc]


class TestParseRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        self.assertEqual(
            parse_record(rec("api", 3.5, True)),
            RetryRecord(service="api", timestamp=3.5, is_retry=True),
        )

    def test_malformed_records_rejected(self) -> None:
        cases = [
            None,
            ["api", 1, False],
            {"timestamp": 1, "retry": False},
            rec("", 1),
            rec("   ", 1),
            {"service": 7, "timestamp": 1, "retry": False},
            {"service": "api", "retry": False},
            rec("api", -1),
            rec("api", float("nan")),
            rec("api", "1"),
            rec("api", True),
            {"service": "api", "timestamp": 1},
            {"service": "api", "timestamp": 1, "retry": 1},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_record(raw)

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 4"):
            parse_record(rec("api", -1), 4)


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_records_report_configured_services(self) -> None:
        report = evaluate_retry_budgets([], {"b": POLICY, "a": POLICY})
        self.assertEqual(report.transitions, ())
        self.assertEqual(
            report.services,
            tuple(
                ServiceBudgetStatus(
                    service=name,
                    state=CLOSED,
                    requests=0,
                    retries=0,
                    retry_ratio=0.0,
                    max_retry_ratio=0.5,
                    opened_at=None,
                )
                for name in ("a", "b")
            ),
        )

    def test_empty_everything(self) -> None:
        report = evaluate_retry_budgets([], {})
        self.assertEqual((report.services, report.transitions), ((), ()))

    def test_within_budget_stays_closed(self) -> None:
        records = [rec("api", 0), rec("api", 1, True), rec("api", 2), rec("api", 3)]
        report = evaluate_retry_budgets(records, {"api": POLICY})
        self.assertEqual(report.transitions, ())
        (status,) = report.services
        self.assertEqual(status.state, CLOSED)
        self.assertEqual((status.requests, status.retries), (4, 1))
        self.assertEqual(status.retry_ratio, 0.25)

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        records = [rec("api", 0), rec("api", 1, True)]
        report = evaluate_retry_budgets(records, {"api": POLICY})
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].retry_ratio, 0.5)

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        records = [rec("api", 0), rec("api", 1, True), rec("api", 2, True)]
        report = evaluate_retry_budgets(records, {"api": POLICY})
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition(
                    service="api",
                    timestamp=2,
                    from_state=CLOSED,
                    to_state=OPEN,
                    requests=3,
                    retries=2,
                    retry_ratio=2 / 3,
                ),
            ),
        )
        self.assertEqual(report.services[0].state, OPEN)
        self.assertEqual(report.services[0].opened_at, 2)

    def test_min_requests_guards_opening(self) -> None:
        policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=3)
        records = [rec("api", 0, True), rec("api", 1, True)]
        report = evaluate_retry_budgets(records, {"api": policy})
        self.assertEqual(report.transitions, ())
        records.append(rec("api", 2, True))
        report = evaluate_retry_budgets(records, {"api": policy})
        self.assertEqual([t.timestamp for t in report.transitions], [2])

    def test_window_excludes_records_at_lower_boundary(self) -> None:
        # Window at t=10 is (0, 10]: the retry at t=0 has aged out.
        records = [rec("api", 0, True), rec("api", 0, True), rec("api", 10)]
        report = evaluate_retry_budgets(records, {"api": POLICY})
        status = report.services[0]
        self.assertEqual((status.requests, status.retries), (1, 0))
        self.assertEqual(status.state, CLOSED)

    def test_closes_after_cooldown_and_recovery(self) -> None:
        policy = RetryBudgetPolicy(
            window_s=10, max_retry_ratio=0.5, min_requests=2, cooldown_s=5
        )
        records = [
            rec("api", 0, True),
            rec("api", 1, True),  # opens: 2/2
            rec("api", 12),  # window (2, 12] is healthy and 11s >= cooldown
        ]
        report = evaluate_retry_budgets(records, {"api": policy})
        self.assertEqual(
            [(t.timestamp, t.from_state, t.to_state) for t in report.transitions],
            [(1, CLOSED, OPEN), (12, OPEN, CLOSED)],
        )
        self.assertEqual(report.services[0].state, CLOSED)
        self.assertIsNone(report.services[0].opened_at)

    def test_cooldown_keeps_circuit_open(self) -> None:
        policy = RetryBudgetPolicy(
            window_s=2, max_retry_ratio=0.5, min_requests=1, cooldown_s=10
        )
        records = [rec("api", 0, True), rec("api", 5), rec("api", 10)]
        report = evaluate_retry_budgets(records, {"api": policy})
        self.assertEqual(
            [(t.timestamp, t.to_state) for t in report.transitions],
            [(0, OPEN), (10, CLOSED)],
        )

    def test_reopens_after_closing(self) -> None:
        policy = RetryBudgetPolicy(window_s=1, max_retry_ratio=0.0)
        records = [rec("api", 0, True), rec("api", 1), rec("api", 2, True)]
        report = evaluate_retry_budgets(records, {"api": policy})
        self.assertEqual(
            [(t.timestamp, t.to_state) for t in report.transitions],
            [(0, OPEN), (1, CLOSED), (2, OPEN)],
        )

    def test_still_over_budget_stays_open(self) -> None:
        records = [rec("api", 0, True), rec("api", 1, True), rec("api", 2, True)]
        report = evaluate_retry_budgets(records, {"api": POLICY})
        self.assertEqual(len(report.transitions), 1)
        self.assertEqual(report.services[0].opened_at, 1)

    def test_same_timestamp_batch_is_order_independent(self) -> None:
        # Evaluated per record, a retry first would open the circuit at 1/1.
        policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5)
        retry_first = [rec("api", 0, True), rec("api", 0)]
        for records in (retry_first, retry_first[::-1]):
            with self.subTest(records=records):
                report = evaluate_retry_budgets(records, {"api": policy})
                self.assertEqual(report.transitions, ())

    def test_input_order_does_not_change_report(self) -> None:
        records = [
            rec("web", 3, True),
            rec("api", 2, True),
            rec("api", 0),
            rec("web", 1, True),
            rec("api", 1, True),
            rec("web", 2),
        ]
        policies = {"api": POLICY, "web": POLICY}
        expected = evaluate_retry_budgets(records, policies)
        for shuffled in (records[::-1], sorted(records, key=repr)):
            self.assertEqual(evaluate_retry_budgets(shuffled, policies), expected)
        self.assertEqual([s.service for s in expected.services], ["api", "web"])
        self.assertEqual(
            [(t.timestamp, t.service) for t in expected.transitions],
            [(2, "api"), (3, "web")],
        )

    def test_per_service_budgets_are_independent(self) -> None:
        strict = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.1)
        lenient = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.9)
        records = [rec(name, t, t % 2 == 1) for name in ("a", "b") for t in range(4)]
        report = evaluate_retry_budgets(records, {"a": strict, "b": lenient})
        self.assertEqual([s.state for s in report.services], [OPEN, CLOSED])
        self.assertEqual([s.max_retry_ratio for s in report.services], [0.1, 0.9])

    def test_default_policy_covers_unknown_services(self) -> None:
        report = evaluate_retry_budgets(
            [rec("other", 0, True)],
            {"api": POLICY},
            default_policy=RetryBudgetPolicy(window_s=1, max_retry_ratio=0.0),
        )
        self.assertEqual([s.service for s in report.services], ["api", "other"])
        self.assertEqual(report.services[1].state, OPEN)

    def test_accepts_generator_input(self) -> None:
        records = (rec("api", t) for t in range(3))
        report = evaluate_retry_budgets(records, {"api": POLICY})
        self.assertEqual(report.services[0].requests, 3)

    def test_unknown_service_without_default_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no retry budget policy"):
            evaluate_retry_budgets([rec("ghost", 0)], {"api": POLICY})

    def test_malformed_record_rejected_with_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1"):
            evaluate_retry_budgets([rec("api", 0), {"service": "api"}], {"api": POLICY})

    def test_invalid_policies_rejected(self) -> None:
        cases = [
            ([("api", POLICY)], None),
            ({"": POLICY}, None),
            ({3: POLICY}, None),
            ({"api": {"window_s": 10}}, None),
            ({"api": POLICY}, {"window_s": 10}),
        ]
        for policies, default in cases:
            with self.subTest(policies=policies, default=default):
                with self.assertRaises(ValueError):
                    evaluate_retry_budgets([], policies, default_policy=default)


if __name__ == "__main__":
    unittest.main()
