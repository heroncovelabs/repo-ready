import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_retry_budget_187 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RetryBudgetPolicy,
    ServiceBudget,
    evaluate_retry_budgets,
)


def rec(service: str, timestamp: int, retry: bool = False) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


POLICY = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=2, open_duration_s=30)


class TestRetryBudgetPolicy(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        RetryBudgetPolicy(window_s=1, max_retry_ratio=0, min_requests=1, open_duration_s=1)
        RetryBudgetPolicy(window_s=1, max_retry_ratio=1.0)

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            POLICY.window_s = 5  # type: ignore[misc]

    def test_invalid_integers(self) -> None:
        for field in ("window_s", "min_requests", "open_duration_s"):
            for bad in (0, -1, 1.5, "10", True, None):
                kwargs = {"window_s": 10, "max_retry_ratio": 0.5, field: bad}
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    RetryBudgetPolicy(**kwargs)  # type: ignore[arg-type]

    def test_invalid_ratio(self) -> None:
        for bad in (-0.01, 1.01, float("nan"), float("inf"), "0.5", True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryBudgetPolicy(window_s=10, max_retry_ratio=bad)  # type: ignore[arg-type]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_records(self) -> None:
        report = evaluate_retry_budgets([], {"api": POLICY})
        self.assertEqual(report.transitions, ())
        self.assertEqual(
            report.services,
            (ServiceBudget("api", CLOSED, None, 0, 0, 0.0, 0, 0),),
        )

    def test_empty_everything(self) -> None:
        report = evaluate_retry_budgets([], {})
        self.assertEqual((report.transitions, report.services), ((), ()))

    def test_within_budget_stays_closed(self) -> None:
        records = [rec("api", 0), rec("api", 1, True), rec("api", 2), rec("api", 3, True)]
        report = evaluate_retry_budgets(records, {"api": POLICY})
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0], ServiceBudget("api", CLOSED, None, 4, 2, 0.5, 4, 0))

    def test_ratio_above_budget_opens(self) -> None:
        records = [rec("api", 0), rec("api", 1, True), rec("api", 2, True)]
        report = evaluate_retry_budgets(records, {"api": POLICY})
        self.assertEqual(report.transitions, (CircuitTransition("api", 2, OPEN, 3, 2, 2 / 3),))
        self.assertEqual(report.services[0], ServiceBudget("api", OPEN, 32, 3, 2, 2 / 3, 3, 0))

    def test_min_requests_gates_opening(self) -> None:
        policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.0, min_requests=3)
        report = evaluate_retry_budgets([rec("api", 0, True), rec("api", 1, True)], {"api": policy})
        self.assertEqual(report.transitions, ())
        report = evaluate_retry_budgets(
            [rec("api", 0, True), rec("api", 1, True), rec("api", 2)], {"api": policy}
        )
        self.assertEqual([t.timestamp for t in report.transitions], [2])

    def test_zero_ratio_opens_on_any_retry(self) -> None:
        policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.0)
        report = evaluate_retry_budgets([rec("api", 0), rec("api", 5, True)], {"api": policy})
        self.assertEqual([(t.timestamp, t.state) for t in report.transitions], [(5, OPEN)])

    def test_full_ratio_never_opens(self) -> None:
        policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=1.0)
        records = [rec("api", t, True) for t in range(5)]
        report = evaluate_retry_budgets(records, {"api": policy})
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].retry_ratio, 1.0)

    def test_window_boundary_evicts_oldest(self) -> None:
        # The window is (now - 10, now]: the retry at 0 leaves at 10.
        records = [rec("api", 0, True), rec("api", 1), rec("api", 10, True)]
        report = evaluate_retry_budgets(records, {"api": POLICY})
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].window_requests, 2)
        self.assertEqual(report.services[0].window_retries, 1)

        records = [rec("api", 0, True), rec("api", 1), rec("api", 9, True)]
        report = evaluate_retry_budgets(records, {"api": POLICY})
        self.assertEqual([t.timestamp for t in report.transitions], [9])

    def test_open_rejects_then_closes_at_deadline(self) -> None:
        policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=1, open_duration_s=5)
        records = [
            rec("api", 0, True),  # opens until 5
            rec("api", 3),  # rejected
            rec("api", 4, True),  # rejected
            rec("api", 8),  # closes at 5, accepted into a fresh window
        ]
        report = evaluate_retry_budgets(records, {"api": policy})
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 0, OPEN, 1, 1, 1.0),
                CircuitTransition("api", 5, CLOSED, 0, 0, 0.0),
            ),
        )
        self.assertEqual(report.services[0], ServiceBudget("api", CLOSED, None, 1, 0, 0.0, 2, 2))

    def test_request_at_deadline_closes_and_can_reopen(self) -> None:
        policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, min_requests=1, open_duration_s=5)
        report = evaluate_retry_budgets(
            [rec("api", 0, True), rec("api", 4, True), rec("api", 5, True)], {"api": policy}
        )
        self.assertEqual(
            [(t.timestamp, t.state) for t in report.transitions],
            [(0, OPEN), (5, CLOSED), (5, OPEN)],
        )
        self.assertEqual(report.services[0].open_until, 10)
        self.assertEqual(report.services[0].rejected, 1)

    def test_services_are_independent_and_sorted(self) -> None:
        policies = {
            "web": RetryBudgetPolicy(window_s=10, max_retry_ratio=0.0, open_duration_s=5),
            "api": RetryBudgetPolicy(window_s=10, max_retry_ratio=0.5, open_duration_s=100),
        }
        records = [
            rec("web", 0, True),  # web opens until 5
            rec("api", 1, True),  # api opens until 101
            rec("web", 20),  # web closes at 5
        ]
        report = evaluate_retry_budgets(records, policies)
        self.assertEqual([s.service for s in report.services], ["api", "web"])
        self.assertEqual([s.state for s in report.services], [OPEN, CLOSED])
        self.assertEqual(
            [(t.timestamp, t.service, t.state) for t in report.transitions],
            [(0, "web", OPEN), (1, "api", OPEN), (5, "web", CLOSED)],
        )

    def test_transitions_sorted_chronologically_across_services(self) -> None:
        policy = RetryBudgetPolicy(window_s=10, max_retry_ratio=0.0, open_duration_s=10)
        records = [rec("a", 0, True), rec("b", 20, True), rec("a", 30)]
        report = evaluate_retry_budgets(records, {"a": policy, "b": policy})
        self.assertEqual(
            [(t.timestamp, t.service, t.state) for t in report.transitions],
            [(0, "a", OPEN), (10, "a", CLOSED), (20, "b", OPEN)],
        )

    def test_input_order_does_not_matter(self) -> None:
        records = [rec("api", 2, True), rec("web", 1), rec("api", 0), rec("api", 2), rec("web", 1, True)]
        policies = {"api": POLICY, "web": POLICY}
        expected = evaluate_retry_budgets(records, policies)
        for shuffled in (list(reversed(records)), records[2:] + records[:2]):
            with self.subTest(order=shuffled):
                self.assertEqual(evaluate_retry_budgets(shuffled, policies), expected)

    def test_default_policy_applies_to_unknown_services(self) -> None:
        report = evaluate_retry_budgets(
            [rec("new-svc", 0, True)], {}, default_policy=RetryBudgetPolicy(1, 0.0)
        )
        self.assertEqual(report.services[0].service, "new-svc")
        self.assertEqual(report.services[0].state, OPEN)

    def test_missing_policy_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no retry budget policy"):
            evaluate_retry_budgets([rec("other", 0)], {"api": POLICY})

    def test_accepts_generator(self) -> None:
        report = evaluate_retry_budgets((rec("api", t) for t in range(3)), {"api": POLICY})
        self.assertEqual(report.services[0].accepted, 3)


class TestInvalidInput(unittest.TestCase):
    def assert_bad_record(self, record: object) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("api", 0), record], {"api": POLICY})  # type: ignore[list-item]

    def test_non_mapping_record(self) -> None:
        for bad in (None, "api", ["api", 0, False], ("api", 0, False)):
            with self.subTest(bad=bad):
                self.assert_bad_record(bad)

    def test_missing_and_unknown_keys(self) -> None:
        self.assert_bad_record({"service": "api", "timestamp": 1})
        self.assert_bad_record({"service": "api", "retry": False})
        self.assert_bad_record({"timestamp": 1, "retry": False})
        self.assert_bad_record({"service": "api", "timestamp": 1, "retry": False, "retires": 1})
        self.assert_bad_record({})

    def test_bad_service(self) -> None:
        for bad in ("", " ", "api\n", " api", "api ", "-api", "a/b", "a b", None, 1):
            with self.subTest(bad=bad):
                self.assert_bad_record(rec(bad, 1))  # type: ignore[arg-type]

    def test_bad_timestamp(self) -> None:
        for bad in (-1, 1.0, "1", True, None):
            with self.subTest(bad=bad):
                self.assert_bad_record(rec("api", bad))  # type: ignore[arg-type]

    def test_bad_retry(self) -> None:
        for bad in (0, 1, "true", None):
            with self.subTest(bad=bad):
                self.assert_bad_record(rec("api", 1, bad))  # type: ignore[arg-type]

    def test_bad_policies(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [("api", POLICY)])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], {"api": {"window_s": 10}})  # type: ignore[dict-item]
        for bad in ("", "api\n", "a b"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_retry_budgets([], {bad: POLICY})

    def test_bad_default_policy(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], {}, default_policy={"window_s": 10})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
