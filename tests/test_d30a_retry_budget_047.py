import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_retry_budget_047 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    ServiceState,
    evaluate_retry_budgets,
    parse_record,
)


def rec(service: str, timestamp: int, is_retry: bool = False) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "is_retry": is_retry}


def states_of(report) -> list[tuple[int, str]]:
    return [(t.timestamp, t.state) for t in report.transitions]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_opens_when_ratio_exceeds_budget(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.25, min_requests=4)
        records = [rec("api", 0), rec("api", 1), rec("api", 2, True), rec("api", 3, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions,
            (CircuitTransition("api", 3, OPEN, requests=4, retries=2),),
        )
        self.assertEqual(report.transitions[0].retry_ratio, 0.5)
        self.assertEqual(report.states, (ServiceState("api", OPEN, requests=4, retries=2),))

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.1, min_requests=1)
        records = [rec("api", t) for t in range(9)] + [rec("api", 9, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.states[0].retries, 1)
        self.assertEqual(report.states[0].requests, 10)

    def test_min_requests_delays_opening(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.5, min_requests=3)
        records = [rec("api", 0, True), rec("api", 1, True), rec("api", 2)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(states_of(report), [(2, OPEN)])

    def test_closes_when_retries_leave_the_window(self) -> None:
        budget = RetryBudget("api", window_s=10, max_retry_ratio=0.4, min_requests=1)
        records = [rec("api", 0, True), rec("api", 5), rec("api", 10), rec("api", 11)]
        report = evaluate_retry_budgets(records, [budget])
        # At t=10 the window is (0, 10], so the retry at t=0 has expired.
        self.assertEqual(states_of(report), [(0, OPEN), (10, CLOSED)])
        self.assertEqual(report.transitions[1].requests, 2)
        self.assertEqual(report.transitions[1].retries, 0)
        self.assertEqual(report.states[0], ServiceState("api", CLOSED, requests=3, retries=0))

    def test_window_boundary_keeps_record_just_inside(self) -> None:
        budget = RetryBudget("api", window_s=10, max_retry_ratio=0.4, min_requests=1)
        records = [rec("api", 0, True), rec("api", 9)]
        report = evaluate_retry_budgets(records, [budget])
        # At t=9 the window is (-1, 9], so the retry at t=0 still counts.
        self.assertEqual(states_of(report), [(0, OPEN)])
        self.assertEqual(report.states[0], ServiceState("api", OPEN, requests=2, retries=1))

    def test_reopens_after_closing(self) -> None:
        budget = RetryBudget("api", window_s=5, max_retry_ratio=0, min_requests=1)
        records = [rec("api", 0, True), rec("api", 5), rec("api", 6, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(states_of(report), [(0, OPEN), (5, CLOSED), (6, OPEN)])

    def test_ratio_one_never_opens(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=1, min_requests=1)
        records = [rec("api", t, True) for t in range(5)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.states[0].retry_ratio, 1.0)

    def test_services_are_tracked_independently(self) -> None:
        budgets = [
            RetryBudget("search", window_s=60, max_retry_ratio=0.5),
            RetryBudget("auth", window_s=60, max_retry_ratio=0.0),
        ]
        records = [rec("search", 0, True), rec("auth", 1), rec("search", 1)]
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual(
            [(t.service, t.timestamp, t.state) for t in report.transitions],
            [("search", 0, OPEN), ("search", 1, CLOSED)],
        )
        self.assertEqual([s.service for s in report.states], ["auth", "search"])

    def test_order_independent_of_input_order(self) -> None:
        budgets = [
            RetryBudget("a", window_s=3, max_retry_ratio=0.3, min_requests=2),
            RetryBudget("b", window_s=4, max_retry_ratio=0.5, min_requests=1),
        ]
        records = [
            rec("a", 0),
            rec("b", 0, True),
            rec("a", 1, True),
            rec("b", 1),
            rec("a", 1),
            rec("b", 2, True),
            rec("a", 5),
            rec("b", 7),
        ]
        forward = evaluate_retry_budgets(records, budgets)
        backward = evaluate_retry_budgets(list(reversed(records)), list(reversed(budgets)))
        self.assertEqual(forward, backward)

    def test_first_attempts_replay_before_retries_at_same_instant(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.5, min_requests=1)
        records = [rec("api", 0, True), rec("api", 0)]
        report = evaluate_retry_budgets(records, [budget])
        # The first attempt lands first, so the ratio goes 0/1 then 1/2.
        self.assertEqual(report.transitions, ())

    def test_accepts_request_record_instances_and_generators(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.0)
        records = (RequestRecord("api", t, t == 2) for t in range(3))
        report = evaluate_retry_budgets(records, iter([budget]))
        self.assertEqual(states_of(report), [(2, OPEN)])

    def test_empty_inputs(self) -> None:
        report = evaluate_retry_budgets([], [])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.states, ())
        report = evaluate_retry_budgets([], [RetryBudget("api", window_s=1, max_retry_ratio=0.5)])
        self.assertEqual(report.states, (ServiceState("api", CLOSED, requests=0, retries=0),))
        self.assertEqual(report.states[0].retry_ratio, 0.0)

    def test_record_without_budget_raises(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.5)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("other", 0)], [budget])

    def test_duplicate_budget_raises(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.5)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [budget, budget])

    def test_non_budget_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]

    def test_malformed_record_in_batch_raises(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.5)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("api", 0), {"service": "api"}], [budget])


class TestRetryBudgetValidation(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        for ratio in (0, 0.0, 1, 1.0, 0.5):
            with self.subTest(ratio=ratio):
                RetryBudget("api", window_s=1, max_retry_ratio=ratio, min_requests=1)

    def test_invalid_ratio(self) -> None:
        for ratio in (-0.01, 1.01, float("nan"), float("inf"), True, "0.5", None):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                RetryBudget("api", window_s=60, max_retry_ratio=ratio)  # type: ignore[arg-type]

    def test_invalid_window(self) -> None:
        for window in (0, -1, 1.5, True, "60", None):
            with self.subTest(window=window), self.assertRaises(ValueError):
                RetryBudget("api", window_s=window, max_retry_ratio=0.5)  # type: ignore[arg-type]

    def test_invalid_min_requests(self) -> None:
        for minimum in (0, -3, 2.0, False):
            with self.subTest(minimum=minimum), self.assertRaises(ValueError):
                RetryBudget("api", window_s=60, max_retry_ratio=0.5, min_requests=minimum)  # type: ignore[arg-type]

    def test_invalid_service(self) -> None:
        for service in ("", " api", "api ", "api\n", "-api", "a b", "a" * 129, 3, None):
            with self.subTest(service=service), self.assertRaises(ValueError):
                RetryBudget(service, window_s=60, max_retry_ratio=0.5)  # type: ignore[arg-type]

    def test_budget_is_frozen(self) -> None:
        budget = RetryBudget("api", window_s=60, max_retry_ratio=0.5)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 1  # type: ignore[misc]


class TestParseRecord(unittest.TestCase):
    def test_parses_valid_record(self) -> None:
        self.assertEqual(
            parse_record({"service": "svc.v2_a-b", "timestamp": 0, "is_retry": True}),
            RequestRecord("svc.v2_a-b", 0, True),
        )

    def test_missing_or_unknown_keys(self) -> None:
        for raw in (
            {},
            {"service": "api", "timestamp": 1},
            {"service": "api", "timestamp": 1, "is_retry": False, "extra": 1},
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_record(raw)

    def test_invalid_values(self) -> None:
        for raw in (
            rec("api", -1),
            rec("api", 1.0),  # type: ignore[arg-type]
            rec("api", True),  # type: ignore[arg-type]
            rec("api", "5"),  # type: ignore[arg-type]
            {"service": "api", "timestamp": 1, "is_retry": 1},
            {"service": "api", "timestamp": 1, "is_retry": "yes"},
            rec("", 1),
            rec("api\n", 1),
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_record(raw)

    def test_non_mapping_raises(self) -> None:
        for raw in (None, [("service", "api")], "api"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_record(raw)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
