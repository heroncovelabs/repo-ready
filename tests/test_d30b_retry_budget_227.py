import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_retry_budget_227 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    ServiceState,
    evaluate_retry_budgets,
    parse_record,
)


def rec(service: str, timestamp: int, retry: bool) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


def states(report) -> dict[str, str]:
    return {s.service: s.state for s in report.services}


class TestRetryBudget(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        RetryBudget("api", 0, 1)
        RetryBudget("api", 1, 1, min_requests=1, cooldown_s=0)
        RetryBudget("api.v2_x-y", 0.5, 60)

    def test_rejects_bad_ratio(self) -> None:
        for ratio in (-0.01, 1.01, float("nan"), float("inf"), True, "0.5", None):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                RetryBudget("api", ratio, 60)  # type: ignore[arg-type]

    def test_rejects_bad_ints(self) -> None:
        cases = [
            {"window_s": 0},
            {"window_s": -1},
            {"window_s": 1.5},
            {"window_s": True},
            {"min_requests": 0},
            {"min_requests": "3"},
            {"cooldown_s": -1},
            {"cooldown_s": 2.0},
        ]
        for overrides in cases:
            kwargs = {"service": "api", "max_retry_ratio": 0.2, "window_s": 60}
            kwargs.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                RetryBudget(**kwargs)  # type: ignore[arg-type]

    def test_rejects_bad_service(self) -> None:
        for service in ("", " api", "api ", "api\n", "-api", "a b", 7, None):
            with self.subTest(service=service), self.assertRaises(ValueError):
                RetryBudget(service, 0.2, 60)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        budget = RetryBudget("api", 0.2, 60)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 5  # type: ignore[misc]


class TestParseRecord(unittest.TestCase):
    def test_parses_mapping(self) -> None:
        self.assertEqual(parse_record(rec("api", 0, True)), RequestRecord("api", 0, True))

    def test_passes_through_record(self) -> None:
        record = RequestRecord("api", 3, False)
        self.assertIs(parse_record(record), record)

    def test_rejects_malformed(self) -> None:
        cases = [
            None,
            ["api", 1, True],
            "api",
            {"service": "api", "timestamp": 1},
            {"service": "api", "retry": True},
            {"timestamp": 1, "retry": True},
            {**rec("api", 1, True), "extra": 1},
            rec("api", -1, True),
            rec("api", 1.0, True),
            rec("api", "1", True),
            rec("api", True, True),
            rec("api", 1, 1),
            rec("api", 1, "yes"),
            rec("", 1, True),
            rec("api\n", 1, True),
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_record(raw)  # type: ignore[arg-type]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        report = evaluate_retry_budgets([], [])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services, ())

    def test_budget_without_records_is_closed(self) -> None:
        report = evaluate_retry_budgets([], [RetryBudget("api", 0.2, 60)])
        self.assertEqual(report.services, (ServiceState("api", CLOSED, 0, 0, 0.0),))

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        budget = RetryBudget("api", 0.5, 60, min_requests=2)
        records = [rec("api", 0, False), rec("api", 1, True), rec("api", 2, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions,
            (CircuitTransition("api", 2, CLOSED, OPEN, 3, 2, 2 / 3),),
        )
        self.assertEqual(report.services, (ServiceState("api", OPEN, 3, 2, 2 / 3),))

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        budget = RetryBudget("api", 0.1, 60, min_requests=10)
        records = [rec("api", t, t == 0) for t in range(10)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].ratio, 0.1)
        report = evaluate_retry_budgets(records + [rec("api", 10, True)], [budget])
        self.assertEqual(
            report.transitions,
            (CircuitTransition("api", 10, CLOSED, OPEN, 11, 2, 2 / 11),),
        )

    def test_min_requests_gates_opening(self) -> None:
        budget = RetryBudget("api", 0.2, 60, min_requests=3)
        records = [rec("api", 0, True), rec("api", 1, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.transitions, ())
        report = evaluate_retry_budgets(records + [rec("api", 2, False)], [budget])
        self.assertEqual([t.timestamp for t in report.transitions], [2])

    def test_zero_ratio_opens_on_any_retry(self) -> None:
        budget = RetryBudget("api", 0, 60)
        records = [rec("api", 0, False), rec("api", 1, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual([t.timestamp for t in report.transitions], [1])

    def test_full_ratio_never_opens(self) -> None:
        budget = RetryBudget("api", 1, 60)
        records = [rec("api", t, True) for t in range(5)]
        self.assertEqual(evaluate_retry_budgets(records, [budget]).transitions, ())

    def test_window_slides_and_circuit_closes(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        records = [rec("api", 0, True), rec("api", 10, False)]
        report = evaluate_retry_budgets(records, [budget])
        # At t=10 the window (0, 10] no longer holds the retry at t=0.
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 0, CLOSED, OPEN, 1, 1, 1.0),
                CircuitTransition("api", 10, OPEN, CLOSED, 1, 0, 0.0),
            ),
        )
        self.assertEqual(report.services, (ServiceState("api", CLOSED, 1, 0, 0.0),))

    def test_window_keeps_records_just_inside(self) -> None:
        budget = RetryBudget("api", 0.4, 10)
        records = [rec("api", 1, True), rec("api", 10, False)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.services, (ServiceState("api", OPEN, 2, 1, 0.5),))
        self.assertEqual(len(report.transitions), 1)

    def test_cooldown_delays_closing(self) -> None:
        budget = RetryBudget("api", 0.5, 5, cooldown_s=20)
        records = [rec("api", 0, True), rec("api", 10, False), rec("api", 20, False)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            [(t.timestamp, t.to_state) for t in report.transitions],
            [(0, OPEN), (20, CLOSED)],
        )

    def test_reopens_after_closing(self) -> None:
        budget = RetryBudget("api", 0.5, 5)
        records = [
            rec("api", 0, True),
            rec("api", 10, False),
            rec("api", 20, True),
        ]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            [(t.timestamp, t.from_state, t.to_state) for t in report.transitions],
            [(0, CLOSED, OPEN), (10, OPEN, CLOSED), (20, CLOSED, OPEN)],
        )

    def test_services_are_independent_and_sorted(self) -> None:
        budgets = [RetryBudget("web", 0.5, 60), RetryBudget("api", 0.5, 60)]
        records = [rec("web", 0, False), rec("api", 0, True), rec("web", 1, False)]
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual([s.service for s in report.services], ["api", "web"])
        self.assertEqual(states(report), {"api": OPEN, "web": CLOSED})

    def test_result_independent_of_input_order(self) -> None:
        budgets = [RetryBudget("api", 0.3, 10, min_requests=2), RetryBudget("db", 0.5, 5)]
        records = [
            rec("api", 0, False),
            rec("db", 0, True),
            rec("api", 3, True),
            rec("api", 3, False),
            rec("db", 6, False),
            rec("api", 15, False),
        ]
        expected = evaluate_retry_budgets(records, budgets)
        self.assertEqual(evaluate_retry_budgets(list(reversed(records)), budgets), expected)
        self.assertEqual(
            evaluate_retry_budgets(records, list(reversed(budgets))), expected
        )

    def test_accepts_record_instances_and_generators(self) -> None:
        budget = RetryBudget("api", 0.5, 60)
        records = (RequestRecord("api", t, True) for t in range(2))
        report = evaluate_retry_budgets(records, iter([budget]))
        self.assertEqual(report.services[0].state, OPEN)

    def test_rejects_unknown_service(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("db", 0, True)], [RetryBudget("api", 0.5, 60)])

    def test_rejects_duplicate_budget(self) -> None:
        budgets = [RetryBudget("api", 0.5, 60), RetryBudget("api", 0.2, 30)]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], budgets)

    def test_rejects_non_budget(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec("api", -5, True)], [RetryBudget("api", 0.5, 60)])


if __name__ == "__main__":
    unittest.main()
