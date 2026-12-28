import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_retry_budget_127 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    ServiceStatus,
    evaluate_retry_budgets,
    parse_records,
)


def rec(service: str, timestamp: float, retry: bool) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


def states(report) -> list[tuple[str, float, str]]:
    return [(t.service, t.timestamp, t.state) for t in report.transitions]


class TestRetryBudget(unittest.TestCase):
    def test_valid_budget_defaults(self) -> None:
        budget = RetryBudget("api", 0.2, 60)
        self.assertEqual(budget.min_requests, 1)
        with self.assertRaises(FrozenInstanceError):
            budget.window_s = 10  # type: ignore[misc]

    def test_boundary_ratios_accepted(self) -> None:
        RetryBudget("api", 0.0, 1)
        RetryBudget("api", 1.0, 0.5)

    def test_invalid_budgets(self) -> None:
        bad = [
            ("", 0.2, 60, 1),
            ("  ", 0.2, 60, 1),
            (None, 0.2, 60, 1),
            ("api", -0.1, 60, 1),
            ("api", 1.1, 60, 1),
            ("api", True, 60, 1),
            ("api", "0.2", 60, 1),
            ("api", float("nan"), 60, 1),
            ("api", 0.2, 0, 1),
            ("api", 0.2, -5, 1),
            ("api", 0.2, float("inf"), 1),
            ("api", 0.2, True, 1),
            ("api", 0.2, 60, 0),
            ("api", 0.2, 60, 1.5),
            ("api", 0.2, 60, True),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                RetryBudget(*args)  # type: ignore[arg-type]


class TestParseRecords(unittest.TestCase):
    def test_parses_in_input_order(self) -> None:
        records = parse_records([rec("b", 2, True), rec("a", 1.5, False)])
        self.assertEqual(
            records,
            [RequestRecord("b", 2, True), RequestRecord("a", 1.5, False)],
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_records([]), [])

    def test_malformed_records(self) -> None:
        bad = [
            "not a mapping",
            {"timestamp": 1, "retry": False},
            rec("", 1, False),
            rec("api", -1, False),
            rec("api", float("nan"), False),
            rec("api", float("inf"), False),
            rec("api", True, False),
            rec("api", "1", False),
            {"service": "api", "retry": False},
            rec("api", 1, 1),  # type: ignore[arg-type]
            {"service": "api", "timestamp": 1},
        ]
        for item in bad:
            with self.subTest(item=item):
                with self.assertRaisesRegex(ValueError, r"^record 1: "):
                    parse_records([rec("api", 0, False), item])  # type: ignore[list-item]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_records(self) -> None:
        report = evaluate_retry_budgets([], [RetryBudget("api", 0.5, 10)])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services, ())
        self.assertEqual(report.open_services, ())

    def test_no_budgets_and_no_records(self) -> None:
        report = evaluate_retry_budgets([], [])
        self.assertEqual(report.transitions, ())

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        budget = RetryBudget("api", 0.5, 10, min_requests=2)
        records = [rec("api", 0, True), rec("api", 1, False), rec("api", 2, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions,
            (CircuitTransition("api", 2, OPEN, 3, 2, 2 / 3),),
        )
        self.assertEqual(report.services, (ServiceStatus("api", 3, 2, 2 / 3, OPEN),))
        self.assertEqual(report.open_services, ("api",))

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        records = [rec("api", 0, False), rec("api", 1, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].retry_ratio, 0.5)
        self.assertEqual(report.services[0].state, CLOSED)

    def test_min_requests_gates_opening(self) -> None:
        budget = RetryBudget("api", 0.0, 10, min_requests=3)
        records = [rec("api", 0, True), rec("api", 1, True), rec("api", 2, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(states(report), [("api", 2, OPEN)])

    def test_zero_budget_opens_on_first_retry(self) -> None:
        report = evaluate_retry_budgets([rec("api", 0, True)], [RetryBudget("api", 0.0, 5)])
        self.assertEqual(states(report), [("api", 0, OPEN)])

    def test_full_budget_never_opens(self) -> None:
        records = [rec("api", t, True) for t in range(5)]
        report = evaluate_retry_budgets(records, [RetryBudget("api", 1.0, 5)])
        self.assertEqual(report.transitions, ())

    def test_window_slides_and_circuit_closes(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        records = [
            rec("api", 0, True),
            rec("api", 5, True),
            rec("api", 12, False),
            rec("api", 16, False),
        ]
        report = evaluate_retry_budgets(records, [budget])
        # At t=12 the t=0 retry has left; window {5: retry, 12: ok} is 0.5.
        self.assertEqual(states(report), [("api", 0, OPEN), ("api", 12, CLOSED)])
        self.assertEqual(report.services, (ServiceStatus("api", 2, 0, 0.0, CLOSED),))

    def test_record_exactly_window_old_is_evicted(self) -> None:
        budget = RetryBudget("api", 0.4, 10)
        records = [rec("api", 0, True), rec("api", 10, False)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(states(report), [("api", 0, OPEN), ("api", 10, CLOSED)])
        self.assertEqual(report.services[0].requests, 1)

    def test_record_just_inside_window_is_kept(self) -> None:
        budget = RetryBudget("api", 0.4, 10)
        records = [rec("api", 0, True), rec("api", 9.5, False)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(states(report), [("api", 0, OPEN)])
        self.assertEqual(report.services[0].requests, 2)

    def test_unsorted_input_is_replayed_by_timestamp(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        ordered = [rec("api", 0, True), rec("api", 5, True), rec("api", 12, False)]
        shuffled = [ordered[2], ordered[0], ordered[1]]
        self.assertEqual(
            evaluate_retry_budgets(shuffled, [budget]),
            evaluate_retry_budgets(ordered, [budget]),
        )

    def test_ties_keep_input_order(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        first = evaluate_retry_budgets([rec("api", 1, True), rec("api", 1, False)], [budget])
        second = evaluate_retry_budgets([rec("api", 1, False), rec("api", 1, True)], [budget])
        self.assertEqual(states(first), [("api", 1, OPEN), ("api", 1, CLOSED)])
        self.assertEqual(states(second), [])

    def test_services_are_independent_and_sorted(self) -> None:
        budgets = [RetryBudget("web", 0.0, 10), RetryBudget("db", 0.0, 10)]
        records = [rec("web", 3, True), rec("db", 3, True), rec("db", 1, False)]
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual(states(report), [("db", 3, OPEN), ("web", 3, OPEN)])
        self.assertEqual([s.service for s in report.services], ["db", "web"])
        self.assertEqual(report.services[0], ServiceStatus("db", 2, 1, 0.5, OPEN))
        self.assertEqual(report.open_services, ("db", "web"))

    def test_budget_without_records_is_omitted(self) -> None:
        budgets = [RetryBudget("api", 0.5, 10), RetryBudget("idle", 0.5, 10)]
        report = evaluate_retry_budgets([rec("api", 0, False)], budgets)
        self.assertEqual([s.service for s in report.services], ["api"])

    def test_accepts_request_record_objects(self) -> None:
        records = [RequestRecord("api", 0, True), rec("api", 1, True)]
        report = evaluate_retry_budgets(records, [RetryBudget("api", 0.5, 10)])
        self.assertEqual(states(report), [("api", 0, OPEN)])

    def test_unknown_service_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r"record 1: no budget for service 'other'"):
            evaluate_retry_budgets(
                [rec("api", 0, False), rec("other", 1, False)],
                [RetryBudget("api", 0.5, 10)],
            )

    def test_malformed_record_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^record 0: retry must be a boolean"):
            evaluate_retry_budgets(
                [{"service": "api", "timestamp": 0, "retry": "yes"}],
                [RetryBudget("api", 0.5, 10)],
            )

    def test_duplicate_budget_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate budget"):
            evaluate_retry_budgets([], [RetryBudget("api", 0.5, 10), RetryBudget("api", 0.1, 5)])

    def test_non_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
