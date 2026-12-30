import unittest

from repo_ready.d30a_retry_budget_137 import (
    MAX_SERVICE_LENGTH,
    STATE_CLOSED,
    STATE_OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudget,
    ServiceStatus,
    evaluate_retry_budgets,
    parse_record,
)


def rec(service: str, timestamp: float, retry: bool) -> RequestRecord:
    return RequestRecord(service=service, timestamp=timestamp, retry=retry)


class TestRetryBudgetValidation(unittest.TestCase):
    def test_valid_budget(self) -> None:
        budget = RetryBudget("api", 0.5, 10, min_requests=3)
        self.assertEqual(budget.min_requests, 3)

    def test_ratio_boundaries_accepted(self) -> None:
        for ratio in (0, 0.0, 1, 1.0):
            with self.subTest(ratio=ratio):
                RetryBudget("api", ratio, 1)

    def test_ratio_out_of_range(self) -> None:
        for ratio in (-0.01, 1.01, float("nan"), float("inf"), float("-inf")):
            with self.subTest(ratio=ratio):
                with self.assertRaises(ValueError):
                    RetryBudget("api", ratio, 1)

    def test_ratio_wrong_type(self) -> None:
        for ratio in (True, "0.5", None):
            with self.subTest(ratio=ratio):
                with self.assertRaises(TypeError):
                    RetryBudget("api", ratio, 1)  # type: ignore[arg-type]

    def test_window_must_be_positive_finite(self) -> None:
        for window in (0, -1, float("inf"), float("nan"), 10**400):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    RetryBudget("api", 0.5, window)
        with self.assertRaises(TypeError):
            RetryBudget("api", 0.5, False)  # type: ignore[arg-type]

    def test_min_requests_validation(self) -> None:
        for value in (0, -3):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RetryBudget("api", 0.5, 1, min_requests=value)
        for value in (1.0, True, "2"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RetryBudget("api", 0.5, 1, min_requests=value)  # type: ignore[arg-type]

    def test_service_names(self) -> None:
        for name in ("a", "svc-1.v2_x", "A" * MAX_SERVICE_LENGTH):
            with self.subTest(name=name):
                RetryBudget(name, 0.5, 1)
        bad = ("", "-api", ".api", "api\n", "my api", "api/x", "A" * (MAX_SERVICE_LENGTH + 1))
        for name in bad:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    RetryBudget(name, 0.5, 1)
        with self.assertRaises(TypeError):
            RetryBudget(None, 0.5, 1)  # type: ignore[arg-type]


class TestRecordValidation(unittest.TestCase):
    def test_parse_record(self) -> None:
        record = parse_record({"service": "api", "timestamp": 3, "retry": True})
        self.assertEqual(record, rec("api", 3, True))

    def test_parse_record_rejects_non_mapping(self) -> None:
        for raw in (None, [], ("api", 1, False), "api"):
            with self.subTest(raw=raw):
                with self.assertRaises(TypeError):
                    parse_record(raw)

    def test_parse_record_key_errors(self) -> None:
        cases = (
            {},
            {"service": "api", "timestamp": 1},
            {"service": "api", "timestamp": 1, "retry": False, "extra": 1},
            {"service": "api", "time": 1, "retry": False},
        )
        for raw in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_record(raw)

    def test_timestamp_validation(self) -> None:
        rec("api", 0, False)
        rec("api", 1.5, False)
        for value in (-1, -0.001, float("nan"), float("inf"), 10**400):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    rec("api", value, False)
        for value in (True, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    rec("api", value, False)  # type: ignore[arg-type]

    def test_retry_must_be_bool(self) -> None:
        for value in (1, 0, "true", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    rec("api", 1, value)  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        report = evaluate_retry_budgets([], [])
        self.assertEqual(report.statuses, ())
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.open_services, ())

    def test_budget_without_records(self) -> None:
        report = evaluate_retry_budgets([], [RetryBudget("api", 0.5, 10)])
        self.assertEqual(
            report.statuses, (ServiceStatus("api", 0, 0, 0.0, STATE_CLOSED),)
        )

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        budget = RetryBudget("api", 0.5, 10, min_requests=2)
        records = [rec("api", 0, False), rec("api", 1, True), rec("api", 2, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions,
            (CircuitTransition("api", 2, STATE_OPEN, 3, 2, 2 / 3),),
        )
        self.assertEqual(report.open_services, ("api",))

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        records = [rec("api", 0, False), rec("api", 1, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.statuses[0].ratio, 0.5)

    def test_exact_ratio_comparison(self) -> None:
        # The binary floats 0.3 and 0.7 lie just below their decimal values,
        # yet 3/10 and 7/10 must count as within budget.
        for ratio, retried in ((0.3, 3), (0.7, 7)):
            with self.subTest(ratio=ratio):
                records = [rec("api", i, i < retried) for i in range(10)]
                budget = RetryBudget("api", ratio, 100, min_requests=10)
                report = evaluate_retry_budgets(records, [budget])
                self.assertEqual(report.statuses[0].state, STATE_CLOSED)

    def test_min_requests_suppresses_opening(self) -> None:
        budget = RetryBudget("api", 0.0, 10, min_requests=3)
        records = [rec("api", 0, True), rec("api", 1, True)]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(report.transitions, ())
        records.append(rec("api", 2, True))
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions, (CircuitTransition("api", 2, STATE_OPEN, 3, 3, 1.0),)
        )

    def test_zero_budget_opens_on_first_retry(self) -> None:
        budget = RetryBudget("api", 0, 5)
        report = evaluate_retry_budgets([rec("api", 0, False), rec("api", 1, True)], [budget])
        self.assertEqual(report.transitions[0].state, STATE_OPEN)

    def test_full_budget_never_opens(self) -> None:
        budget = RetryBudget("api", 1, 5)
        records = [rec("api", i, True) for i in range(5)]
        self.assertEqual(evaluate_retry_budgets(records, [budget]).transitions, ())

    def test_window_eviction_closes_circuit(self) -> None:
        budget = RetryBudget("api", 0.4, 10)
        records = [
            rec("api", 0, True),
            rec("api", 5, False),
            rec("api", 10, False),  # t=0 falls out: window is (0, 10]
        ]
        report = evaluate_retry_budgets(records, [budget])
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 0, STATE_OPEN, 1, 1, 1.0),
                CircuitTransition("api", 10, STATE_CLOSED, 2, 0, 0.0),
            ),
        )
        self.assertEqual(report.statuses[0], ServiceStatus("api", 2, 0, 0.0, STATE_CLOSED))

    def test_window_boundary_inclusive_upper_exclusive_lower(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        just_inside = evaluate_retry_budgets(
            [rec("api", 0.5, True), rec("api", 10, False), rec("api", 10, False)], [budget]
        )
        self.assertEqual(just_inside.statuses[0].requests, 3)
        on_edge = evaluate_retry_budgets(
            [rec("api", 0, True), rec("api", 10, False), rec("api", 10, False)], [budget]
        )
        self.assertEqual(on_edge.statuses[0].requests, 2)

    def test_reopens_after_closing(self) -> None:
        budget = RetryBudget("api", 0.5, 2)
        records = [rec("api", 0, True), rec("api", 3, False), rec("api", 6, True)]
        states = [t.state for t in evaluate_retry_budgets(records, [budget]).transitions]
        self.assertEqual(states, [STATE_OPEN, STATE_CLOSED, STATE_OPEN])

    def test_unsorted_input_is_replayed_in_time_order(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        ordered = [rec("api", 0, False), rec("api", 1, True), rec("api", 2, True)]
        shuffled = [ordered[2], ordered[0], ordered[1]]
        self.assertEqual(
            evaluate_retry_budgets(ordered, [budget]),
            evaluate_retry_budgets(shuffled, [budget]),
        )

    def test_equal_timestamps_keep_input_order(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        first = evaluate_retry_budgets([rec("api", 1, True), rec("api", 1, False)], [budget])
        self.assertEqual(
            [t.state for t in first.transitions], [STATE_OPEN, STATE_CLOSED]
        )
        second = evaluate_retry_budgets([rec("api", 1, False), rec("api", 1, True)], [budget])
        self.assertEqual(second.transitions, ())

    def test_services_are_independent_and_sorted(self) -> None:
        budgets = [RetryBudget("web", 0.5, 10), RetryBudget("api", 0.5, 10)]
        records = [
            rec("web", 0, True),
            {"service": "api", "timestamp": 1, "retry": False},
            rec("web", 2, False),
        ]
        report = evaluate_retry_budgets(records, budgets)
        self.assertEqual([s.service for s in report.statuses], ["api", "web"])
        self.assertEqual(
            [(t.service, t.timestamp, t.state) for t in report.transitions],
            [("web", 0, STATE_OPEN), ("web", 2, STATE_CLOSED)],
        )
        self.assertEqual(report.open_services, ())

    def test_accepts_generators(self) -> None:
        budgets = (b for b in [RetryBudget("api", 0.5, 10)])
        records = (r for r in [rec("api", 0, True)])
        self.assertEqual(evaluate_retry_budgets(records, budgets).open_services, ("api",))

    def test_duplicate_budget(self) -> None:
        budgets = [RetryBudget("api", 0.5, 10), RetryBudget("api", 0.1, 5)]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_retry_budgets([], budgets)

    def test_budget_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [{"service": "api"}])  # type: ignore[list-item]

    def test_unknown_service(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 0: no budget"):
            evaluate_retry_budgets([rec("db", 0, True)], [RetryBudget("api", 0.5, 10)])

    def test_malformed_record_names_position(self) -> None:
        budget = RetryBudget("api", 0.5, 10)
        records = [rec("api", 0, False), {"service": "api", "timestamp": -1, "retry": False}]
        with self.assertRaisesRegex(ValueError, "record 1: timestamp"):
            evaluate_retry_budgets(records, [budget])
        with self.assertRaisesRegex(TypeError, "record 0: record must be a mapping"):
            evaluate_retry_budgets([None], [budget])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
