import unittest

from repo_ready.d30b_retry_budget_137 import (
    CLOSED,
    OPEN,
    BudgetStatus,
    CircuitTransition,
    ErrorBudget,
    RequestRecord,
    RetryBudgetTracker,
    evaluate_window,
)


def budget(**overrides: object) -> ErrorBudget:
    values: dict[str, object] = {
        "service": "api",
        "max_retry_ratio": 0.5,
        "window_seconds": 10,
        "min_requests": 1,
    }
    values.update(overrides)
    return ErrorBudget(**values)  # type: ignore[arg-type]


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget_normalises_numbers_to_float(self) -> None:
        b = budget(max_retry_ratio=1, window_seconds=5)
        self.assertIsInstance(b.max_retry_ratio, float)
        self.assertIsInstance(b.window_seconds, float)
        self.assertEqual(b.min_requests, 1)

    def test_ratio_boundaries_are_inclusive(self) -> None:
        self.assertEqual(budget(max_retry_ratio=0).max_retry_ratio, 0.0)
        self.assertEqual(budget(max_retry_ratio=1.0).max_retry_ratio, 1.0)

    def test_ratio_out_of_range_rejected(self) -> None:
        for value in (-0.01, 1.01, 2):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    budget(max_retry_ratio=value)

    def test_ratio_non_finite_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    budget(max_retry_ratio=value)

    def test_ratio_huge_int_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=10**400)

    def test_ratio_wrong_type_rejected(self) -> None:
        for value in (True, "0.5", None, [0.5], {"r": 0.5}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    budget(max_retry_ratio=value)

    def test_window_must_be_positive_finite_real(self) -> None:
        for value in (0, -1, 0.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    budget(window_seconds=value)
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    budget(window_seconds=value)
        with self.assertRaises(ValueError):
            budget(window_seconds=10**400)

    def test_window_wrong_type_rejected(self) -> None:
        for value in (True, "10", None, [10]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    budget(window_seconds=value)

    def test_min_requests_rules(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)
        with self.assertRaises(TypeError):
            budget(min_requests=True)
        with self.assertRaises(TypeError):
            budget(min_requests=1.0)

    def test_service_rules(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="")
        with self.assertRaises(ValueError):
            budget(service="   ")
        with self.assertRaises(TypeError):
            budget(service=None)
        with self.assertRaises(TypeError):
            budget(service=["api"])


class TestRequestRecordValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = RequestRecord("api", 3, 2)
        self.assertEqual(r.timestamp, 3.0)
        self.assertIsInstance(r.timestamp, float)
        self.assertEqual(r.retries, 2)

    def test_default_retries_is_zero(self) -> None:
        self.assertEqual(RequestRecord("api", 1.5).retries, 0)

    def test_timestamp_rules(self) -> None:
        for value in (float("nan"), float("inf"), 10**400):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RequestRecord("api", value, 0)
        for value in (True, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RequestRecord("api", value, 0)

    def test_retries_rules(self) -> None:
        with self.assertRaises(ValueError):
            RequestRecord("api", 1, -1)
        for value in (True, 1.0, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RequestRecord("api", 1, value)

    def test_service_rules(self) -> None:
        with self.assertRaises(ValueError):
            RequestRecord("", 1, 0)
        with self.assertRaises(TypeError):
            RequestRecord(b"api", 1, 0)


class TestEvaluateWindow(unittest.TestCase):
    def test_empty_records_are_closed_with_zero_ratio(self) -> None:
        status = evaluate_window(budget(), [], 10)
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(status.requests, 0)
        self.assertEqual(status.retries, 0)
        self.assertEqual(status.retry_ratio, 0.0)
        self.assertEqual(status.window_start, 0.0)

    def test_ratio_is_retries_over_requests(self) -> None:
        records = [RequestRecord("api", 5, 1), RequestRecord("api", 6, 0), RequestRecord("api", 7, 1)]
        status = evaluate_window(budget(max_retry_ratio=1.0), records, 10)
        self.assertEqual(status.requests, 3)
        self.assertEqual(status.retries, 2)
        self.assertAlmostEqual(status.retry_ratio, 2 / 3)
        self.assertEqual(status.state, CLOSED)

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        records = [RequestRecord("api", 5, 1), RequestRecord("api", 6, 0)]
        status = evaluate_window(budget(max_retry_ratio=0.5), records, 10)
        self.assertEqual(status.retry_ratio, 0.5)
        self.assertEqual(status.state, CLOSED)

    def test_ratio_above_budget_opens(self) -> None:
        records = [RequestRecord("api", 5, 2), RequestRecord("api", 6, 0)]
        status = evaluate_window(budget(max_retry_ratio=0.5), records, 10)
        self.assertEqual(status.state, OPEN)

    def test_min_requests_gates_opening(self) -> None:
        records = [RequestRecord("api", 5, 3)]
        self.assertEqual(
            evaluate_window(budget(min_requests=2), records, 10).state, CLOSED
        )
        self.assertEqual(
            evaluate_window(budget(min_requests=1), records, 10).state, OPEN
        )

    def test_window_lower_bound_is_exclusive(self) -> None:
        b = budget(window_seconds=10)
        # window is (0, 10]: a record at exactly 0 is outside, at 10 is inside.
        edge = [RequestRecord("api", 0, 5)]
        self.assertEqual(evaluate_window(b, edge, 10).requests, 0)
        inside = [RequestRecord("api", 0.5, 5)]
        self.assertEqual(evaluate_window(b, inside, 10).requests, 1)
        upper = [RequestRecord("api", 10, 5)]
        self.assertEqual(evaluate_window(b, upper, 10).requests, 1)

    def test_old_records_are_excluded(self) -> None:
        records = [RequestRecord("api", 1, 9), RequestRecord("api", 95, 0)]
        status = evaluate_window(budget(window_seconds=10), records, 100)
        self.assertEqual(status.requests, 1)
        self.assertEqual(status.retries, 0)
        self.assertEqual(status.state, CLOSED)

    def test_other_services_are_ignored_but_validated(self) -> None:
        records = [RequestRecord("other", 5, 50), RequestRecord("api", 5, 0)]
        status = evaluate_window(budget(), records, 10)
        self.assertEqual(status.requests, 1)
        self.assertEqual(status.state, CLOSED)

    def test_record_after_now_rejected_even_for_other_service(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_window(budget(), [RequestRecord("other", 11, 0)], 10)

    def test_order_of_records_does_not_matter(self) -> None:
        a = [RequestRecord("api", 1, 1), RequestRecord("api", 2, 0), RequestRecord("api", 3, 4)]
        self.assertEqual(
            evaluate_window(budget(), a, 5),
            evaluate_window(budget(), list(reversed(a)), 5),
        )

    def test_accepts_generator_and_tuple(self) -> None:
        recs = (RequestRecord("api", 1, 0),)
        self.assertEqual(evaluate_window(budget(), iter(recs), 5).requests, 1)
        self.assertEqual(evaluate_window(budget(), recs, 5).requests, 1)

    def test_returns_budget_status(self) -> None:
        status = evaluate_window(budget(), [], 4)
        self.assertIsInstance(status, BudgetStatus)
        self.assertEqual(status.service, "api")
        self.assertEqual(status.now, 4.0)

    def test_wrong_argument_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_window("api", [], 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_window(None, [], 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_window(budget(), "not records", 1)
        with self.assertRaises(TypeError):
            evaluate_window(budget(), None, 1)
        with self.assertRaises(TypeError):
            evaluate_window(budget(), 42, 1)
        with self.assertRaises(TypeError):
            evaluate_window(budget(), [("api", 1, 0)], 1)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_window(budget(), [[RequestRecord("api", 1, 0)]], 1)  # type: ignore[list-item]

    def test_bad_now_rejected(self) -> None:
        for value in (True, "10", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    evaluate_window(budget(), [], value)
        for value in (float("nan"), 10**400):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    evaluate_window(budget(), [], value)


class TestRetryBudgetTracker(unittest.TestCase):
    def test_empty_tracker(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.services(), ())
        self.assertEqual(tracker.snapshot(5), ())
        self.assertEqual(tracker.transitions, ())

    def test_opens_and_records_transition(self) -> None:
        tracker = RetryBudgetTracker([budget(max_retry_ratio=0.5, window_seconds=10)])
        self.assertEqual(tracker.record(RequestRecord("api", 1, 0)).state, CLOSED)
        status = tracker.record(RequestRecord("api", 2, 3))
        self.assertEqual(status.state, OPEN)
        self.assertEqual(tracker.state("api"), OPEN)
        self.assertEqual(
            tracker.transitions,
            (CircuitTransition("api", CLOSED, OPEN, 2.0),),
        )

    def test_closes_when_bad_records_age_out(self) -> None:
        tracker = RetryBudgetTracker([budget(max_retry_ratio=0.5, window_seconds=10)])
        tracker.record(RequestRecord("api", 1, 5))
        self.assertEqual(tracker.state("api"), OPEN)
        status = tracker.status("api", 11.5)
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(status.requests, 0)
        self.assertEqual(
            tracker.transitions,
            (
                CircuitTransition("api", CLOSED, OPEN, 1.0),
                CircuitTransition("api", OPEN, CLOSED, 11.5),
            ),
        )

    def test_no_transition_when_state_unchanged(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(RequestRecord("api", 1, 0))
        tracker.record(RequestRecord("api", 2, 0))
        tracker.status("api", 3)
        self.assertEqual(tracker.transitions, ())

    def test_min_requests_respected_by_tracker(self) -> None:
        tracker = RetryBudgetTracker([budget(min_requests=3)])
        tracker.record(RequestRecord("api", 1, 5))
        tracker.record(RequestRecord("api", 2, 5))
        self.assertEqual(tracker.state("api"), CLOSED)
        self.assertEqual(tracker.record(RequestRecord("api", 3, 5)).state, OPEN)

    def test_services_are_independent(self) -> None:
        tracker = RetryBudgetTracker([budget(service="b"), budget(service="a")])
        tracker.record(RequestRecord("a", 1, 9))
        self.assertEqual(tracker.state("a"), OPEN)
        self.assertEqual(tracker.state("b"), CLOSED)

    def test_snapshot_sorted_by_service(self) -> None:
        tracker = RetryBudgetTracker([budget(service="zeta"), budget(service="alpha")])
        tracker.record(RequestRecord("zeta", 1, 0))
        snap = tracker.snapshot(2)
        self.assertEqual([s.service for s in snap], ["alpha", "zeta"])
        self.assertEqual(tracker.services(), ("alpha", "zeta"))

    def test_budget_order_does_not_change_result(self) -> None:
        def run(order: list[str]) -> tuple:
            t = RetryBudgetTracker([budget(service=s) for s in order])
            t.record(RequestRecord("x", 1, 4))
            t.record(RequestRecord("y", 2, 0))
            return t.snapshot(3), t.transitions

        self.assertEqual(run(["x", "y"]), run(["y", "x"]))

    def test_clock_never_moves_backwards(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(RequestRecord("api", 5, 0))
        with self.assertRaises(ValueError):
            tracker.record(RequestRecord("api", 4, 0))
        with self.assertRaises(ValueError):
            tracker.status("api", 4)
        with self.assertRaises(ValueError):
            tracker.snapshot(4)
        # Equal time is allowed.
        tracker.record(RequestRecord("api", 5, 0))

    def test_rejected_record_leaves_state_untouched(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(RequestRecord("api", 5, 0))
        before = tracker.snapshot(5)
        with self.assertRaises(ValueError):
            tracker.record(RequestRecord("api", 1, 9))
        self.assertEqual(tracker.snapshot(5), before)
        self.assertEqual(tracker.transitions, ())

    def test_unknown_service_is_key_error(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(KeyError):
            tracker.record(RequestRecord("nope", 1, 0))
        with self.assertRaises(KeyError):
            tracker.state("nope")
        with self.assertRaises(KeyError):
            tracker.status("nope", 1)

    def test_duplicate_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget(), budget(max_retry_ratio=0.1)])

    def test_bad_budget_collection_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(budget())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker("api")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker([{"service": "api"}])  # type: ignore[list-item]

    def test_bad_record_type_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(TypeError):
            tracker.record(("api", 1, 0))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            tracker.record(None)  # type: ignore[arg-type]

    def test_bad_now_and_service_types_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        with self.assertRaises(TypeError):
            tracker.status("api", True)
        with self.assertRaises(TypeError):
            tracker.status("api", None)
        with self.assertRaises(ValueError):
            tracker.status("api", float("nan"))
        with self.assertRaises(TypeError):
            tracker.status(None, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.status("", 1)
        with self.assertRaises(TypeError):
            tracker.snapshot("1")
        with self.assertRaises(TypeError):
            tracker.state(3)  # type: ignore[arg-type]

    def test_transitions_property_is_a_copy(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(RequestRecord("api", 1, 9))
        snapshot = tracker.transitions
        self.assertIsInstance(snapshot, tuple)
        self.assertEqual(len(snapshot), 1)

    def test_deterministic_replay(self) -> None:
        events = [
            RequestRecord("api", 1, 0),
            RequestRecord("api", 2, 4),
            RequestRecord("db", 3, 0),
            RequestRecord("api", 12, 0),
        ]

        def run() -> tuple:
            t = RetryBudgetTracker([budget(), budget(service="db")])
            for e in events:
                t.record(e)
            return t.transitions, t.snapshot(20)

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
