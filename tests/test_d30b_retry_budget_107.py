import dataclasses
import unittest

from repo_ready.d30b_retry_budget_107 import (
    CircuitTransition,
    RetryEvent,
    ServiceBudget,
    ServiceRetryStatus,
    evaluate_retry_budgets,
)


def budget(**overrides: object) -> ServiceBudget:
    values: dict[str, object] = {
        "service": "api",
        "max_retry_ratio": 0.5,
        "window_seconds": 10,
        "min_requests": 2,
        "open_seconds": 5,
    }
    values.update(overrides)
    return ServiceBudget(**values)  # type: ignore[arg-type]


def ev(service: str, timestamp: int, is_retry: bool = False) -> RetryEvent:
    return RetryEvent(service, timestamp, is_retry)


class TestHappyPath(unittest.TestCase):
    def test_no_events_yields_closed_zero_status(self) -> None:
        result = evaluate_retry_budgets([], [budget()], now=100)
        self.assertEqual(
            result,
            (
                ServiceRetryStatus(
                    service="api",
                    state="closed",
                    requests_in_window=0,
                    retries_in_window=0,
                    retry_ratio=0.0,
                    open_until=None,
                    transitions=(),
                ),
            ),
        )

    def test_ratio_within_budget_stays_closed(self) -> None:
        events = [ev("api", 1), ev("api", 2, True)]
        (status,) = evaluate_retry_budgets(events, [budget()], now=3)
        self.assertEqual(status.state, "closed")
        self.assertEqual(status.requests_in_window, 2)
        self.assertEqual(status.retries_in_window, 1)
        self.assertEqual(status.retry_ratio, 0.5)
        self.assertEqual(status.transitions, ())

    def test_breach_opens_circuit_and_cooldown_closes_it(self) -> None:
        events = [ev("api", 1), ev("api", 2, True), ev("api", 3, True)]
        (status,) = evaluate_retry_budgets(events, [budget()], now=4)
        self.assertEqual(
            status.transitions,
            (CircuitTransition("api", 3, "closed", "open"),),
        )
        self.assertEqual(status.state, "open")
        self.assertEqual(status.open_until, 8)

        (after,) = evaluate_retry_budgets(events, [budget(window_seconds=2)], now=8)
        self.assertEqual(
            after.transitions,
            (
                CircuitTransition("api", 3, "closed", "open"),
                CircuitTransition("api", 8, "open", "closed"),
            ),
        )
        self.assertEqual(after.state, "closed")
        self.assertIsNone(after.open_until)

    def test_circuit_reopens_when_window_still_breaches_after_cooldown(self) -> None:
        events = [ev("api", 1), ev("api", 2, True), ev("api", 3, True)]
        (status,) = evaluate_retry_budgets(events, [budget()], now=8)
        self.assertEqual(
            status.transitions,
            (
                CircuitTransition("api", 3, "closed", "open"),
                CircuitTransition("api", 8, "open", "closed"),
                CircuitTransition("api", 8, "closed", "open"),
            ),
        )
        self.assertEqual(status.state, "open")
        self.assertEqual(status.open_until, 13)

    def test_window_slides_so_old_retries_stop_counting(self) -> None:
        events = [ev("api", 0, True), ev("api", 1), ev("api", 20), ev("api", 21)]
        (status,) = evaluate_retry_budgets(events, [budget()], now=21)
        self.assertEqual(status.requests_in_window, 2)
        self.assertEqual(status.retries_in_window, 0)
        self.assertEqual(status.state, "closed")
        self.assertEqual(status.transitions, ())

    def test_events_during_open_circuit_are_counted_but_do_not_reopen(self) -> None:
        events = [ev("api", 1, True), ev("api", 2, True), ev("api", 3, True)]
        (status,) = evaluate_retry_budgets(events, [budget(open_seconds=10)], now=4)
        self.assertEqual(len(status.transitions), 1)
        self.assertEqual(status.state, "open")
        self.assertEqual(status.requests_in_window, 3)

    def test_results_sorted_by_service_name(self) -> None:
        budgets = [budget(service="zeta"), budget(service="alpha")]
        result = evaluate_retry_budgets([], budgets, now=0)
        self.assertEqual([s.service for s in result], ["alpha", "zeta"])

    def test_event_order_does_not_change_result(self) -> None:
        events = [ev("api", 3, True), ev("api", 1), ev("api", 2, True)]
        reordered = list(reversed(events))
        self.assertEqual(
            evaluate_retry_budgets(events, [budget()], now=5),
            evaluate_retry_budgets(reordered, [budget()], now=5),
        )

    def test_list_and_tuple_inputs_are_accepted(self) -> None:
        events = (ev("api", 1), ev("api", 2))
        self.assertEqual(
            evaluate_retry_budgets(events, (budget(),), now=2),
            evaluate_retry_budgets(list(events), [budget()], now=2),
        )


class TestBoundaries(unittest.TestCase):
    def test_ratio_equal_to_budget_does_not_breach(self) -> None:
        events = [ev("api", 1), ev("api", 2, True)]
        (status,) = evaluate_retry_budgets(events, [budget(max_retry_ratio=0.5)], now=2)
        self.assertEqual(status.state, "closed")

    def test_ratio_just_above_budget_breaches(self) -> None:
        events = [ev("api", 1), ev("api", 2, True), ev("api", 3, True)]
        (status,) = evaluate_retry_budgets(events, [budget(max_retry_ratio=0.66)], now=3)
        self.assertEqual(status.state, "open")

    def test_min_requests_gates_enforcement(self) -> None:
        events = [ev("api", 1, True)]
        (status,) = evaluate_retry_budgets(events, [budget(min_requests=2)], now=1)
        self.assertEqual(status.state, "closed")
        (status,) = evaluate_retry_budgets(events, [budget(min_requests=1)], now=1)
        self.assertEqual(status.state, "open")

    def test_window_boundary_is_exclusive_at_start(self) -> None:
        events = [ev("api", 0, True), ev("api", 10)]
        (status,) = evaluate_retry_budgets(events, [budget(window_seconds=10)], now=10)
        self.assertEqual(status.requests_in_window, 1)
        self.assertEqual(status.retries_in_window, 0)

    def test_zero_cooldown_records_open_then_close_at_same_instant(self) -> None:
        events = [ev("api", 1), ev("api", 2, True), ev("api", 3, True)]
        (status,) = evaluate_retry_budgets(events, [budget(open_seconds=0)], now=3)
        self.assertEqual(
            status.transitions,
            (
                CircuitTransition("api", 3, "closed", "open"),
                CircuitTransition("api", 3, "open", "closed"),
            ),
        )
        self.assertEqual(status.state, "closed")
        self.assertIsNone(status.open_until)

    def test_zero_budget_breaches_on_any_retry(self) -> None:
        events = [ev("api", 1), ev("api", 2, True)]
        (status,) = evaluate_retry_budgets(events, [budget(max_retry_ratio=0)], now=2)
        self.assertEqual(status.state, "open")

    def test_full_budget_never_breaches(self) -> None:
        events = [ev("api", t, True) for t in range(1, 6)]
        (status,) = evaluate_retry_budgets(events, [budget(max_retry_ratio=1)], now=5)
        self.assertEqual(status.state, "closed")

    def test_int_ratio_is_accepted_and_stored_as_float(self) -> None:
        b = budget(max_retry_ratio=1)
        self.assertIsInstance(b.max_retry_ratio, float)

    def test_timestamp_zero_and_now_zero_are_valid(self) -> None:
        (status,) = evaluate_retry_budgets([ev("api", 0)], [budget()], now=0)
        self.assertEqual(status.requests_in_window, 1)

    def test_huge_int_timestamp_is_not_converted(self) -> None:
        big = 10**30
        (status,) = evaluate_retry_budgets([ev("api", big)], [budget()], now=big)
        self.assertEqual(status.requests_in_window, 1)

    def test_huge_int_ratio_is_rejected_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=10**400)


class TestDataclasses(unittest.TestCase):
    def test_records_are_frozen(self) -> None:
        event = ev("api", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.timestamp = 2  # type: ignore[misc]

    def test_budget_is_frozen(self) -> None:
        b = budget()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            b.window_seconds = 3  # type: ignore[misc]


class TestEventValidation(unittest.TestCase):
    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            RetryEvent(["api"], 1, False)  # type: ignore[arg-type]

    def test_service_must_be_non_empty_and_trimmed(self) -> None:
        for bad in ("", " api", "api\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryEvent(bad, 1, False)

    def test_timestamp_must_be_int(self) -> None:
        for bad in (1.0, "1", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                RetryEvent("api", bad, False)  # type: ignore[arg-type]

    def test_timestamp_must_be_non_negative(self) -> None:
        with self.assertRaises(ValueError):
            RetryEvent("api", -1, False)

    def test_is_retry_must_be_bool(self) -> None:
        for bad in (1, 0, "yes", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                RetryEvent("api", 1, bad)  # type: ignore[arg-type]


class TestBudgetValidation(unittest.TestCase):
    def test_service_validated(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=None)
        with self.assertRaises(ValueError):
            budget(service="")

    def test_ratio_must_be_real_number(self) -> None:
        for bad in ("0.5", None, True, [0.5]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                budget(max_retry_ratio=bad)

    def test_ratio_must_be_finite_and_in_range(self) -> None:
        for bad in (float("nan"), float("inf"), -0.1, 1.1, -1, 2):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                budget(max_retry_ratio=bad)

    def test_window_must_be_positive_int(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                budget(window_seconds=bad)
        for bad in (1.5, "10", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                budget(window_seconds=bad)

    def test_min_requests_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)
        with self.assertRaises(TypeError):
            budget(min_requests=2.0)

    def test_open_seconds_must_be_non_negative_int(self) -> None:
        with self.assertRaises(ValueError):
            budget(open_seconds=-1)
        with self.assertRaises(TypeError):
            budget(open_seconds=None)


class TestEvaluateValidation(unittest.TestCase):
    def test_events_must_be_list_or_tuple(self) -> None:
        for bad in (None, "abc", {}, ev("api", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluate_retry_budgets(bad, [budget()], now=1)  # type: ignore[arg-type]

    def test_budgets_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], None, now=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], "api", now=1)  # type: ignore[arg-type]

    def test_budget_records_must_be_service_budget(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [{"service": "api"}], now=1)  # type: ignore[list-item]

    def test_event_records_must_be_retry_event(self) -> None:
        for bad in ([["api", 1, False]], [("api", 1, False)], [None]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluate_retry_budgets(bad, [budget()], now=1)  # type: ignore[arg-type]

    def test_now_must_be_non_negative_int(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [budget()], now=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [budget()], now=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [budget()], now=-1)

    def test_duplicate_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [budget(), budget(max_retry_ratio=0.1)], now=1)

    def test_event_without_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([ev("db", 1)], [budget()], now=1)

    def test_event_after_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([ev("api", 5)], [budget()], now=4)

    def test_event_at_now_accepted(self) -> None:
        (status,) = evaluate_retry_budgets([ev("api", 4)], [budget()], now=4)
        self.assertEqual(status.requests_in_window, 1)


if __name__ == "__main__":
    unittest.main()
