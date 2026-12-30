import unittest

from repo_ready.d30a_retry_budget_237 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    CircuitTransition,
    RetryBudgetError,
    RetryEvent,
    ServiceBudget,
    WindowStatus,
    evaluate,
    parse_event,
    window_status,
)


def ev(service: str, timestamp: int, is_retry: bool = False) -> RetryEvent:
    return RetryEvent(service, timestamp, is_retry)


class TestRetryEvent(unittest.TestCase):
    def test_valid_event(self) -> None:
        event = ev("api.v1_x-2", 0, True)
        self.assertEqual((event.service, event.timestamp, event.is_retry), ("api.v1_x-2", 0, True))

    def test_rejects_invalid_service(self) -> None:
        for service in ("", " api", "api ", "api\n", "-api", ".api", "a/b", "a" * 65, None, 7):
            with self.subTest(service=service):
                with self.assertRaises(RetryBudgetError):
                    RetryEvent(service, 0, False)

    def test_accepts_service_at_max_length(self) -> None:
        self.assertEqual(ev("a" * 64, 0).service, "a" * 64)

    def test_rejects_invalid_timestamp(self) -> None:
        for timestamp in (-1, 1.0, True, "1", None):
            with self.subTest(timestamp=timestamp):
                with self.assertRaises(RetryBudgetError):
                    RetryEvent("api", timestamp, False)

    def test_rejects_non_bool_retry(self) -> None:
        for is_retry in (0, 1, "true", None):
            with self.subTest(is_retry=is_retry):
                with self.assertRaises(RetryBudgetError):
                    RetryEvent("api", 0, is_retry)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            RetryEvent("", 0, False)


class TestServiceBudget(unittest.TestCase):
    def test_boundaries_accepted(self) -> None:
        self.assertEqual(ServiceBudget("api", 0).max_retry_ratio, 0)
        self.assertEqual(ServiceBudget("api", 0.999, 1).min_requests, 1)

    def test_rejects_invalid_ratio(self) -> None:
        for ratio in (-0.1, 1, 1.0, 1.5, float("nan"), float("inf"), True, "0.5", None):
            with self.subTest(ratio=ratio):
                with self.assertRaises(RetryBudgetError):
                    ServiceBudget("api", ratio)

    def test_rejects_invalid_min_requests(self) -> None:
        for minimum in (0, -1, 2.0, False, "3"):
            with self.subTest(minimum=minimum):
                with self.assertRaises(RetryBudgetError):
                    ServiceBudget("api", 0.5, minimum)

    def test_rejects_invalid_service(self) -> None:
        with self.assertRaises(RetryBudgetError):
            ServiceBudget("bad name", 0.5)


class TestParseEvent(unittest.TestCase):
    def test_parses_record(self) -> None:
        record = {"service": "api", "timestamp": 5, "retry": True}
        self.assertEqual(parse_event(record), ev("api", 5, True))

    def test_rejects_missing_or_extra_keys(self) -> None:
        for record in (
            {},
            {"service": "api", "timestamp": 5},
            {"service": "api", "timestamp": 5, "retry": False, "extra": 1},
            {"service": "api", "timestamp": 5, 1: False},
        ):
            with self.subTest(record=record):
                with self.assertRaises(RetryBudgetError):
                    parse_event(record)

    def test_rejects_non_mapping(self) -> None:
        for record in (None, [("service", "api")], "api"):
            with self.subTest(record=record):
                with self.assertRaises(RetryBudgetError):
                    parse_event(record)

    def test_rejects_malformed_values(self) -> None:
        for record in (
            {"service": "", "timestamp": 5, "retry": False},
            {"service": "api", "timestamp": "5", "retry": False},
            {"service": "api", "timestamp": 5, "retry": "no"},
        ):
            with self.subTest(record=record):
                with self.assertRaises(RetryBudgetError):
                    parse_event(record)


class TestEvaluate(unittest.TestCase):
    def test_empty_events(self) -> None:
        self.assertEqual(evaluate([], [ServiceBudget("api", 0.5)], 10), ())
        self.assertEqual(evaluate([], [], 10), ())

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        budgets = [ServiceBudget("api", 0.5, 2)]
        events = [ev("api", 0), ev("api", 1, True), ev("api", 2, True)]
        self.assertEqual(
            evaluate(events, budgets, 10),
            (CircuitTransition("api", 2, CIRCUIT_OPEN, 3, 2),),
        )

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        budgets = [ServiceBudget("api", 0.5, 2)]
        events = [ev("api", 0), ev("api", 1, True)]
        self.assertEqual(evaluate(events, budgets, 10), ())

    def test_min_requests_gates_opening(self) -> None:
        budgets = [ServiceBudget("api", 0.0, 3)]
        events = [ev("api", 0, True), ev("api", 1, True)]
        self.assertEqual(evaluate(events, budgets, 10), ())
        events.append(ev("api", 2))
        self.assertEqual(
            evaluate(events, budgets, 10),
            (CircuitTransition("api", 2, CIRCUIT_OPEN, 3, 2),),
        )

    def test_closes_when_ratio_recovers(self) -> None:
        budgets = [ServiceBudget("api", 0.5)]
        events = [ev("api", 0, True), ev("api", 1), ev("api", 2)]
        transitions = evaluate(events, budgets, 10)
        self.assertEqual(
            transitions,
            (
                CircuitTransition("api", 0, CIRCUIT_OPEN, 1, 1),
                CircuitTransition("api", 1, CIRCUIT_CLOSED, 2, 1),
            ),
        )
        self.assertEqual(transitions[0].retry_ratio, 1.0)
        self.assertEqual(transitions[1].retry_ratio, 0.5)

    def test_window_boundary_is_exclusive_at_start(self) -> None:
        budgets = [ServiceBudget("api", 0.5)]
        # At t=10 with window 10 the retry at t=0 has left the window.
        events = [ev("api", 0, True), ev("api", 10)]
        self.assertEqual(
            evaluate(events, budgets, 10),
            (
                CircuitTransition("api", 0, CIRCUIT_OPEN, 1, 1),
                CircuitTransition("api", 10, CIRCUIT_CLOSED, 1, 0),
            ),
        )
        # At t=9 it is still inside the window and counts towards the ratio.
        events = [ev("api", 0, True), ev("api", 9, True), ev("api", 9)]
        self.assertEqual(
            evaluate(events, budgets, 10)[-1],
            CircuitTransition("api", 9, CIRCUIT_OPEN, 3, 2),
        )

    def test_window_of_one_second(self) -> None:
        budgets = [ServiceBudget("api", 0.5, 2)]
        events = [ev("api", 0, True), ev("api", 1, True), ev("api", 2, True)]
        self.assertEqual(evaluate(events, budgets, 1), ())

    def test_services_are_independent(self) -> None:
        budgets = [ServiceBudget("db", 0.0), ServiceBudget("api", 0.5)]
        events = [ev("api", 0), ev("db", 1, True), ev("api", 2)]
        self.assertEqual(
            evaluate(events, budgets, 10),
            (CircuitTransition("db", 1, CIRCUIT_OPEN, 1, 1),),
        )

    def test_order_independent(self) -> None:
        budgets = [ServiceBudget("api", 0.3, 2), ServiceBudget("db", 0.0, 2)]
        events = [
            ev("api", 0),
            ev("db", 0, True),
            ev("api", 3, True),
            ev("db", 3),
            ev("api", 3),
            ev("api", 5, True),
            ev("db", 20),
        ]
        expected = evaluate(events, budgets, 10)
        self.assertEqual(evaluate(list(reversed(events)), budgets, 10), expected)
        self.assertEqual(evaluate(events[3:] + events[:3], list(reversed(budgets)), 10), expected)
        self.assertEqual(
            expected,
            (
                CircuitTransition("api", 3, CIRCUIT_OPEN, 3, 1),
                CircuitTransition("db", 3, CIRCUIT_OPEN, 2, 1),
                CircuitTransition("db", 20, CIRCUIT_CLOSED, 1, 0),
            ),
        )

    def test_same_timestamp_ties_put_successes_first(self) -> None:
        budgets = [ServiceBudget("api", 0.5)]
        events = [ev("api", 0, True), ev("api", 0)]
        self.assertEqual(evaluate(events, budgets, 10), ())

    def test_accepts_generators(self) -> None:
        budgets = (budget for budget in [ServiceBudget("api", 0.0)])
        events = (event for event in [ev("api", 0, True)])
        self.assertEqual(len(evaluate(events, budgets, 5)), 1)

    def test_rejects_invalid_window(self) -> None:
        for window in (0, -1, 1.5, True, "10", None):
            with self.subTest(window=window):
                with self.assertRaises(RetryBudgetError):
                    evaluate([], [], window)

    def test_rejects_unbudgeted_service(self) -> None:
        with self.assertRaises(RetryBudgetError):
            evaluate([ev("db", 0)], [ServiceBudget("api", 0.5)], 10)

    def test_rejects_duplicate_budget(self) -> None:
        budgets = [ServiceBudget("api", 0.5), ServiceBudget("api", 0.2)]
        with self.assertRaises(RetryBudgetError):
            evaluate([], budgets, 10)

    def test_rejects_malformed_items(self) -> None:
        with self.assertRaises(RetryBudgetError):
            evaluate(
                [{"service": "api", "timestamp": 0, "retry": False}],
                [ServiceBudget("api", 0.5)],
                10,
            )
        with self.assertRaises(RetryBudgetError):
            evaluate([], [("api", 0.5)], 10)


class TestWindowStatus(unittest.TestCase):
    def test_empty_events_report_every_budget_sorted(self) -> None:
        budgets = [ServiceBudget("db", 0.5), ServiceBudget("api", 0.5)]
        self.assertEqual(
            window_status([], budgets, 10, 0),
            (WindowStatus("api", 0, 0, False), WindowStatus("db", 0, 0, False)),
        )
        self.assertEqual(WindowStatus("api", 0, 0, False).retry_ratio, 0.0)

    def test_counts_only_current_window(self) -> None:
        budgets = [ServiceBudget("api", 0.5, 2)]
        events = [ev("api", 0, True), ev("api", 5, True), ev("api", 6, True), ev("api", 30)]
        status = window_status(events, budgets, 10, 12)
        self.assertEqual(status, (WindowStatus("api", 2, 2, True),))
        self.assertEqual(status[0].retry_ratio, 1.0)

    def test_ignores_future_events(self) -> None:
        budgets = [ServiceBudget("api", 0.0)]
        events = [ev("api", 0), ev("api", 4, True)]
        self.assertEqual(window_status(events, budgets, 10, 3), (WindowStatus("api", 1, 0, False),))
        self.assertEqual(window_status(events, budgets, 10, 4), (WindowStatus("api", 2, 1, True),))

    def test_rejects_invalid_now(self) -> None:
        for now in (-1, 1.0, False, "3", None):
            with self.subTest(now=now):
                with self.assertRaises(RetryBudgetError):
                    window_status([], [], 10, now)

    def test_rejects_invalid_window(self) -> None:
        with self.assertRaises(RetryBudgetError):
            window_status([], [], 0, 0)


if __name__ == "__main__":
    unittest.main()
