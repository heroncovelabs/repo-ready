import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_retry_budget_247 import (
    CircuitTransition,
    RequestEvent,
    RetryBudgetReport,
    ServiceBudget,
    ServiceStatus,
    evaluate_retry_budgets,
    parse_request_event,
)


def rec(service: str, timestamp: int, retry: bool = False) -> dict[str, object]:
    return {"service": service, "timestamp": timestamp, "retry": retry}


def states(report: RetryBudgetReport) -> list[tuple[str, int, str]]:
    return [(t.service, t.timestamp, t.state) for t in report.transitions]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(
            evaluate_retry_budgets([], [], window_s=60),
            RetryBudgetReport(transitions=(), statuses=()),
        )
        report = evaluate_retry_budgets([], [ServiceBudget("api", 0.5)], window_s=60)
        self.assertEqual(report, RetryBudgetReport(transitions=(), statuses=()))

    def test_opens_and_closes_as_window_slides(self) -> None:
        records = [
            rec("api", 0),
            rec("api", 1, retry=True),
            rec("api", 2, retry=True),
            rec("api", 11),
            rec("api", 12),
        ]
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.5)], window_s=10)
        self.assertEqual(
            report.transitions,
            (
                CircuitTransition("api", 2, "open", requests=3, retries=2, retry_ratio=2 / 3),
                CircuitTransition("api", 11, "closed", requests=2, retries=1, retry_ratio=0.5),
            ),
        )
        self.assertEqual(
            report.statuses,
            (ServiceStatus("api", requests=2, retries=0, retry_ratio=0.0, circuit_open=False),),
        )

    def test_window_boundary_is_exclusive_of_oldest_edge(self) -> None:
        budget = [ServiceBudget("api", 0.0)]
        # The retry at 0 is still in the window at 9 but has expired at 10.
        at_9 = evaluate_retry_budgets([rec("api", 0, True), rec("api", 9)], budget, window_s=10)
        self.assertEqual(at_9.statuses[0].requests, 2)
        self.assertTrue(at_9.statuses[0].circuit_open)
        at_10 = evaluate_retry_budgets([rec("api", 0, True), rec("api", 10)], budget, window_s=10)
        self.assertEqual(at_10.statuses[0].requests, 1)
        self.assertEqual(states(at_10), [("api", 0, "open"), ("api", 10, "closed")])

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        records = [rec("api", 0, retry=i < 3) for i in range(30)]
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.1)], window_s=5)
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.statuses[0].retries, 3)
        records.append(rec("api", 0, retry=True))
        report = evaluate_retry_budgets(records, [ServiceBudget("api", 0.1)], window_s=5)
        self.assertEqual(states(report), [("api", 0, "open")])

    def test_min_requests_gates_the_budget(self) -> None:
        budget = [ServiceBudget("api", 0.2, min_requests=3)]
        records = [rec("api", 0, True), rec("api", 1, True)]
        self.assertEqual(evaluate_retry_budgets(records, budget, window_s=60).transitions, ())
        records.append(rec("api", 2))
        report = evaluate_retry_budgets(records, budget, window_s=60)
        self.assertEqual(states(report), [("api", 2, "open")])

    def test_ratio_bounds(self) -> None:
        records = [rec("api", 0, True)] * 5
        never = evaluate_retry_budgets(records, [ServiceBudget("api", 1)], window_s=1)
        self.assertEqual(never.transitions, ())
        self.assertEqual(never.statuses[0].retry_ratio, 1.0)
        any_retry = evaluate_retry_budgets(
            [rec("api", 0), rec("api", 0, True)], [ServiceBudget("api", 0)], window_s=1
        )
        self.assertEqual(states(any_retry), [("api", 0, "open")])

    def test_services_tracked_independently_in_name_order(self) -> None:
        budgets = [ServiceBudget("web", 0.0), ServiceBudget("db", 0.0), ServiceBudget("idle", 0.5)]
        records = [rec("web", 5, True), rec("db", 5, True), rec("web", 7)]
        report = evaluate_retry_budgets(records, budgets, window_s=100)
        self.assertEqual(states(report), [("db", 5, "open"), ("web", 5, "open")])
        self.assertEqual([s.service for s in report.statuses], ["db", "web"])
        self.assertEqual(report.statuses[1].requests, 2)

    def test_closed_service_only_reevaluated_when_seen(self) -> None:
        budgets = [ServiceBudget("a", 0.0), ServiceBudget("b", 0.0)]
        records = [rec("a", 0, True), rec("b", 50)]
        report = evaluate_retry_budgets(records, budgets, window_s=10)
        self.assertEqual(states(report), [("a", 0, "open")])
        self.assertTrue(report.statuses[0].circuit_open)

    def test_order_independent_of_input_order(self) -> None:
        records = [
            rec("api", 3, True),
            rec("api", 0),
            rec("db", 3),
            rec("api", 3),
            rec("db", 1, True),
            rec("api", 1, True),
        ]
        budgets = [ServiceBudget("api", 0.5), ServiceBudget("db", 0.5)]
        forward = evaluate_retry_budgets(records, budgets, window_s=3)
        backward = evaluate_retry_budgets(records[::-1], list(reversed(budgets)), window_s=3)
        self.assertEqual(forward, backward)
        self.assertEqual(states(forward), [("db", 1, "open"), ("api", 3, "open"), ("db", 3, "closed")])

    def test_accepts_events_and_generators(self) -> None:
        events = (RequestEvent("api", t, t % 2 == 1) for t in range(4))
        report = evaluate_retry_budgets(events, iter([ServiceBudget("api", 0.4)]), window_s=2)
        self.assertEqual(states(report), [("api", 1, "open")])
        self.assertEqual(report.statuses[0].requests, 2)

    def test_invalid_window_raises(self) -> None:
        for bad in (0, -1, 1.5, True, "60", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_retry_budgets([], [], window_s=bad)  # type: ignore[arg-type]

    def test_window_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [], 60)  # type: ignore[misc]

    def test_unknown_service_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no budget"):
            evaluate_retry_budgets([rec("other", 0)], [ServiceBudget("api", 0.5)], window_s=1)

    def test_duplicate_or_malformed_budget_raises(self) -> None:
        for budgets in (
            [ServiceBudget("api", 0.5), ServiceBudget("api", 0.1)],
            [{"service": "api", "max_retry_ratio": 0.5}],
            [None],
        ):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                evaluate_retry_budgets([], budgets, window_s=1)  # type: ignore[arg-type]

    def test_malformed_record_raises(self) -> None:
        budgets = [ServiceBudget("api", 0.5)]
        for record in (
            None,
            ["api", 0, False],
            {"service": "api", "timestamp": 0},
            {"service": "api", "timestamp": 0, "retry": False, "extra": 1},
            rec("api", -1),
            rec("api", 1.0),  # type: ignore[arg-type]
            rec("api", True),  # type: ignore[arg-type]
            {"service": "api", "timestamp": "0", "retry": False},
            {"service": "api", "timestamp": 0, "retry": 1},
            {"service": "api", "timestamp": 0, "retry": "false"},
            rec("", 0),
            rec(" api", 0),
            rec("api\n", 0),
            {"service": 7, "timestamp": 0, "retry": False},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                evaluate_retry_budgets([record], budgets, window_s=1)  # type: ignore[list-item]


class TestParseRequestEvent(unittest.TestCase):
    def test_parses_mapping_and_passes_events_through(self) -> None:
        self.assertEqual(parse_request_event(rec("svc.v2:eu", 42, True)), RequestEvent("svc.v2:eu", 42, True))
        event = RequestEvent("api", 0, False)
        self.assertIs(parse_request_event(event), event)

    def test_missing_keys_listed(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing retry, timestamp"):
            parse_request_event({"service": "api"})


class TestServiceBudget(unittest.TestCase):
    def test_defaults_and_exact_comparison(self) -> None:
        budget = ServiceBudget("api", 0.1)
        self.assertEqual(budget.min_requests, 1)
        self.assertFalse(budget.is_exceeded(30, 3))
        self.assertTrue(budget.is_exceeded(30, 4))
        self.assertFalse(budget.is_exceeded(0, 0))

    def test_invalid_budget_raises(self) -> None:
        for kwargs in (
            {"service": "", "max_retry_ratio": 0.5},
            {"service": "api", "max_retry_ratio": -0.01},
            {"service": "api", "max_retry_ratio": 1.01},
            {"service": "api", "max_retry_ratio": float("nan")},
            {"service": "api", "max_retry_ratio": float("inf")},
            {"service": "api", "max_retry_ratio": True},
            {"service": "api", "max_retry_ratio": "0.5"},
            {"service": "api", "max_retry_ratio": 0.5, "min_requests": 0},
            {"service": "api", "max_retry_ratio": 0.5, "min_requests": 2.0},
            {"service": "api", "max_retry_ratio": 0.5, "min_requests": False},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ServiceBudget(**kwargs)  # type: ignore[arg-type]

    def test_dataclasses_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            ServiceBudget("api", 0.5).min_requests = 2  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            RequestEvent("api", 0, False).retry = True  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
