import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_retry_budget_207 import (
    VARIANT,
    RetryBudget,
    RetryBudgetError,
    RetryEvent,
    ServiceReport,
    Transition,
    evaluate_retry_budgets,
)


def budget(service: str = "api", **overrides: object) -> RetryBudget:
    values = {"max_retry_ratio": 0.5, "window_seconds": 10, "cooldown_seconds": 5}
    values.update(overrides)
    return RetryBudget(service, **values)


def ok(timestamp: int, service: str = "api") -> RetryEvent:
    return RetryEvent(service, timestamp, False)


def retry(timestamp: int, service: str = "api") -> RetryEvent:
    return RetryEvent(service, timestamp, True)


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_variant(self) -> None:
        self.assertEqual(VARIANT, "d30a-207")

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], []), [])
        self.assertEqual(
            evaluate_retry_budgets([], [budget()]),
            [ServiceReport("api", "closed", 0, 0, 0.0, 0, ())],
        )

    def test_ratio_at_limit_stays_closed_and_above_opens(self) -> None:
        (at_limit,) = evaluate_retry_budgets([ok(0), retry(1)], [budget()])
        self.assertEqual((at_limit.state, at_limit.retry_ratio), ("closed", 0.5))
        (above,) = evaluate_retry_budgets([ok(0), retry(1), retry(2)], [budget()])
        self.assertEqual(above.state, "open")
        self.assertEqual(above.transitions, (Transition(2, "open", 3, 2),))

    def test_min_requests(self) -> None:
        limits = [budget(min_requests=3)]
        (below,) = evaluate_retry_budgets([retry(0), retry(1)], limits)
        self.assertEqual(below.state, "closed")
        (reached,) = evaluate_retry_budgets([retry(0), retry(1), retry(2)], limits)
        self.assertEqual(reached.state, "open")

    def test_window_boundary(self) -> None:
        limits = [budget(min_requests=2)]
        (inside,) = evaluate_retry_budgets([retry(0), retry(9)], limits)
        self.assertEqual((inside.state, inside.attempts), ("open", 2))
        (expired,) = evaluate_retry_budgets([retry(0), retry(10)], limits)
        self.assertEqual((expired.state, expired.attempts), ("closed", 1))

    def test_cooldown_boundary_and_rejected_attempts(self) -> None:
        (still_open,) = evaluate_retry_budgets([retry(0), ok(4)], [budget()])
        self.assertEqual((still_open.state, still_open.rejected), ("open", 1))
        (closed,) = evaluate_retry_budgets([retry(0), ok(4), ok(5)], [budget()])
        self.assertEqual((closed.state, closed.attempts, closed.retries), ("closed", 1, 0))
        self.assertEqual(
            closed.transitions, (Transition(0, "open", 1, 1), Transition(5, "closed", 0, 0))
        )

    def test_reopens_after_closing(self) -> None:
        (report,) = evaluate_retry_budgets([retry(0), retry(7)], [budget()])
        self.assertEqual([t.state for t in report.transitions], ["open", "closed", "open"])

    def test_now_closes_circuit_and_expires_window(self) -> None:
        (closed,) = evaluate_retry_budgets([retry(0)], [budget()], now=5)
        self.assertEqual((closed.state, closed.attempts), ("closed", 0))
        (expired,) = evaluate_retry_budgets([ok(0)], [budget()], now=10)
        self.assertEqual(expired.attempts, 0)

    def test_deterministic_ordering(self) -> None:
        events = [retry(1), ok(1), ok(0, "db"), retry(3)]
        limits = [budget("db"), budget()]
        forward = evaluate_retry_budgets(events, limits)
        backward = evaluate_retry_budgets(events[::-1], limits[::-1])
        self.assertEqual(forward, backward)
        self.assertEqual([r.service for r in forward], ["api", "db"])

    def test_same_timestamp_is_one_batch(self) -> None:
        (report,) = evaluate_retry_budgets([retry(0), ok(0)], [budget()])
        self.assertEqual((report.state, report.attempts), ("closed", 2))

    def test_accepts_mappings_and_generators(self) -> None:
        records = ({"service": "api", "timestamp": t, "is_retry": False} for t in (1, 0))
        (report,) = evaluate_retry_budgets(records, iter([budget()]))
        self.assertEqual(report.attempts, 2)

    def test_malformed_records(self) -> None:
        good = {"service": "api", "timestamp": 0, "is_retry": False}
        for bad in (
            None,
            "api",
            {},
            {"service": "api", "timestamp": 0},
            {**good, "extra": 1},
            {**good, "service": ""},
            {**good, "service": " api"},
            {**good, "timestamp": -1},
            {**good, "timestamp": 0.5},
            {**good, "timestamp": True},
            {**good, "is_retry": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(RetryBudgetError):
                evaluate_retry_budgets([bad], [budget()])

    def test_invalid_budgets(self) -> None:
        for overrides in (
            {"max_retry_ratio": -0.001},
            {"max_retry_ratio": 1.001},
            {"max_retry_ratio": float("nan")},
            {"max_retry_ratio": "0.5"},
            {"window_seconds": 0},
            {"cooldown_seconds": 0},
            {"min_requests": 0},
            {"min_requests": 1.5},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(RetryBudgetError):
                budget(**overrides)

    def test_invalid_arguments(self) -> None:
        for events, limits, now in (
            ([], [budget(), budget()], None),
            ([], [{"service": "api"}], None),
            ([ok(0, "db")], [budget()], None),
            ([ok(5)], [budget()], 4),
            ([], [], -1),
        ):
            with self.subTest(events=events, limits=limits, now=now):
                with self.assertRaises(RetryBudgetError):
                    evaluate_retry_budgets(events, limits, now=now)

    def test_dataclasses_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            budget().service = "db"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
