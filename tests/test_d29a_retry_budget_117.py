import dataclasses
import unittest

from repo_ready.d29a_retry_budget_117 import (
    AttemptRecord,
    CircuitState,
    ErrorBudget,
    RetryBudgetTracker,
    ServiceSnapshot,
    WindowStats,
    advance_circuit,
    compute_window_stats,
)


def rec(service: str = "api", ts: int = 0, retry: bool = False, failed: bool = False) -> AttemptRecord:
    return AttemptRecord(service=service, timestamp_ms=ts, is_retry=retry, failed=failed)


def budget(service: str = "api", **kwargs: object) -> ErrorBudget:
    params: dict[str, object] = {"max_retry_ratio": 0.5, "window_ms": 1000, "min_attempts": 1, "cooldown_ms": 100}
    params.update(kwargs)
    return ErrorBudget(service=service, **params)  # type: ignore[arg-type]


class TestAttemptRecordValidation(unittest.TestCase):
    def test_valid_record_is_frozen(self) -> None:
        r = rec()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.failed = True  # type: ignore[misc]

    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service=1, timestamp_ms=0, is_retry=False, failed=False)  # type: ignore[arg-type]

    def test_service_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            rec(service="   ")

    def test_timestamp_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="api", timestamp_ms=1.0, is_retry=False, failed=False)  # type: ignore[arg-type]

    def test_timestamp_must_not_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="api", timestamp_ms=True, is_retry=False, failed=False)  # type: ignore[arg-type]

    def test_timestamp_must_not_be_negative(self) -> None:
        with self.assertRaises(ValueError):
            rec(ts=-1)

    def test_is_retry_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="api", timestamp_ms=0, is_retry=1, failed=False)  # type: ignore[arg-type]

    def test_failed_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="api", timestamp_ms=0, is_retry=False, failed="no")  # type: ignore[arg-type]


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget(self) -> None:
        b = budget()
        self.assertEqual(b.max_retry_ratio, 0.5)

    def test_integer_ratio_zero_and_one_accepted(self) -> None:
        self.assertEqual(budget(max_retry_ratio=0).max_retry_ratio, 0.0)
        self.assertEqual(budget(max_retry_ratio=1).max_retry_ratio, 1.0)

    def test_ratio_must_be_real_number(self) -> None:
        for value in ("0.5", None, True, [0.5]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    budget(max_retry_ratio=value)

    def test_ratio_must_be_within_unit_interval(self) -> None:
        for value in (-0.01, 1.01, 2, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    budget(max_retry_ratio=value)

    def test_ratio_must_be_finite(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    budget(max_retry_ratio=value)

    def test_huge_int_ratio_raises_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=10**400)

    def test_window_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_ms=0)
        with self.assertRaises(TypeError):
            budget(window_ms=1.5)
        with self.assertRaises(TypeError):
            budget(window_ms=True)

    def test_min_attempts_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_attempts=0)
        with self.assertRaises(TypeError):
            budget(min_attempts="3")

    def test_cooldown_may_be_zero_but_not_negative(self) -> None:
        self.assertEqual(budget(cooldown_ms=0).cooldown_ms, 0)
        with self.assertRaises(ValueError):
            budget(cooldown_ms=-1)
        with self.assertRaises(TypeError):
            budget(cooldown_ms=None)

    def test_service_must_be_non_empty_str(self) -> None:
        with self.assertRaises(TypeError):
            ErrorBudget(service=None, max_retry_ratio=0.5, window_ms=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ErrorBudget(service="", max_retry_ratio=0.5, window_ms=1)


class TestWindowStats(unittest.TestCase):
    def test_empty_window_has_zero_ratio(self) -> None:
        stats = compute_window_stats([], now_ms=0, window_ms=10)
        self.assertEqual(stats, WindowStats(attempts=0, retries=0, failures=0))
        self.assertEqual(stats.retry_ratio, 0.0)

    def test_counts_attempts_retries_and_failures(self) -> None:
        records = [
            rec(ts=10),
            rec(ts=20, retry=True),
            rec(ts=30, retry=True, failed=True),
            rec(ts=40, failed=True),
        ]
        stats = compute_window_stats(records, now_ms=50, window_ms=100)
        self.assertEqual(stats.attempts, 4)
        self.assertEqual(stats.retries, 2)
        self.assertEqual(stats.failures, 2)
        self.assertEqual(stats.retry_ratio, 0.5)

    def test_window_lower_bound_is_exclusive(self) -> None:
        records = [rec(ts=0), rec(ts=1)]
        stats = compute_window_stats(records, now_ms=100, window_ms=100)
        self.assertEqual(stats.attempts, 1)

    def test_upper_bound_is_inclusive(self) -> None:
        stats = compute_window_stats([rec(ts=100)], now_ms=100, window_ms=10)
        self.assertEqual(stats.attempts, 1)

    def test_record_after_now_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_window_stats([rec(ts=101)], now_ms=100, window_ms=10)

    def test_filters_by_service(self) -> None:
        records = [rec("a", ts=1), rec("b", ts=2, retry=True)]
        stats = compute_window_stats(records, now_ms=5, window_ms=10, service="a")
        self.assertEqual(stats.attempts, 1)
        self.assertEqual(stats.retries, 0)

    def test_rejects_non_record_items(self) -> None:
        with self.assertRaises(TypeError):
            compute_window_stats([["api", 1]], now_ms=5, window_ms=10)  # type: ignore[list-item]

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            compute_window_stats([], now_ms=5.0, window_ms=10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_window_stats([], now_ms=5, window_ms=0)
        with self.assertRaises(ValueError):
            compute_window_stats([], now_ms=5, window_ms=10, service="")

    def test_rejects_non_iterable_records(self) -> None:
        with self.assertRaises(TypeError):
            compute_window_stats(None, now_ms=5, window_ms=10)  # type: ignore[arg-type]


class TestAdvanceCircuit(unittest.TestCase):
    def test_closed_stays_closed_below_threshold(self) -> None:
        stats = WindowStats(attempts=4, retries=2, failures=0)
        state, opened = advance_circuit(
            CircuitState.CLOSED, None, stats=stats, budget=budget(), now_ms=10
        )
        self.assertEqual((state, opened), (CircuitState.CLOSED, None))

    def test_ratio_equal_to_budget_does_not_trip(self) -> None:
        stats = WindowStats(attempts=4, retries=2, failures=0)
        state, _ = advance_circuit(
            CircuitState.CLOSED, None, stats=stats, budget=budget(max_retry_ratio=0.5), now_ms=10
        )
        self.assertIs(state, CircuitState.CLOSED)

    def test_ratio_above_budget_opens_circuit(self) -> None:
        stats = WindowStats(attempts=4, retries=3, failures=0)
        state, opened = advance_circuit(
            CircuitState.CLOSED, None, stats=stats, budget=budget(max_retry_ratio=0.5), now_ms=10
        )
        self.assertEqual((state, opened), (CircuitState.OPEN, 10))

    def test_min_attempts_gate_prevents_tripping(self) -> None:
        stats = WindowStats(attempts=2, retries=2, failures=0)
        state, _ = advance_circuit(
            CircuitState.CLOSED, None, stats=stats, budget=budget(min_attempts=3), now_ms=10
        )
        self.assertIs(state, CircuitState.CLOSED)

    def test_open_holds_until_cooldown_elapses(self) -> None:
        stats = WindowStats(attempts=4, retries=0, failures=0)
        b = budget(cooldown_ms=100)
        state, opened = advance_circuit(CircuitState.OPEN, 50, stats=stats, budget=b, now_ms=149)
        self.assertEqual((state, opened), (CircuitState.OPEN, 50))

    def test_open_closes_exactly_at_cooldown_boundary(self) -> None:
        stats = WindowStats(attempts=4, retries=0, failures=0)
        b = budget(cooldown_ms=100)
        state, opened = advance_circuit(CircuitState.OPEN, 50, stats=stats, budget=b, now_ms=150)
        self.assertEqual((state, opened), (CircuitState.CLOSED, None))

    def test_reopens_in_same_step_if_still_over_budget(self) -> None:
        stats = WindowStats(attempts=4, retries=4, failures=0)
        b = budget(cooldown_ms=100)
        state, opened = advance_circuit(CircuitState.OPEN, 50, stats=stats, budget=b, now_ms=150)
        self.assertEqual((state, opened), (CircuitState.OPEN, 150))

    def test_zero_cooldown_recloses_immediately(self) -> None:
        stats = WindowStats(attempts=4, retries=0, failures=0)
        b = budget(cooldown_ms=0)
        state, _ = advance_circuit(CircuitState.OPEN, 50, stats=stats, budget=b, now_ms=50)
        self.assertIs(state, CircuitState.CLOSED)

    def test_open_without_opened_at_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            advance_circuit(CircuitState.OPEN, None, stats=WindowStats(0, 0, 0), budget=budget(), now_ms=1)

    def test_opened_at_after_now_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            advance_circuit(CircuitState.OPEN, 5, stats=WindowStats(0, 0, 0), budget=budget(), now_ms=4)

    def test_rejects_wrong_types(self) -> None:
        stats = WindowStats(0, 0, 0)
        with self.assertRaises(TypeError):
            advance_circuit("closed", None, stats=stats, budget=budget(), now_ms=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            advance_circuit(CircuitState.CLOSED, None, stats=None, budget=budget(), now_ms=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            advance_circuit(CircuitState.CLOSED, None, stats=stats, budget=None, now_ms=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            advance_circuit(CircuitState.CLOSED, None, stats=stats, budget=budget(), now_ms=None)  # type: ignore[arg-type]


class TestTrackerConstruction(unittest.TestCase):
    def test_services_are_sorted(self) -> None:
        tracker = RetryBudgetTracker([budget("zeta"), budget("alpha")])
        self.assertEqual(tracker.services, ("alpha", "zeta"))

    def test_empty_tracker_evaluates_to_empty_tuple(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.evaluate(0), ())

    def test_duplicate_service_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("api"), budget("api")])

    def test_rejects_non_budget_entries(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([("api", 0.5)])  # type: ignore[list-item]

    def test_rejects_non_iterable_budgets(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]


class TestTrackerRecording(unittest.TestCase):
    def test_unknown_service_is_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            tracker.record(rec("other"))

    def test_record_rejects_non_record(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(TypeError):
            tracker.record({"service": "api"})  # type: ignore[arg-type]

    def test_recorded_future_attempt_fails_evaluation_and_keeps_state(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.0)])
        tracker.record(rec(ts=500, retry=True))
        with self.assertRaises(ValueError):
            tracker.evaluate(100)
        # Failed evaluation must not advance the clock; an earlier time still works.
        snapshots = tracker.evaluate(500)
        self.assertIs(snapshots[0].state, CircuitState.OPEN)


class TestTrackerEvaluation(unittest.TestCase):
    def test_snapshot_fields(self) -> None:
        tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.5)])
        tracker.record(rec(ts=10))
        tracker.record(rec(ts=20, retry=True, failed=True))
        (snap,) = tracker.evaluate(30)
        self.assertIsInstance(snap, ServiceSnapshot)
        self.assertEqual(snap.service, "api")
        self.assertEqual(snap.now_ms, 30)
        self.assertEqual(snap.stats, WindowStats(attempts=2, retries=1, failures=1))
        self.assertIs(snap.state, CircuitState.CLOSED)
        self.assertIsNone(snap.opened_at_ms)

    def test_snapshots_are_sorted_by_service(self) -> None:
        tracker = RetryBudgetTracker([budget("b"), budget("a"), budget("c")])
        names = [s.service for s in tracker.evaluate(0)]
        self.assertEqual(names, ["a", "b", "c"])

    def test_services_are_isolated(self) -> None:
        tracker = RetryBudgetTracker([budget("a", max_retry_ratio=0.5), budget("b", max_retry_ratio=0.5)])
        for t in range(4):
            tracker.record(rec("a", ts=t, retry=True))
        tracker.record(rec("b", ts=1))
        snaps = {s.service: s for s in tracker.evaluate(10)}
        self.assertIs(snaps["a"].state, CircuitState.OPEN)
        self.assertIs(snaps["b"].state, CircuitState.CLOSED)

    def test_circuit_opens_then_recovers_after_window_and_cooldown(self) -> None:
        tracker = RetryBudgetTracker([budget("api", window_ms=100, max_retry_ratio=0.5, cooldown_ms=50)])
        tracker.record(rec(ts=10, retry=True))
        tracker.record(rec(ts=20, retry=True))
        opened = tracker.evaluate(30)[0]
        self.assertIs(opened.state, CircuitState.OPEN)
        self.assertEqual(opened.opened_at_ms, 30)

        # Still cooling down; the retry-heavy records are still in the window.
        self.assertIs(tracker.evaluate(79)[0].state, CircuitState.OPEN)

        # Cooldown elapsed, but the window has slid past the retries: closed.
        recovered = tracker.evaluate(120)[0]
        self.assertIs(recovered.state, CircuitState.CLOSED)
        self.assertIsNone(recovered.opened_at_ms)
        self.assertEqual(recovered.stats.attempts, 0)

    def test_old_records_are_pruned_from_window(self) -> None:
        tracker = RetryBudgetTracker([budget("api", window_ms=10, max_retry_ratio=1.0)])
        tracker.record(rec(ts=0, retry=True))
        tracker.record(rec(ts=5))
        snap = tracker.evaluate(10)[0]
        self.assertEqual(snap.stats, WindowStats(attempts=1, retries=0, failures=0))

    def test_identical_sequences_produce_identical_results(self) -> None:
        def run() -> list[tuple[str, CircuitState, int | None]]:
            tracker = RetryBudgetTracker([budget("api", max_retry_ratio=0.4, cooldown_ms=20)])
            out = []
            for t in range(0, 200, 10):
                tracker.record(rec(ts=t, retry=(t % 30 == 0)))
                for s in tracker.evaluate(t):
                    out.append((s.service, s.state, s.opened_at_ms))
            return out

        self.assertEqual(run(), run())

    def test_time_moving_backwards_is_rejected(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        tracker.evaluate(100)
        with self.assertRaises(ValueError):
            tracker.evaluate(99)

    def test_repeated_evaluation_at_same_time_is_allowed(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        tracker.evaluate(100)
        self.assertEqual(len(tracker.evaluate(100)), 1)

    def test_evaluate_rejects_invalid_now(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(TypeError):
            tracker.evaluate(1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            tracker.evaluate(False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.evaluate(-1)

    def test_invalid_now_does_not_advance_clock(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        tracker.evaluate(100)
        with self.assertRaises(TypeError):
            tracker.evaluate("200")  # type: ignore[arg-type]
        self.assertEqual(tracker.evaluate(100)[0].now_ms, 100)


if __name__ == "__main__":
    unittest.main()
