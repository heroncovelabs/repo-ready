import dataclasses
import unittest

from repo_ready.d30a_retry_budget_007 import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    STATES,
    CircuitSnapshot,
    CircuitTransition,
    ReplayResult,
    RetryAttempt,
    ServiceBudget,
    replay_retry_budgets,
)


def budget(
    service: str = "api",
    max_retry_ratio: float = 0.5,
    window_seconds: float = 10.0,
    min_requests: int = 1,
    cooldown_seconds: float = 5.0,
) -> ServiceBudget:
    return ServiceBudget(
        service=service,
        max_retry_ratio=max_retry_ratio,
        window_seconds=window_seconds,
        min_requests=min_requests,
        cooldown_seconds=cooldown_seconds,
    )


def attempt(t: float, retry: bool = False, service: str = "api") -> RetryAttempt:
    return RetryAttempt(service=service, timestamp=t, retry=retry)


def states(result: ReplayResult) -> list[tuple[str, str]]:
    return [(tr.from_state, tr.to_state) for tr in result.transitions]


class TestConstants(unittest.TestCase):
    def test_states_in_lifecycle_order(self) -> None:
        self.assertEqual(STATES, ("closed", "open", "half_open"))
        self.assertEqual((CLOSED, OPEN, HALF_OPEN), STATES)


class TestServiceBudgetValidation(unittest.TestCase):
    def test_valid_budget_is_kept(self) -> None:
        b = budget(max_retry_ratio=0, window_seconds=1, min_requests=1, cooldown_seconds=0)
        self.assertEqual(b.max_retry_ratio, 0.0)
        self.assertEqual(b.window_seconds, 1.0)
        self.assertEqual(b.cooldown_seconds, 0.0)

    def test_ratio_upper_bound_is_inclusive(self) -> None:
        self.assertEqual(budget(max_retry_ratio=1).max_retry_ratio, 1.0)

    def test_ratio_above_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=1.0001)

    def test_ratio_below_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=-0.1)

    def test_ratio_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("nan"))

    def test_ratio_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio=True)

    def test_ratio_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(max_retry_ratio="0.5")

    def test_window_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=0)

    def test_window_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=-1)

    def test_window_infinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=float("inf"))

    def test_window_huge_int_reports_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=10**400)

    def test_min_requests_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)

    def test_min_requests_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_requests=2.0)

    def test_min_requests_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_requests=True)

    def test_cooldown_zero_allowed(self) -> None:
        self.assertEqual(budget(cooldown_seconds=0).cooldown_seconds, 0.0)

    def test_cooldown_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-0.5)

    def test_cooldown_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=None)

    def test_service_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="")

    def test_service_blank_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="   ")

    def test_service_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=["api"])  # type: ignore[arg-type]

    def test_budget_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            budget().service = "other"  # type: ignore[misc]


class TestRetryAttemptValidation(unittest.TestCase):
    def test_valid_attempt(self) -> None:
        a = attempt(3, retry=True)
        self.assertEqual(a.timestamp, 3.0)
        self.assertIsInstance(a.timestamp, float)
        self.assertTrue(a.retry)

    def test_negative_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            attempt(-1)

    def test_nan_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            attempt(float("nan"))

    def test_huge_int_timestamp_reports_value_error(self) -> None:
        with self.assertRaises(ValueError):
            attempt(10**400)

    def test_timestamp_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            attempt(True)

    def test_timestamp_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            attempt(None)  # type: ignore[arg-type]

    def test_retry_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service="api", timestamp=0, retry=1)  # type: ignore[arg-type]

    def test_retry_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service="api", timestamp=0, retry=None)  # type: ignore[arg-type]

    def test_attempt_service_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryAttempt(service="", timestamp=0, retry=False)

    def test_attempt_service_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service=None, timestamp=0, retry=False)  # type: ignore[arg-type]


class TestReplayInputValidation(unittest.TestCase):
    def test_none_budgets_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_retry_budgets(None, [])  # type: ignore[arg-type]

    def test_none_attempts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_retry_budgets([budget()], None)  # type: ignore[arg-type]

    def test_string_budgets_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_retry_budgets("api", [])  # type: ignore[arg-type]

    def test_bytes_attempts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_retry_budgets([budget()], b"api")  # type: ignore[arg-type]

    def test_non_iterable_budgets_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_retry_budgets(5, [])  # type: ignore[arg-type]

    def test_budget_entry_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_retry_budgets([{"service": "api"}], [])  # type: ignore[list-item]

    def test_attempt_entry_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_retry_budgets([budget()], [("api", 0, False)])  # type: ignore[list-item]

    def test_list_inside_attempts_does_not_crash_sort(self) -> None:
        with self.assertRaises(TypeError):
            replay_retry_budgets([budget()], [[attempt(0)]])  # type: ignore[list-item]

    def test_attempt_for_unbudgeted_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            replay_retry_budgets([budget("api")], [attempt(0, service="db")])

    def test_duplicate_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            replay_retry_budgets([budget("api"), budget("api", 0.1)], [])

    def test_generators_are_accepted(self) -> None:
        result = replay_retry_budgets((b for b in [budget()]), (a for a in [attempt(0)]))
        self.assertEqual(len(result.snapshots), 1)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_budgets_no_attempts(self) -> None:
        result = replay_retry_budgets([], [])
        self.assertEqual(result, ReplayResult(transitions=(), snapshots=()))

    def test_budget_without_traffic_is_closed_and_empty(self) -> None:
        result = replay_retry_budgets([budget("api")], [])
        self.assertEqual(
            result.snapshots,
            (CircuitSnapshot("api", CLOSED, None, 0, 0, None),),
        )
        self.assertEqual(result.transitions, ())

    def test_tuple_inputs_accepted(self) -> None:
        result = replay_retry_budgets((budget(),), (attempt(0),))
        self.assertEqual(result.snapshots[0].requests, 1)

    def test_timestamp_zero_accepted(self) -> None:
        result = replay_retry_budgets([budget()], [attempt(0, retry=True)])
        self.assertEqual(states(result), [(CLOSED, OPEN)])

    def test_ratio_exactly_at_budget_does_not_open(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.5, min_requests=2)],
            [attempt(0), attempt(1, retry=True)],
        )
        self.assertEqual(result.transitions, ())
        self.assertEqual(result.snapshots[0].retry_ratio, 0.5)

    def test_ratio_just_above_budget_opens(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.5, min_requests=2)],
            [attempt(0), attempt(1, retry=True), attempt(2, retry=True)],
        )
        self.assertEqual(states(result), [(CLOSED, OPEN)])

    def test_decimal_budget_equal_to_fraction_does_not_open(self) -> None:
        # 3/10 is exactly the double 0.3, so this must not trip the budget.
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.3, min_requests=10)],
            [attempt(i, retry=(i < 3)) for i in range(10)],
        )
        self.assertEqual(result.transitions, ())

    def test_zero_budget_opens_on_first_retry(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0)],
            [attempt(0), attempt(1, retry=True)],
        )
        self.assertEqual(states(result), [(CLOSED, OPEN)])
        self.assertEqual(result.transitions[0].timestamp, 1.0)

    def test_full_budget_never_opens(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=1.0)],
            [attempt(i, retry=True) for i in range(20)],
        )
        self.assertEqual(result.transitions, ())

    def test_min_requests_gates_enforcement(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0, min_requests=3)],
            [attempt(0, retry=True), attempt(1, retry=True)],
        )
        self.assertEqual(result.transitions, ())
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0, min_requests=3)],
            [attempt(0, retry=True), attempt(1, retry=True), attempt(2, retry=True)],
        )
        self.assertEqual(states(result), [(CLOSED, OPEN)])


class TestSlidingWindow(unittest.TestCase):
    def test_old_retries_slide_out_of_window(self) -> None:
        # window 10s: retry at t=0 is evicted at t=10 (window is (t-10, t]).
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.5, window_seconds=10, min_requests=2)],
            [attempt(0, retry=True), attempt(5), attempt(10), attempt(11)],
        )
        self.assertEqual(result.transitions, ())
        # Window at t=11 is (1, 11]: t=5, t=10 and t=11 remain.
        self.assertEqual(result.snapshots[0].requests, 3)
        self.assertEqual(result.snapshots[0].retries, 0)

    def test_retry_still_inside_window_counts(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.5, window_seconds=10, min_requests=2)],
            [attempt(0, retry=True), attempt(9.999), attempt(9.9995, retry=True)],
        )
        self.assertEqual(states(result), [(CLOSED, OPEN)])
        self.assertEqual(result.snapshots[0].retries, 2)

    def test_window_retry_ratio_recorded_on_transition(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.5, min_requests=1)],
            [attempt(0, retry=True)],
        )
        tr = result.transitions[0]
        self.assertEqual(tr.retry_ratio, 1.0)
        self.assertEqual((tr.requests, tr.retries), (1, 1))
        self.assertEqual(tr.timestamp, 0.0)

    def test_retry_count_tracks_eviction(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=1.0, window_seconds=2, min_requests=1)],
            [attempt(0, retry=True), attempt(1, retry=True), attempt(2.5)],
        )
        snap = result.snapshots[0]
        self.assertEqual((snap.requests, snap.retries), (2, 1))
        self.assertEqual(snap.retry_ratio, 0.5)


class TestCircuitTransitions(unittest.TestCase):
    def test_closed_to_open_on_budget_breach(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.2, min_requests=4)],
            [attempt(0), attempt(1), attempt(2), attempt(3, retry=True)],
        )
        self.assertEqual(states(result), [(CLOSED, OPEN)])
        snap = result.snapshots[0]
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.opened_at, 3.0)

    def test_open_waits_for_cooldown(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0, cooldown_seconds=5)],
            [attempt(0, retry=True), attempt(4.999)],
        )
        self.assertEqual(states(result), [(CLOSED, OPEN)])
        self.assertEqual(result.snapshots[0].state, OPEN)

    def test_open_to_half_open_at_cooldown_boundary(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0, cooldown_seconds=5)],
            [attempt(0, retry=True), attempt(5)],
        )
        self.assertEqual(states(result), [(CLOSED, OPEN), (OPEN, HALF_OPEN), (HALF_OPEN, CLOSED)])
        half_open = result.transitions[1]
        self.assertEqual(half_open.timestamp, 5.0)
        self.assertIsNone(half_open.retry_ratio)
        self.assertEqual((half_open.requests, half_open.retries), (0, 0))

    def test_half_open_probe_success_closes_circuit(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0, cooldown_seconds=5)],
            [attempt(0, retry=True), attempt(6)],
        )
        snap = result.snapshots[0]
        self.assertEqual(snap.state, CLOSED)
        self.assertIsNone(snap.opened_at)
        self.assertEqual((snap.requests, snap.retries), (0, 0))

    def test_half_open_probe_retry_reopens_and_restarts_cooldown(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0, cooldown_seconds=5)],
            [attempt(0, retry=True), attempt(5, retry=True), attempt(9.9)],
        )
        self.assertEqual(
            states(result),
            [(CLOSED, OPEN), (OPEN, HALF_OPEN), (HALF_OPEN, OPEN)],
        )
        self.assertEqual(result.snapshots[0].state, OPEN)
        self.assertEqual(result.snapshots[0].opened_at, 5.0)

    def test_reopened_circuit_probes_again_after_new_cooldown(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0, cooldown_seconds=5)],
            [attempt(0, retry=True), attempt(5, retry=True), attempt(10)],
        )
        self.assertEqual(result.snapshots[0].state, CLOSED)
        self.assertEqual(len(result.transitions), 5)

    def test_zero_cooldown_probes_on_next_attempt(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0, cooldown_seconds=0)],
            [attempt(0, retry=True), attempt(0.0001)],
        )
        self.assertEqual(
            states(result),
            [(CLOSED, OPEN), (OPEN, HALF_OPEN), (HALF_OPEN, CLOSED)],
        )

    def test_open_circuit_still_counts_window_traffic(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.0, cooldown_seconds=100)],
            [attempt(0, retry=True), attempt(1), attempt(2, retry=True)],
        )
        self.assertEqual(result.snapshots[0].requests, 3)
        self.assertEqual(result.snapshots[0].retries, 2)
        self.assertEqual(result.snapshots[0].state, OPEN)

    def test_half_open_window_starts_empty_after_probe_closes(self) -> None:
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.5, min_requests=2, cooldown_seconds=0)],
            [attempt(0, retry=True), attempt(0, retry=True), attempt(1, retry=True)],
        )
        self.assertEqual(
            states(result),
            [(CLOSED, OPEN), (OPEN, HALF_OPEN), (HALF_OPEN, OPEN)],
        )


class TestMultiServiceAndOrdering(unittest.TestCase):
    def test_services_are_isolated(self) -> None:
        result = replay_retry_budgets(
            [budget("a", max_retry_ratio=0.0), budget("b", max_retry_ratio=1.0)],
            [attempt(0, retry=True, service="a"), attempt(0, retry=True, service="b")],
        )
        by_name = {s.service: s.state for s in result.snapshots}
        self.assertEqual(by_name, {"a": OPEN, "b": CLOSED})

    def test_snapshots_sorted_by_service_name(self) -> None:
        result = replay_retry_budgets(
            [budget("zeta"), budget("alpha"), budget("mid")], []
        )
        self.assertEqual([s.service for s in result.snapshots], ["alpha", "mid", "zeta"])

    def test_input_order_does_not_change_result(self) -> None:
        budgets = [budget("a", max_retry_ratio=0.0), budget("b", max_retry_ratio=0.0)]
        records = [
            attempt(0, retry=True, service="a"),
            attempt(0, retry=False, service="b"),
            attempt(1, retry=True, service="b"),
            attempt(2, service="b"),
            attempt(2, retry=True, service="a"),
        ]
        first = replay_retry_budgets(budgets, records)
        second = replay_retry_budgets(list(reversed(budgets)), list(reversed(records)))
        self.assertEqual(first, second)

    def test_same_timestamp_ties_ordered_by_service_then_retry(self) -> None:
        result = replay_retry_budgets(
            [budget("b"), budget("a")],
            [attempt(0, retry=True, service="b"), attempt(0, retry=False, service="a")],
        )
        self.assertEqual([tr.service for tr in result.transitions], ["b"])
        by_name = {s.service: (s.state, s.requests) for s in result.snapshots}
        self.assertEqual(by_name, {"a": (CLOSED, 1), "b": (OPEN, 1)})

    def test_same_timestamp_non_retry_before_retry(self) -> None:
        # Sorting puts the non-retry first, so min_requests=2 is met by the
        # time the retry arrives and the ratio 1/2 does not exceed 0.5.
        result = replay_retry_budgets(
            [budget(max_retry_ratio=0.5, min_requests=2)],
            [attempt(0, retry=True), attempt(0, retry=False)],
        )
        self.assertEqual(result.transitions, ())

    def test_transition_order_is_replay_order(self) -> None:
        result = replay_retry_budgets(
            [budget("a", max_retry_ratio=0.0), budget("b", max_retry_ratio=0.0)],
            [attempt(2, retry=True, service="a"), attempt(1, retry=True, service="b")],
        )
        self.assertEqual([tr.service for tr in result.transitions], ["b", "a"])

    def test_results_are_deterministic(self) -> None:
        budgets = [budget(max_retry_ratio=0.2, window_seconds=3, cooldown_seconds=2)]
        records = [attempt(i * 0.5, retry=(i % 3 == 0)) for i in range(30)]
        self.assertEqual(
            replay_retry_budgets(budgets, records),
            replay_retry_budgets(budgets, records),
        )

    def test_result_contains_frozen_records(self) -> None:
        result = replay_retry_budgets([budget()], [attempt(0, retry=True)])
        self.assertIsInstance(result.transitions[0], CircuitTransition)
        self.assertIsInstance(result.snapshots[0], CircuitSnapshot)
        self.assertIsInstance(result.transitions, tuple)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.snapshots[0].state = CLOSED  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
