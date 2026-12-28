import dataclasses
import unittest

from repo_ready.d28f_retry_budget_067 import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    STATES,
    CircuitTransition,
    ErrorBudget,
    RetryObservation,
    ServiceRetryStatus,
    evaluate_retry_budgets,
)


def budget(service="api", ratio=0.5, window=10.0, min_requests=1, cooldown=5.0):
    return ErrorBudget(service, ratio, window, min_requests, cooldown)


def obs(ts, retry=False, failed=False, service="api"):
    return RetryObservation(service, ts, retry, failed)


def one(budgets, observations, now=100.0):
    (status,) = evaluate_retry_budgets(budgets, observations, now=now)
    return status


class TestConstants(unittest.TestCase):
    def test_states_are_ordered_and_named(self):
        self.assertEqual(STATES, ("closed", "open", "half_open"))
        self.assertEqual((CLOSED, OPEN, HALF_OPEN), STATES)


class TestRetryObservationValidation(unittest.TestCase):
    def test_valid_record_stores_fields(self):
        o = RetryObservation("svc", 3, True, False)
        self.assertEqual(o.service, "svc")
        self.assertEqual(o.timestamp, 3.0)
        self.assertIsInstance(o.timestamp, float)
        self.assertTrue(o.is_retry)
        self.assertFalse(o.failed)

    def test_is_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            obs(1).timestamp = 2.0

    def test_service_must_be_str(self):
        with self.assertRaises(TypeError):
            RetryObservation(None, 1, False, False)
        with self.assertRaises(TypeError):
            RetryObservation(["api"], 1, False, False)

    def test_service_must_not_be_blank(self):
        with self.assertRaises(ValueError):
            RetryObservation("", 1, False, False)
        with self.assertRaises(ValueError):
            RetryObservation("   ", 1, False, False)

    def test_timestamp_rejects_bool(self):
        with self.assertRaises(TypeError):
            RetryObservation("api", True, False, False)

    def test_timestamp_rejects_str_and_none(self):
        with self.assertRaises(TypeError):
            RetryObservation("api", "1", False, False)
        with self.assertRaises(TypeError):
            RetryObservation("api", None, False, False)

    def test_timestamp_rejects_nan_and_inf(self):
        with self.assertRaises(ValueError):
            RetryObservation("api", float("nan"), False, False)
        with self.assertRaises(ValueError):
            RetryObservation("api", float("inf"), False, False)

    def test_timestamp_rejects_negative(self):
        with self.assertRaises(ValueError):
            RetryObservation("api", -0.001, False, False)

    def test_timestamp_zero_is_accepted(self):
        self.assertEqual(RetryObservation("api", 0, False, False).timestamp, 0.0)

    def test_timestamp_too_large_for_float_is_value_error(self):
        with self.assertRaises(ValueError):
            RetryObservation("api", 10**400, False, False)

    def test_is_retry_must_be_bool(self):
        with self.assertRaises(TypeError):
            RetryObservation("api", 1, 1, False)
        with self.assertRaises(TypeError):
            RetryObservation("api", 1, None, False)

    def test_failed_must_be_bool(self):
        with self.assertRaises(TypeError):
            RetryObservation("api", 1, False, "no")
        with self.assertRaises(TypeError):
            RetryObservation("api", 1, False, [])


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget_stores_fields(self):
        b = ErrorBudget("svc", 0, 1, 1, 0)
        self.assertEqual(b.max_retry_ratio, 0.0)
        self.assertEqual(b.window_seconds, 1.0)
        self.assertEqual(b.cooldown_seconds, 0.0)

    def test_ratio_bounds(self):
        self.assertEqual(budget(ratio=1).max_retry_ratio, 1.0)
        with self.assertRaises(ValueError):
            budget(ratio=-0.1)
        with self.assertRaises(ValueError):
            budget(ratio=1.01)

    def test_ratio_rejects_bool_str_nan(self):
        with self.assertRaises(TypeError):
            budget(ratio=True)
        with self.assertRaises(TypeError):
            budget(ratio="0.5")
        with self.assertRaises(ValueError):
            budget(ratio=float("nan"))

    def test_window_must_be_positive(self):
        with self.assertRaises(ValueError):
            budget(window=0)
        with self.assertRaises(ValueError):
            budget(window=-1)
        with self.assertRaises(ValueError):
            budget(window=float("inf"))
        with self.assertRaises(TypeError):
            budget(window=None)

    def test_min_requests_must_be_positive_int(self):
        with self.assertRaises(ValueError):
            budget(min_requests=0)
        with self.assertRaises(TypeError):
            budget(min_requests=True)
        with self.assertRaises(TypeError):
            budget(min_requests=1.0)

    def test_cooldown_must_be_non_negative(self):
        self.assertEqual(budget(cooldown=0).cooldown_seconds, 0.0)
        with self.assertRaises(ValueError):
            budget(cooldown=-1)
        with self.assertRaises(TypeError):
            budget(cooldown="5")

    def test_service_validated(self):
        with self.assertRaises(TypeError):
            ErrorBudget(1, 0.5, 1, 1, 1)
        with self.assertRaises(ValueError):
            ErrorBudget("", 0.5, 1, 1, 1)

    def test_huge_int_is_value_error_not_overflow(self):
        with self.assertRaises(ValueError):
            budget(window=10**400)


class TestEvaluateInputValidation(unittest.TestCase):
    def test_budgets_must_be_list_or_tuple(self):
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(budget(), [], now=1)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets("api", [], now=1)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(None, [], now=1)

    def test_budget_entries_must_be_error_budget(self):
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([{"service": "api"}], [], now=1)

    def test_observations_must_be_list_or_tuple(self):
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], None, now=1)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], "api", now=1)

    def test_observations_tuple_accepted(self):
        status = one((budget(),), (obs(1),), now=2)
        self.assertEqual(status.window_requests, 1)

    def test_observation_entries_must_be_records(self):
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [("api", 1, False, False)], now=1)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [None], now=1)

    def test_duplicate_budgets_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget("a"), budget("a")], [], now=1)

    def test_observation_for_unknown_service_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget("a")], [obs(1, service="b")], now=10)

    def test_observation_after_now_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [obs(5)], now=4.9)

    def test_observation_at_now_is_accepted(self):
        status = one([budget()], [obs(5)], now=5)
        self.assertEqual(status.window_requests, 1)

    def test_now_validated(self):
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [], now=True)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([budget()], [], now="1")
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [], now=float("nan"))
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [], now=-1)
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [], now=10**400)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_budgets_gives_empty_list(self):
        self.assertEqual(evaluate_retry_budgets([], [], now=2), [])

    def test_budget_without_observations_is_closed(self):
        status = one([budget("api")], [], now=50)
        self.assertEqual(
            status,
            ServiceRetryStatus("api", CLOSED, 0.0, 0, 0, None, ()),
        )

    def test_empty_tuples_accepted(self):
        self.assertEqual(evaluate_retry_budgets((), (), now=0), [])

    def test_zero_timestamps_and_now(self):
        status = one([budget()], [obs(0)], now=0)
        self.assertEqual(status.window_requests, 1)
        self.assertEqual(status.state, CLOSED)

    def test_zero_ratio_trips_on_first_retry(self):
        status = one([budget(ratio=0)], [obs(1), obs(2, retry=True)], now=3)
        self.assertEqual(status.state, OPEN)
        self.assertEqual(status.opened_at, 2.0)

    def test_ratio_one_never_trips(self):
        observations = [obs(t, retry=True) for t in range(1, 20)]
        status = one([budget(ratio=1.0)], observations, now=20)
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(status.retry_ratio, 1.0)

    def test_ratio_equal_to_budget_does_not_trip(self):
        # 1 retry out of 2 requests == 0.5, which is not strictly above 0.5
        status = one([budget(ratio=0.5)], [obs(1), obs(2, retry=True)], now=3)
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(status.retry_ratio, 0.5)

    def test_min_requests_gates_enforcement(self):
        b = budget(ratio=0.0, min_requests=3)
        status = one([b], [obs(1, retry=True), obs(2, retry=True)], now=3)
        self.assertEqual(status.state, CLOSED)
        status = one([b], [obs(1, retry=True), obs(2, retry=True), obs(3, retry=True)], now=4)
        self.assertEqual(status.state, OPEN)

    def test_window_boundary_is_exclusive(self):
        # an observation exactly window_seconds old has left the window
        b = budget(ratio=0.5, window=10.0, min_requests=100)
        status = one([b], [obs(0, retry=True), obs(10)], now=10)
        self.assertEqual(status.window_requests, 1)
        self.assertEqual(status.window_retries, 0)

    def test_observation_just_inside_window_counts(self):
        b = budget(ratio=0.5, window=10.0, min_requests=100)
        status = one([b], [obs(0.5, retry=True), obs(10)], now=10)
        self.assertEqual(status.window_requests, 2)
        self.assertEqual(status.window_retries, 1)

    def test_huge_integer_timestamps_are_value_errors(self):
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([budget()], [], now=10**400)


class TestSlidingWindow(unittest.TestCase):
    def test_closed_window_counts_recent_requests(self):
        b = budget(ratio=0.9, window=10.0, min_requests=100)
        observations = [obs(1), obs(2, retry=True), obs(3), obs(4, retry=True)]
        status = one([b], observations, now=5)
        self.assertEqual(status.window_requests, 4)
        self.assertEqual(status.window_retries, 2)
        self.assertEqual(status.retry_ratio, 0.5)

    def test_old_retries_slide_out(self):
        b = budget(ratio=0.9, window=10.0, min_requests=100)
        observations = [obs(1, retry=True), obs(2), obs(20)]
        status = one([b], observations, now=20)
        self.assertEqual(status.window_requests, 1)
        self.assertEqual(status.window_retries, 0)
        self.assertEqual(status.retry_ratio, 0.0)

    def test_window_pruned_to_now_when_closed(self):
        b = budget(ratio=0.9, window=10.0, min_requests=100)
        status = one([b], [obs(1, retry=True)], now=50)
        self.assertEqual(status.window_requests, 0)
        self.assertEqual(status.retry_ratio, 0.0)

    def test_ratio_uses_only_window(self):
        # retries at t=1..3 are out of the window at t=20, so a later burst
        # of plain requests does not trip the circuit
        b = budget(ratio=0.5, window=5.0, min_requests=2)
        observations = [obs(1, retry=True), obs(2, retry=True), obs(10), obs(11)]
        status = one([b], observations, now=11)
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(status.window_retries, 0)


class TestCircuitTransitions(unittest.TestCase):
    def setUp(self):
        self.b = budget(ratio=0.5, window=100.0, min_requests=2, cooldown=10.0)

    def test_opens_when_ratio_exceeded(self):
        observations = [obs(1), obs(2, retry=True), obs(3, retry=True)]
        status = one([self.b], observations, now=3)
        self.assertEqual(status.state, OPEN)
        self.assertEqual(status.opened_at, 3.0)
        self.assertEqual(status.window_requests, 3)
        self.assertEqual(status.window_retries, 2)
        self.assertAlmostEqual(status.retry_ratio, 2 / 3)
        self.assertEqual(
            status.transitions,
            (CircuitTransition("api", CLOSED, OPEN, 3.0),),
        )

    def test_observations_dropped_while_open(self):
        observations = [obs(1, retry=True), obs(2, retry=True), obs(3)]
        status = one([self.b], observations, now=5)
        self.assertEqual(status.state, OPEN)
        self.assertEqual(status.window_requests, 2)  # snapshot of tripping window

    def test_reports_half_open_after_cooldown(self):
        observations = [obs(1, retry=True), obs(2, retry=True)]
        self.assertEqual(one([self.b], observations, now=11.9).state, OPEN)
        status = one([self.b], observations, now=12)
        self.assertEqual(status.state, HALF_OPEN)
        self.assertEqual(status.opened_at, 2.0)
        self.assertEqual(len(status.transitions), 1)

    def test_successful_probe_closes_and_clears_window(self):
        observations = [
            obs(1, retry=True),
            obs(2, retry=True),
            obs(20),  # probe, not failed
        ]
        status = one([self.b], observations, now=21)
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(status.window_requests, 0)
        self.assertEqual(
            [(t.from_state, t.to_state, t.timestamp) for t in status.transitions],
            [(CLOSED, OPEN, 2.0), (OPEN, HALF_OPEN, 20.0), (HALF_OPEN, CLOSED, 20.0)],
        )

    def test_failed_probe_reopens(self):
        observations = [
            obs(1, retry=True),
            obs(2, retry=True),
            obs(20, failed=True),
        ]
        status = one([self.b], observations, now=21)
        self.assertEqual(status.state, OPEN)
        self.assertEqual(status.opened_at, 20.0)
        self.assertEqual(
            [(t.from_state, t.to_state) for t in status.transitions],
            [(CLOSED, OPEN), (OPEN, HALF_OPEN), (HALF_OPEN, OPEN)],
        )

    def test_failed_probe_reopens_then_recovers_after_second_cooldown(self):
        observations = [
            obs(1, retry=True),
            obs(2, retry=True),
            obs(20, failed=True),
            obs(31),
        ]
        status = one([self.b], observations, now=31)
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(status.opened_at, 20.0)

    def test_probe_is_the_first_observation_after_cooldown(self):
        # the observation at t=12 is the probe; a non-failed probe closes
        observations = [obs(1, retry=True), obs(2, retry=True), obs(12, failed=False)]
        status = one([self.b], observations, now=12)
        self.assertEqual(status.state, CLOSED)

    def test_zero_cooldown_probes_on_next_observation(self):
        b = budget(ratio=0.0, window=100.0, cooldown=0.0)
        observations = [obs(1, retry=True), obs(1.5, failed=True), obs(2)]
        status = one([b], observations, now=2)
        self.assertEqual(status.state, CLOSED)

    def test_open_circuit_status_keeps_tripping_snapshot(self):
        observations = [obs(1, retry=True), obs(2, retry=True), obs(3)]
        status = one([self.b], observations, now=4)
        self.assertEqual((status.window_requests, status.window_retries), (2, 2))
        self.assertEqual(status.retry_ratio, 1.0)

    def test_transitions_are_frozen_records(self):
        status = one([self.b], [obs(1, retry=True), obs(2, retry=True)], now=3)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            status.transitions[0].timestamp = 0.0


class TestMultipleServicesAndOrdering(unittest.TestCase):
    def test_results_sorted_by_service(self):
        statuses = evaluate_retry_budgets(
            [budget("zeta"), budget("alpha"), budget("mid")], [], now=1
        )
        self.assertEqual([s.service for s in statuses], ["alpha", "mid", "zeta"])

    def test_services_are_isolated(self):
        b_a = budget("a", ratio=0.0)
        b_b = budget("b", ratio=0.0)
        observations = [obs(1, retry=True, service="a"), obs(2, service="b")]
        statuses = evaluate_retry_budgets([b_a, b_b], observations, now=3)
        self.assertEqual([s.state for s in statuses], [OPEN, CLOSED])
        self.assertEqual(statuses[1].window_requests, 1)

    def test_input_order_does_not_change_result(self):
        b_a = budget("a", ratio=0.5, min_requests=2)
        b_b = budget("b", ratio=0.5, min_requests=2)
        observations = [
            obs(1, retry=True, service="a"),
            obs(1, service="a"),
            obs(2, retry=True, service="b"),
            obs(1, retry=True, service="b"),
        ]
        forward = evaluate_retry_budgets([b_a, b_b], observations, now=5)
        reverse = evaluate_retry_budgets(
            [b_b, b_a], list(reversed(observations)), now=5
        )
        self.assertEqual(forward, reverse)

    def test_same_timestamp_ties_are_deterministic(self):
        b = budget(ratio=0.5, min_requests=2, window=100.0)
        a = [obs(1, retry=True), obs(1, retry=False)]
        status1 = one([b], a, now=2)
        status2 = one([b], list(reversed(a)), now=2)
        self.assertEqual(status1, status2)
        self.assertEqual(status1.state, CLOSED)

    def test_same_timestamp_plain_then_retry_is_not_over_budget(self):
        # Ties sort plain (is_retry=False) before retry, so the window reaches
        # 1/2 == 0.5 which is not strictly above the 0.5 budget.
        b = budget(ratio=0.5, min_requests=1, window=100.0)
        status = one([b], [obs(1, retry=True), obs(1)], now=2)
        self.assertEqual(status.state, CLOSED)
        self.assertEqual(status.window_requests, 2)

    def test_result_is_immutable_record(self):
        status = one([budget()], [], now=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            status.state = OPEN


if __name__ == "__main__":
    unittest.main()
