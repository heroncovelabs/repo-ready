import math
import unittest

from repo_ready.d30a_retry_budget_117 import (
    BudgetStatus,
    CircuitState,
    Observation,
    RetryBudgetTracker,
    ServicePolicy,
)


def policy(service: str = "billing", **overrides: object) -> ServicePolicy:
    values: dict[str, object] = {
        "service": service,
        "error_budget": 0.2,
        "window_seconds": 10,
        "min_requests": 5,
        "open_seconds": 30,
    }
    values.update(overrides)
    return ServicePolicy(**values)  # type: ignore[arg-type]


def obs(service: str, ts: float, requests: int, retries: int) -> Observation:
    return Observation(service=service, timestamp=ts, requests=requests, retries=retries)


class TestServicePolicy(unittest.TestCase):
    def test_happy_path_normalises_numbers_to_float(self) -> None:
        p = policy()
        self.assertEqual(p.error_budget, 0.2)
        self.assertIsInstance(p.window_seconds, float)
        self.assertIsInstance(p.open_seconds, float)
        self.assertEqual(p.min_requests, 5)

    def test_default_min_requests_and_open_seconds(self) -> None:
        p = ServicePolicy(service="a", error_budget=1, window_seconds=1)
        self.assertEqual(p.min_requests, 1)
        self.assertEqual(p.open_seconds, 60.0)
        self.assertEqual(p.error_budget, 1.0)

    def test_error_budget_upper_bound_is_inclusive(self) -> None:
        self.assertEqual(policy(error_budget=1.0).error_budget, 1.0)

    def test_rejects_non_str_service(self) -> None:
        for value in (None, 1, b"svc", ["svc"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    policy(service=value)

    def test_rejects_blank_service(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(service=value)

    def test_rejects_bool_and_non_numeric_error_budget(self) -> None:
        for value in (True, False, "0.2", None, [0.2]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    policy(error_budget=value)

    def test_rejects_error_budget_out_of_range(self) -> None:
        for value in (0, 0.0, -0.1, 1.0000001, 2):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(error_budget=value)

    def test_rejects_non_finite_numbers(self) -> None:
        for field in ("error_budget", "window_seconds", "open_seconds"):
            for value in (math.nan, math.inf, -math.inf):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        policy(**{field: value})

    def test_rejects_oversized_integer_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            policy(window_seconds=10**400)

    def test_rejects_non_positive_window(self) -> None:
        for value in (0, -1, -0.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(window_seconds=value)

    def test_rejects_non_positive_open_seconds(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(open_seconds=value)

    def test_rejects_bad_min_requests(self) -> None:
        for value in (0, -3):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(min_requests=value)
        for value in (True, 2.0, "5", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    policy(min_requests=value)

    def test_is_frozen(self) -> None:
        p = policy()
        with self.assertRaises(AttributeError):
            p.error_budget = 0.5  # type: ignore[misc]


class TestObservation(unittest.TestCase):
    def test_happy_path(self) -> None:
        o = obs("billing", 3, 10, 2)
        self.assertEqual((o.service, o.timestamp, o.requests, o.retries), ("billing", 3.0, 10, 2))
        self.assertIsInstance(o.timestamp, float)

    def test_zero_counts_are_valid(self) -> None:
        o = obs("billing", 0, 0, 0)
        self.assertEqual((o.requests, o.retries), (0, 0))

    def test_retries_equal_to_requests_is_valid(self) -> None:
        self.assertEqual(obs("billing", 1, 4, 4).retries, 4)

    def test_rejects_retries_above_requests(self) -> None:
        with self.assertRaises(ValueError):
            obs("billing", 1, 3, 4)

    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            obs("billing", 1, -1, 0)
        with self.assertRaises(ValueError):
            obs("billing", 1, 1, -1)

    def test_rejects_non_int_counts(self) -> None:
        for value in (True, 1.0, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    obs("billing", 1, value, 0)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    obs("billing", 1, 5, value)  # type: ignore[arg-type]

    def test_rejects_bad_timestamp(self) -> None:
        for value in (True, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    obs("billing", value, 1, 0)  # type: ignore[arg-type]
        for value in (math.nan, math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    obs("billing", value, 1, 0)
        with self.assertRaises(ValueError):
            obs("billing", 10**400, 1, 0)

    def test_rejects_bad_service(self) -> None:
        with self.assertRaises(TypeError):
            obs(None, 1, 1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            obs("", 1, 1, 0)


class TestTrackerConstruction(unittest.TestCase):
    def test_empty_policies_are_allowed(self) -> None:
        tracker = RetryBudgetTracker([])
        self.assertEqual(tracker.snapshot(0), ())

    def test_accepts_any_iterable_of_policies(self) -> None:
        tracker = RetryBudgetTracker(iter([policy("a")]))
        self.assertEqual(tracker.evaluate("a", 0).service, "a")

    def test_rejects_none_policies(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]

    def test_rejects_non_iterable_policies(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(5)  # type: ignore[arg-type]

    def test_rejects_non_policy_items(self) -> None:
        for item in ("billing", {"service": "billing"}, None):
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    RetryBudgetTracker([item])  # type: ignore[list-item]

    def test_rejects_duplicate_services(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([policy("a"), policy("a", error_budget=0.5)])


class TestTrackerRecord(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = RetryBudgetTracker([policy("billing")])

    def test_rejects_non_observation(self) -> None:
        for item in (None, ("billing", 1, 1, 0), {"service": "billing"}):
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    self.tracker.record(item)  # type: ignore[arg-type]

    def test_rejects_unknown_service(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.record(obs("search", 1, 1, 0))

    def test_rejects_out_of_order_observations(self) -> None:
        self.tracker.record(obs("billing", 5, 1, 0))
        with self.assertRaises(ValueError):
            self.tracker.record(obs("billing", 4, 1, 0))

    def test_equal_timestamps_are_accepted_in_order(self) -> None:
        self.tracker.record(obs("billing", 5, 1, 0))
        self.tracker.record(obs("billing", 5, 2, 1))
        status = self.tracker.evaluate("billing", 5)
        self.assertEqual((status.requests, status.retries), (3, 1))

    def test_out_of_order_check_is_per_service(self) -> None:
        tracker = RetryBudgetTracker([policy("a"), policy("b")])
        tracker.record(obs("a", 10, 1, 0))
        tracker.record(obs("b", 1, 1, 0))
        self.assertEqual(tracker.evaluate("b", 1).requests, 1)


class TestTrackerEvaluate(unittest.TestCase):
    def test_empty_window_is_closed_with_zero_ratio(self) -> None:
        tracker = RetryBudgetTracker([policy("billing")])
        status = tracker.evaluate("billing", 0)
        self.assertIsInstance(status, BudgetStatus)
        self.assertEqual((status.requests, status.retries, status.retry_ratio), (0, 0, 0.0))
        self.assertIs(status.state, CircuitState.CLOSED)
        self.assertIsNone(status.open_until)

    def test_zero_request_observations_do_not_divide_by_zero(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", min_requests=1)])
        tracker.record(obs("billing", 1, 0, 0))
        status = tracker.evaluate("billing", 1)
        self.assertEqual(status.retry_ratio, 0.0)
        self.assertIs(status.state, CircuitState.CLOSED)

    def test_ratio_is_retries_over_requests(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", error_budget=1.0)])
        tracker.record(obs("billing", 1, 8, 2))
        status = tracker.evaluate("billing", 1)
        self.assertAlmostEqual(status.retry_ratio, 0.25)
        self.assertEqual(status.service, "billing")
        self.assertEqual(status.now, 1.0)

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", error_budget=0.2, min_requests=5)])
        tracker.record(obs("billing", 1, 10, 2))
        self.assertIs(tracker.evaluate("billing", 1).state, CircuitState.CLOSED)

    def test_exact_fraction_comparison_at_budget_boundary(self) -> None:
        # 1/10 equals 0.1 exactly in the sense that it must not open the circuit.
        tracker = RetryBudgetTracker([policy("billing", error_budget=0.1, min_requests=1)])
        tracker.record(obs("billing", 1, 10, 1))
        self.assertIs(tracker.evaluate("billing", 1).state, CircuitState.CLOSED)
        tracker.record(obs("billing", 2, 1, 1))
        self.assertIs(tracker.evaluate("billing", 2).state, CircuitState.OPEN)

    def test_ratio_above_budget_opens_circuit(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", error_budget=0.2, min_requests=5)])
        tracker.record(obs("billing", 1, 10, 3))
        status = tracker.evaluate("billing", 1)
        self.assertIs(status.state, CircuitState.OPEN)
        self.assertEqual(status.open_until, 31.0)

    def test_min_requests_gate_blocks_opening(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", error_budget=0.2, min_requests=5)])
        tracker.record(obs("billing", 1, 4, 4))
        self.assertIs(tracker.evaluate("billing", 1).state, CircuitState.CLOSED)
        tracker.record(obs("billing", 2, 1, 1))
        self.assertIs(tracker.evaluate("billing", 2).state, CircuitState.OPEN)

    def test_window_slides_old_observations_out(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", error_budget=0.9, window_seconds=10)])
        tracker.record(obs("billing", 0, 10, 5))
        self.assertEqual(tracker.evaluate("billing", 0).requests, 10)
        # Observation at time 0 is exactly window_seconds old at now=10: dropped.
        status = tracker.evaluate("billing", 10)
        self.assertEqual((status.requests, status.retries), (0, 0))

    def test_observation_inside_window_is_kept(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", error_budget=0.9, window_seconds=10)])
        tracker.record(obs("billing", 1, 10, 1))
        status = tracker.evaluate("billing", 10.5)
        self.assertEqual((status.requests, status.retries), (10, 1))

    def test_future_observation_is_not_counted_before_its_time(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", error_budget=0.2, min_requests=1)])
        tracker.record(obs("billing", 100, 10, 10))
        self.assertIs(tracker.evaluate("billing", 50).state, CircuitState.CLOSED)
        self.assertEqual(tracker.evaluate("billing", 50).requests, 0)
        self.assertIs(tracker.evaluate("billing", 100).state, CircuitState.OPEN)

    def test_open_circuit_stays_open_until_open_until(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", error_budget=0.2, open_seconds=30)])
        tracker.record(obs("billing", 0, 10, 10))
        self.assertIs(tracker.evaluate("billing", 0).state, CircuitState.OPEN)
        self.assertIs(tracker.evaluate("billing", 29.999).state, CircuitState.OPEN)

    def test_circuit_closes_exactly_at_open_until_and_clears_history(self) -> None:
        tracker = RetryBudgetTracker([policy("billing", error_budget=0.2, open_seconds=30)])
        tracker.record(obs("billing", 0, 10, 10))
        tracker.evaluate("billing", 0)
        status = tracker.evaluate("billing", 30)
        self.assertIs(status.state, CircuitState.CLOSED)
        self.assertEqual((status.requests, status.retries), (0, 0))
        self.assertIsNone(status.open_until)

    def test_old_retries_do_not_reopen_immediately_after_close(self) -> None:
        tracker = RetryBudgetTracker(
            [policy("billing", error_budget=0.2, open_seconds=5, window_seconds=100)]
        )
        tracker.record(obs("billing", 0, 10, 10))
        tracker.evaluate("billing", 0)
        self.assertIs(tracker.evaluate("billing", 5).state, CircuitState.CLOSED)
        self.assertIs(tracker.evaluate("billing", 6).state, CircuitState.CLOSED)

    def test_close_discards_recorded_history_but_keeps_future_observations(self) -> None:
        tracker = RetryBudgetTracker(
            [policy("billing", error_budget=0.2, open_seconds=5, window_seconds=100)]
        )
        tracker.record(obs("billing", 0, 10, 10))
        tracker.evaluate("billing", 0)
        tracker.record(obs("billing", 1, 10, 0))
        tracker.record(obs("billing", 7, 10, 0))
        status = tracker.evaluate("billing", 5)
        self.assertIs(status.state, CircuitState.CLOSED)
        self.assertEqual((status.requests, status.retries), (0, 0))
        status = tracker.evaluate("billing", 7)
        self.assertIs(status.state, CircuitState.CLOSED)
        self.assertEqual((status.requests, status.retries), (10, 0))

    def test_reopen_after_close_when_retries_continue(self) -> None:
        tracker = RetryBudgetTracker(
            [policy("billing", error_budget=0.2, open_seconds=5, window_seconds=100)]
        )
        tracker.record(obs("billing", 0, 10, 10))
        tracker.evaluate("billing", 0)
        tracker.evaluate("billing", 5)
        tracker.record(obs("billing", 6, 10, 10))
        status = tracker.evaluate("billing", 6)
        self.assertIs(status.state, CircuitState.OPEN)
        self.assertEqual(status.open_until, 11.0)

    def test_evaluate_rejects_decreasing_time(self) -> None:
        tracker = RetryBudgetTracker([policy("billing")])
        tracker.evaluate("billing", 10)
        with self.assertRaises(ValueError):
            tracker.evaluate("billing", 9)

    def test_evaluate_same_time_twice_is_allowed(self) -> None:
        tracker = RetryBudgetTracker([policy("billing")])
        tracker.evaluate("billing", 10)
        self.assertEqual(tracker.evaluate("billing", 10).now, 10.0)

    def test_evaluate_rejects_unknown_service(self) -> None:
        tracker = RetryBudgetTracker([policy("billing")])
        with self.assertRaises(ValueError):
            tracker.evaluate("search", 0)

    def test_evaluate_rejects_bad_service_type(self) -> None:
        tracker = RetryBudgetTracker([policy("billing")])
        with self.assertRaises(TypeError):
            tracker.evaluate(None, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.evaluate("", 0)

    def test_evaluate_rejects_bad_now(self) -> None:
        tracker = RetryBudgetTracker([policy("billing")])
        for value in (True, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    tracker.evaluate("billing", value)  # type: ignore[arg-type]
        for value in (math.nan, math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    tracker.evaluate("billing", value)
        with self.assertRaises(ValueError):
            tracker.evaluate("billing", 10**400)

    def test_services_are_isolated(self) -> None:
        tracker = RetryBudgetTracker([policy("a", error_budget=0.2), policy("b", error_budget=0.2)])
        tracker.record(obs("a", 0, 10, 10))
        self.assertIs(tracker.evaluate("a", 0).state, CircuitState.OPEN)
        self.assertIs(tracker.evaluate("b", 0).state, CircuitState.CLOSED)


class TestTrackerSnapshot(unittest.TestCase):
    def test_snapshot_is_sorted_by_service_name(self) -> None:
        tracker = RetryBudgetTracker([policy("zeta"), policy("alpha"), policy("mid")])
        names = [status.service for status in tracker.snapshot(0)]
        self.assertEqual(names, ["alpha", "mid", "zeta"])

    def test_snapshot_is_deterministic_across_registration_order(self) -> None:
        first = RetryBudgetTracker([policy("b"), policy("a")])
        second = RetryBudgetTracker([policy("a"), policy("b")])
        self.assertEqual(first.snapshot(0), second.snapshot(0))

    def test_snapshot_applies_transitions(self) -> None:
        tracker = RetryBudgetTracker([policy("a", error_budget=0.2), policy("b")])
        tracker.record(obs("a", 0, 10, 10))
        states = {s.service: s.state for s in tracker.snapshot(0)}
        self.assertEqual(states, {"a": CircuitState.OPEN, "b": CircuitState.CLOSED})

    def test_snapshot_rejects_bad_now(self) -> None:
        tracker = RetryBudgetTracker([policy("a")])
        with self.assertRaises(TypeError):
            tracker.snapshot(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.snapshot(math.nan)

    def test_snapshot_with_no_services_still_validates_now(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([]).snapshot("0")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
