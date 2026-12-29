import unittest

from repo_ready.d29a_retry_budget_127 import (
    CircuitState,
    CircuitTransition,
    RetryBudgetPolicy,
    RetryBudgetTracker,
    RetryObservation,
    WindowStats,
    window_stats,
)


def policy(**overrides: object) -> RetryBudgetPolicy:
    values: dict[str, object] = {
        "service": "payments",
        "window_seconds": 10.0,
        "max_retry_ratio": 0.5,
        "min_requests": 4,
        "open_seconds": 5.0,
    }
    values.update(overrides)
    return RetryBudgetPolicy(**values)  # type: ignore[arg-type]


def obs(ts: float, requests: int, retries: int) -> RetryObservation:
    return RetryObservation(timestamp=ts, requests=requests, retries=retries)


class TestPolicyValidation(unittest.TestCase):
    def test_valid_policy_round_trips(self) -> None:
        p = policy()
        self.assertEqual(p.service, "payments")
        self.assertEqual(p.min_requests, 4)

    def test_service_must_be_non_empty_str(self) -> None:
        with self.assertRaises(ValueError):
            policy(service="")
        with self.assertRaises(ValueError):
            policy(service="   ")
        with self.assertRaises(TypeError):
            policy(service=["payments"])
        with self.assertRaises(TypeError):
            policy(service=None)

    def test_window_must_be_positive_finite(self) -> None:
        with self.assertRaises(ValueError):
            policy(window_seconds=0)
        with self.assertRaises(ValueError):
            policy(window_seconds=-1.0)
        with self.assertRaises(ValueError):
            policy(window_seconds=float("nan"))
        with self.assertRaises(ValueError):
            policy(window_seconds=float("inf"))
        with self.assertRaises(TypeError):
            policy(window_seconds="10")
        with self.assertRaises(TypeError):
            policy(window_seconds=True)

    def test_open_seconds_must_be_positive_finite(self) -> None:
        with self.assertRaises(ValueError):
            policy(open_seconds=0.0)
        with self.assertRaises(ValueError):
            policy(open_seconds=float("-inf"))
        with self.assertRaises(TypeError):
            policy(open_seconds=None)

    def test_max_retry_ratio_must_be_non_negative_finite(self) -> None:
        self.assertEqual(policy(max_retry_ratio=0).max_retry_ratio, 0.0)
        with self.assertRaises(ValueError):
            policy(max_retry_ratio=-0.1)
        with self.assertRaises(ValueError):
            policy(max_retry_ratio=float("nan"))
        with self.assertRaises(TypeError):
            policy(max_retry_ratio=[0.5])

    def test_min_requests_must_be_int_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            policy(min_requests=0)
        with self.assertRaises(ValueError):
            policy(min_requests=-3)
        with self.assertRaises(TypeError):
            policy(min_requests=2.0)
        with self.assertRaises(TypeError):
            policy(min_requests=True)

    def test_huge_int_window_raises_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            policy(window_seconds=10**400)


class TestObservationValidation(unittest.TestCase):
    def test_valid_observation(self) -> None:
        o = obs(1, 10, 2)
        self.assertEqual((o.timestamp, o.requests, o.retries), (1, 10, 2))

    def test_timestamp_rules(self) -> None:
        with self.assertRaises(ValueError):
            obs(-1, 1, 0)
        with self.assertRaises(ValueError):
            obs(float("nan"), 1, 0)
        with self.assertRaises(ValueError):
            obs(float("inf"), 1, 0)
        with self.assertRaises(TypeError):
            obs("1", 1, 0)
        with self.assertRaises(TypeError):
            obs(None, 1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            obs(10**400, 1, 0)

    def test_counts_rules(self) -> None:
        with self.assertRaises(ValueError):
            obs(0, -1, 0)
        with self.assertRaises(ValueError):
            obs(0, 1, -1)
        with self.assertRaises(TypeError):
            obs(0, 1.5, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            obs(0, 1, False)
        with self.assertRaises(TypeError):
            obs(0, [1], 0)  # type: ignore[arg-type]

    def test_zero_counts_are_allowed(self) -> None:
        self.assertEqual(obs(0, 0, 0).requests, 0)


class TestWindowStats(unittest.TestCase):
    def test_empty_input_gives_zero_stats(self) -> None:
        stats = window_stats([], now=5, window_seconds=10, max_retry_ratio=0.1)
        self.assertEqual(stats, WindowStats(requests=0, retries=0, ratio=0.0, budget_exceeded=False))

    def test_sums_only_observations_inside_window(self) -> None:
        items = [obs(0, 100, 100), obs(5, 10, 2), obs(10, 10, 3)]
        stats = window_stats(items, now=10, window_seconds=10, max_retry_ratio=0.5)
        # ts=0 is outside (0, 10]; ts=5 and ts=10 are inside.
        self.assertEqual((stats.requests, stats.retries), (20, 5))
        self.assertAlmostEqual(stats.ratio, 0.25)
        self.assertFalse(stats.budget_exceeded)

    def test_boundary_retries_equal_budget_is_not_exceeded(self) -> None:
        stats = window_stats([obs(1, 10, 5)], now=1, window_seconds=5, max_retry_ratio=0.5)
        self.assertFalse(stats.budget_exceeded)

    def test_one_retry_over_budget_is_exceeded(self) -> None:
        stats = window_stats([obs(1, 10, 6)], now=1, window_seconds=5, max_retry_ratio=0.5)
        self.assertTrue(stats.budget_exceeded)

    def test_zero_budget_exceeded_by_any_retry(self) -> None:
        stats = window_stats([obs(1, 10, 1)], now=1, window_seconds=5, max_retry_ratio=0)
        self.assertTrue(stats.budget_exceeded)

    def test_retries_without_requests_are_not_a_budget_breach(self) -> None:
        stats = window_stats([obs(1, 0, 0)], now=1, window_seconds=5, max_retry_ratio=0)
        self.assertFalse(stats.budget_exceeded)
        self.assertEqual(stats.ratio, 0.0)

    def test_observation_after_now_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_stats([obs(6, 1, 0)], now=5, window_seconds=10, max_retry_ratio=1)

    def test_wrong_item_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_stats([(1, 1, 0)], now=5, window_seconds=10, max_retry_ratio=1)  # type: ignore[list-item]

    def test_bad_arguments_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_stats([], now=float("nan"), window_seconds=10, max_retry_ratio=1)
        with self.assertRaises(ValueError):
            window_stats([], now=1, window_seconds=0, max_retry_ratio=1)
        with self.assertRaises(TypeError):
            window_stats([], now=1, window_seconds=10, max_retry_ratio="1")
        with self.assertRaises(TypeError):
            window_stats(None, now=1, window_seconds=10, max_retry_ratio=1)  # type: ignore[arg-type]

    def test_input_order_does_not_change_result(self) -> None:
        a = [obs(1, 5, 1), obs(2, 5, 4), obs(3, 1, 0)]
        b = list(reversed(a))
        kwargs = {"now": 3, "window_seconds": 10, "max_retry_ratio": 0.5}
        self.assertEqual(window_stats(a, **kwargs), window_stats(b, **kwargs))


class TestTrackerConstruction(unittest.TestCase):
    def test_starts_closed_with_no_transitions(self) -> None:
        tracker = RetryBudgetTracker(policy())
        self.assertIs(tracker.state, CircuitState.CLOSED)
        self.assertEqual(tracker.transitions, ())
        self.assertEqual(tracker.policy.service, "payments")

    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker({"service": "x"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]

    def test_record_rejects_non_observation(self) -> None:
        tracker = RetryBudgetTracker(policy())
        with self.assertRaises(TypeError):
            tracker.record((1, 1, 0))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            tracker.record(None)  # type: ignore[arg-type]


class TestTrackerTransitions(unittest.TestCase):
    def test_stays_closed_within_budget(self) -> None:
        tracker = RetryBudgetTracker(policy())
        for ts in range(4):
            self.assertIs(tracker.record(obs(ts, 5, 2)), CircuitState.CLOSED)
        self.assertEqual(tracker.transitions, ())

    def test_opens_when_window_exceeds_budget(self) -> None:
        tracker = RetryBudgetTracker(policy())
        tracker.record(obs(1, 2, 0))
        self.assertIs(tracker.record(obs(2, 2, 4)), CircuitState.OPEN)
        self.assertEqual(
            tracker.transitions,
            (CircuitTransition(2, CircuitState.CLOSED, CircuitState.OPEN),),
        )

    def test_no_decision_below_min_requests(self) -> None:
        tracker = RetryBudgetTracker(policy(min_requests=10))
        self.assertIs(tracker.record(obs(1, 3, 3)), CircuitState.CLOSED)

    def test_opened_circuit_ignores_observations_until_cooldown(self) -> None:
        tracker = RetryBudgetTracker(policy(open_seconds=5.0))
        tracker.record(obs(0, 4, 4))
        self.assertIs(tracker.state, CircuitState.OPEN)
        self.assertIs(tracker.record(obs(4.9, 100, 0)), CircuitState.OPEN)
        self.assertEqual(len(tracker.transitions), 1)

    def test_cooldown_elapsed_moves_to_half_open(self) -> None:
        tracker = RetryBudgetTracker(policy(open_seconds=5.0, min_requests=4))
        tracker.record(obs(0, 4, 4))
        self.assertIs(tracker.record(obs(5, 1, 0)), CircuitState.HALF_OPEN)
        self.assertEqual(tracker.transitions[-1].current, CircuitState.HALF_OPEN)

    def test_half_open_closes_when_probe_within_budget(self) -> None:
        tracker = RetryBudgetTracker(policy(open_seconds=5.0, min_requests=4))
        tracker.record(obs(0, 4, 4))
        tracker.record(obs(5, 2, 0))
        self.assertIs(tracker.record(obs(6, 2, 1)), CircuitState.CLOSED)
        self.assertEqual(
            [(t.previous, t.current) for t in tracker.transitions],
            [
                (CircuitState.CLOSED, CircuitState.OPEN),
                (CircuitState.OPEN, CircuitState.HALF_OPEN),
                (CircuitState.HALF_OPEN, CircuitState.CLOSED),
            ],
        )

    def test_half_open_reopens_when_probe_exceeds_budget(self) -> None:
        tracker = RetryBudgetTracker(policy(open_seconds=5.0, min_requests=4))
        tracker.record(obs(0, 4, 4))
        tracker.record(obs(5, 2, 0))
        self.assertIs(tracker.record(obs(6, 2, 4)), CircuitState.OPEN)
        self.assertEqual(tracker.transitions[-1].timestamp, 6)
        self.assertEqual(tracker.transitions[-1].current, CircuitState.OPEN)

    def test_half_open_waits_for_min_requests(self) -> None:
        tracker = RetryBudgetTracker(policy(open_seconds=5.0, min_requests=4))
        tracker.record(obs(0, 4, 4))
        tracker.record(obs(5, 1, 1))
        self.assertIs(tracker.record(obs(6, 1, 1)), CircuitState.HALF_OPEN)
        self.assertIs(tracker.record(obs(7, 2, 0)), CircuitState.CLOSED)

    def test_small_sample_over_budget_does_not_open(self) -> None:
        tracker = RetryBudgetTracker(policy(min_requests=4, max_retry_ratio=0.5))
        tracker.record(obs(0, 3, 3))  # ratio 1.0 but only 3 requests
        self.assertIs(tracker.state, CircuitState.CLOSED)

    def test_old_observations_are_pruned_from_window(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10.0, min_requests=4, max_retry_ratio=0.5))
        tracker.record(obs(0, 10, 5))  # ratio exactly at budget
        # Unpruned, the window would be 11 requests / 6 retries (over budget).
        # Pruned, only the 1-request sample remains, below min_requests.
        self.assertIs(tracker.record(obs(11, 1, 1)), CircuitState.CLOSED)

    def test_sample_exactly_window_seconds_old_is_excluded(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10.0, min_requests=4, max_retry_ratio=0.5))
        tracker.record(obs(0, 10, 5))
        # At ts=10 the window is (0, 10], so the ts=0 sample is excluded.
        self.assertIs(tracker.record(obs(10, 1, 1)), CircuitState.CLOSED)

    def test_sample_just_inside_window_is_included(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10.0, min_requests=4, max_retry_ratio=0.5))
        tracker.record(obs(0, 10, 5))
        # At ts=9 the ts=0 sample is still inside, so 11 requests / 6 retries opens the circuit.
        self.assertIs(tracker.record(obs(9, 1, 1)), CircuitState.OPEN)

    def test_timestamps_must_not_go_backwards(self) -> None:
        tracker = RetryBudgetTracker(policy())
        tracker.record(obs(5, 1, 0))
        with self.assertRaises(ValueError):
            tracker.record(obs(4, 1, 0))

    def test_equal_timestamps_are_allowed(self) -> None:
        tracker = RetryBudgetTracker(policy())
        tracker.record(obs(5, 1, 0))
        tracker.record(obs(5, 1, 0))
        self.assertIs(tracker.state, CircuitState.CLOSED)

    def test_same_input_sequence_gives_same_transitions(self) -> None:
        seq = [obs(0, 4, 0), obs(1, 4, 4), obs(3, 1, 0), obs(7, 3, 0), obs(8, 3, 3), obs(9, 4, 0)]
        runs = []
        for _ in range(2):
            tracker = RetryBudgetTracker(policy(open_seconds=5.0, min_requests=4))
            for item in seq:
                tracker.record(item)
            runs.append(tracker.transitions)
        self.assertEqual(runs[0], runs[1])
        self.assertTrue(all(isinstance(t, CircuitTransition) for t in runs[0]))

    def test_transitions_property_is_a_copy(self) -> None:
        tracker = RetryBudgetTracker(policy(min_requests=1))
        tracker.record(obs(0, 1, 5))
        snapshot = tracker.transitions
        self.assertIsInstance(snapshot, tuple)
        self.assertEqual(len(snapshot), 1)


if __name__ == "__main__":
    unittest.main()
