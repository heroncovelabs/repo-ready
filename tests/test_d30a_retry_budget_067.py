import dataclasses
import unittest

from repo_ready.d30a_retry_budget_067 import (
    BudgetSnapshot,
    CallObservation,
    CircuitState,
    RetryBudgetConfig,
    RetryBudgetTracker,
)

SVC = "payments"


def cfg(**overrides) -> RetryBudgetConfig:
    params = dict(
        service=SVC,
        window_seconds=10.0,
        max_retry_ratio=0.5,
        min_calls=1,
        cooldown_seconds=5.0,
    )
    params.update(overrides)
    return RetryBudgetConfig(**params)


def obs(t, is_retry=False, service=SVC) -> CallObservation:
    return CallObservation(service=service, timestamp=t, is_retry=is_retry)


def tracker(**overrides) -> RetryBudgetTracker:
    return RetryBudgetTracker([cfg(**overrides)])


class TestHappyPath(unittest.TestCase):
    def test_empty_window_reports_zero_ratio_and_closed(self) -> None:
        snap = tracker().snapshot(SVC, 0.0)
        self.assertEqual(snap.state, CircuitState.CLOSED)
        self.assertEqual(snap.window_attempts, 0)
        self.assertEqual(snap.window_retries, 0)
        self.assertEqual(snap.retry_ratio, 0.0)
        self.assertEqual(snap.allowed_retries, 0)
        self.assertIsNone(snap.opened_at)

    def test_ratio_counts_retries_over_attempts(self) -> None:
        t = tracker(max_retry_ratio=1.0)
        t.record_many([obs(0), obs(1, True), obs(2), obs(3, True)])
        snap = t.snapshot(SVC, 3.0)
        self.assertEqual(snap.window_attempts, 4)
        self.assertEqual(snap.window_retries, 2)
        self.assertAlmostEqual(snap.retry_ratio, 0.5)
        self.assertEqual(snap.allowed_retries, 2)

    def test_closed_circuit_stays_closed_below_budget(self) -> None:
        t = tracker(max_retry_ratio=0.5)
        state = t.record_many([obs(0), obs(1), obs(2, True)])
        self.assertEqual(state, CircuitState.CLOSED)
        self.assertTrue(t.may_retry(SVC, 2.0))

    def test_exact_budget_boundary_does_not_open(self) -> None:
        t = tracker(max_retry_ratio=0.5, min_calls=2)
        t.record_many([obs(0), obs(1, True)])  # 1 of 2 == 0.5, not above
        self.assertEqual(t.snapshot(SVC, 1.0).state, CircuitState.CLOSED)

    def test_exceeding_budget_opens_circuit(self) -> None:
        t = tracker(max_retry_ratio=0.5, min_calls=2)
        t.record(obs(0))
        state = t.record(obs(1, True))
        state2 = t.record(obs(2, True))
        self.assertEqual(state, CircuitState.CLOSED)
        self.assertEqual(state2, CircuitState.OPEN)
        snap = t.snapshot(SVC, 2.0)
        self.assertEqual(snap.state, CircuitState.OPEN)
        self.assertEqual(snap.opened_at, 2.0)
        self.assertFalse(t.may_retry(SVC, 2.0))

    def test_open_then_cooldown_moves_to_half_open(self) -> None:
        t = tracker(max_retry_ratio=0.0, cooldown_seconds=5.0)
        t.record(obs(0, True))
        self.assertEqual(t.snapshot(SVC, 4.99).state, CircuitState.OPEN)
        self.assertEqual(t.snapshot(SVC, 5.0).state, CircuitState.HALF_OPEN)
        self.assertTrue(t.may_retry(SVC, 5.0))

    def test_half_open_non_retry_closes_and_clears_window(self) -> None:
        t = tracker(max_retry_ratio=0.0, cooldown_seconds=1.0)
        t.record(obs(0, True))
        state = t.record(obs(2.0))
        self.assertEqual(state, CircuitState.CLOSED)
        snap = t.snapshot(SVC, 2.0)
        self.assertEqual(snap.window_attempts, 1)
        self.assertEqual(snap.window_retries, 0)
        self.assertIsNone(snap.opened_at)

    def test_half_open_retry_reopens_at_new_timestamp(self) -> None:
        t = tracker(max_retry_ratio=0.0, cooldown_seconds=1.0)
        t.record(obs(0, True))
        state = t.record(obs(2.0, True))
        self.assertEqual(state, CircuitState.OPEN)
        self.assertEqual(t.snapshot(SVC, 2.0).opened_at, 2.0)
        self.assertEqual(t.snapshot(SVC, 3.0).state, CircuitState.HALF_OPEN)

    def test_old_retries_slide_out_of_window(self) -> None:
        t = tracker(max_retry_ratio=0.5, window_seconds=10.0)
        t.record(obs(0, True))
        snap = t.snapshot(SVC, 10.0)  # event at exactly now - window is evicted
        self.assertEqual(snap.window_attempts, 0)
        self.assertEqual(snap.window_retries, 0)

    def test_event_just_inside_window_is_kept(self) -> None:
        t = tracker(max_retry_ratio=1.0, window_seconds=10.0)
        t.record(obs(0, True))
        snap = t.snapshot(SVC, 9.999)
        self.assertEqual(snap.window_retries, 1)

    def test_open_circuit_becomes_half_open_by_time_alone(self) -> None:
        t = tracker(max_retry_ratio=0.5, window_seconds=10.0, min_calls=1)
        t.record(obs(0, True))  # opens
        self.assertEqual(t.snapshot(SVC, 0.0).state, CircuitState.OPEN)
        self.assertEqual(t.snapshot(SVC, 5.0).state, CircuitState.HALF_OPEN)

    def test_min_calls_suppresses_early_trip(self) -> None:
        t = tracker(max_retry_ratio=0.5, min_calls=3)
        state = t.record_many([obs(0, True), obs(1, True)])
        self.assertEqual(state, CircuitState.CLOSED)
        self.assertEqual(t.record(obs(2, True)), CircuitState.OPEN)

    def test_zero_cooldown_goes_half_open_immediately(self) -> None:
        t = tracker(max_retry_ratio=0.0, cooldown_seconds=0.0)
        t.record(obs(0, True))
        self.assertEqual(t.snapshot(SVC, 0.0).state, CircuitState.HALF_OPEN)

    def test_snapshots_sorted_by_service_name(self) -> None:
        t = RetryBudgetTracker([cfg(service="zeta"), cfg(service="alpha")])
        names = [s.service for s in t.snapshots(0.0)]
        self.assertEqual(names, ["alpha", "zeta"])

    def test_snapshot_is_frozen_dataclass(self) -> None:
        snap = tracker().snapshot(SVC, 0.0)
        self.assertIsInstance(snap, BudgetSnapshot)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.state = CircuitState.OPEN  # type: ignore[misc]

    def test_services_are_independent(self) -> None:
        t = RetryBudgetTracker([cfg(service="a"), cfg(service="b")])
        t.record(CallObservation("a", 0.0, True))
        self.assertEqual(t.snapshot("a", 0.0).state, CircuitState.OPEN)
        self.assertEqual(t.snapshot("b", 0.0).state, CircuitState.CLOSED)


class TestEdgeCases(unittest.TestCase):
    def test_empty_config_list_allowed(self) -> None:
        t = RetryBudgetTracker([])
        self.assertEqual(t.snapshots(0.0), ())

    def test_empty_observations_return_none(self) -> None:
        self.assertIsNone(tracker().record_many([]))

    def test_max_ratio_zero_trips_on_first_retry(self) -> None:
        t = tracker(max_retry_ratio=0.0)
        t.record(obs(0))
        self.assertEqual(t.record(obs(1, True)), CircuitState.OPEN)

    def test_max_ratio_one_never_trips(self) -> None:
        t = tracker(max_retry_ratio=1.0)
        self.assertEqual(t.record_many([obs(0, True), obs(1, True)]), CircuitState.CLOSED)

    def test_same_timestamp_allowed(self) -> None:
        t = tracker(max_retry_ratio=1.0)
        t.record(obs(5.0))
        t.record(obs(5.0, True))
        self.assertEqual(t.snapshot(SVC, 5.0).window_attempts, 2)

    def test_int_timestamps_and_ratio_accepted(self) -> None:
        t = tracker(max_retry_ratio=1, window_seconds=10)
        t.record(CallObservation(SVC, 0, False))
        self.assertEqual(t.snapshot(SVC, 1).window_attempts, 1)

    def test_negative_timestamps_allowed(self) -> None:
        t = tracker(max_retry_ratio=1.0)
        t.record(obs(-3.0, True))
        self.assertEqual(t.snapshot(SVC, -1.0).window_retries, 1)

    def test_clock_regression_raises(self) -> None:
        t = tracker()
        t.record(obs(5.0))
        with self.assertRaises(ValueError):
            t.record(obs(4.0))
        with self.assertRaises(ValueError):
            t.snapshot(SVC, 4.0)

    def test_same_inputs_same_output(self) -> None:
        def run():
            t = tracker(max_retry_ratio=0.4, min_calls=2)
            seq = [obs(0), obs(1, True), obs(2, True), obs(9, True), obs(20)]
            return [t.record(o) for o in seq], t.snapshots(20.0)
        self.assertEqual(run(), run())

    def test_snapshot_of_unrelated_service_does_not_disturb_others(self) -> None:
        t = RetryBudgetTracker([cfg(service="a"), cfg(service="b")])
        t.record(CallObservation("a", 0.0, True))
        t.snapshot("b", 100.0)
        self.assertEqual(t.snapshot("a", 0.0).state, CircuitState.OPEN)

    def test_observation_is_hashable_and_comparable(self) -> None:
        self.assertEqual(obs(1.0, True), obs(1.0, True))
        self.assertEqual(len({obs(1.0), obs(1.0)}), 1)


class TestInvalidInput(unittest.TestCase):
    def test_config_rejects_empty_service(self) -> None:
        with self.assertRaises(ValueError):
            cfg(service="   ")

    def test_config_rejects_non_str_service(self) -> None:
        with self.assertRaises(TypeError):
            cfg(service=["x"])

    def test_config_rejects_non_positive_window(self) -> None:
        with self.assertRaises(ValueError):
            cfg(window_seconds=0)
        with self.assertRaises(ValueError):
            cfg(window_seconds=-1.0)

    def test_config_rejects_ratio_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            cfg(max_retry_ratio=1.5)
        with self.assertRaises(ValueError):
            cfg(max_retry_ratio=-0.1)

    def test_config_rejects_bool_ratio(self) -> None:
        with self.assertRaises(TypeError):
            cfg(max_retry_ratio=True)

    def test_config_rejects_non_finite_values(self) -> None:
        with self.assertRaises(ValueError):
            cfg(window_seconds=float("nan"))
        with self.assertRaises(ValueError):
            cfg(max_retry_ratio=float("inf"))
        with self.assertRaises(ValueError):
            cfg(cooldown_seconds=float("-inf"))

    def test_config_rejects_oversized_int(self) -> None:
        with self.assertRaises(ValueError):
            cfg(window_seconds=10 ** 400)

    def test_config_rejects_none_for_required_numbers(self) -> None:
        with self.assertRaises(TypeError):
            cfg(window_seconds=None)
        with self.assertRaises(TypeError):
            cfg(min_calls=None)

    def test_config_rejects_min_calls_below_one(self) -> None:
        with self.assertRaises(ValueError):
            cfg(min_calls=0)

    def test_config_rejects_bool_min_calls(self) -> None:
        with self.assertRaises(TypeError):
            cfg(min_calls=True)

    def test_config_rejects_float_min_calls(self) -> None:
        with self.assertRaises(TypeError):
            cfg(min_calls=2.0)

    def test_config_rejects_negative_cooldown(self) -> None:
        with self.assertRaises(ValueError):
            cfg(cooldown_seconds=-0.5)

    def test_observation_rejects_non_bool_retry_flag(self) -> None:
        with self.assertRaises(TypeError):
            CallObservation(SVC, 0.0, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CallObservation(SVC, 0.0, None)  # type: ignore[arg-type]

    def test_observation_rejects_bool_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            CallObservation(SVC, True, False)  # type: ignore[arg-type]

    def test_observation_rejects_list_timestamp_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            CallObservation(SVC, [1.0], False)  # type: ignore[arg-type]

    def test_observation_rejects_non_finite_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            CallObservation(SVC, float("nan"), False)

    def test_observation_rejects_oversized_int_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            CallObservation(SVC, 10 ** 400, False)

    def test_observation_rejects_empty_service(self) -> None:
        with self.assertRaises(ValueError):
            CallObservation("", 0.0, False)

    def test_observation_rejects_non_str_service(self) -> None:
        with self.assertRaises(TypeError):
            CallObservation(None, 0.0, False)  # type: ignore[arg-type]

    def test_tracker_rejects_non_iterable_configs(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetTracker("abc")  # type: ignore[arg-type]

    def test_tracker_rejects_foreign_config_items(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([{"service": SVC}])  # type: ignore[list-item]

    def test_tracker_rejects_duplicate_services(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([cfg(), cfg()])

    def test_record_rejects_non_observation(self) -> None:
        with self.assertRaises(TypeError):
            tracker().record({"service": SVC, "timestamp": 0.0, "is_retry": False})  # type: ignore[arg-type]

    def test_record_rejects_unknown_service(self) -> None:
        with self.assertRaises(ValueError):
            tracker().record(obs(0.0, service="unknown"))

    def test_record_many_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            tracker().record_many(None)  # type: ignore[arg-type]

    def test_record_many_rejects_bad_item_midway(self) -> None:
        t = tracker()
        with self.assertRaises(TypeError):
            t.record_many([obs(0.0), "oops"])  # type: ignore[list-item]

    def test_snapshot_rejects_unknown_service(self) -> None:
        with self.assertRaises(ValueError):
            tracker().snapshot("nope", 0.0)

    def test_snapshot_rejects_non_str_service(self) -> None:
        with self.assertRaises(TypeError):
            tracker().snapshot(42, 0.0)  # type: ignore[arg-type]

    def test_snapshot_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            tracker().snapshot(SVC, "0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker().snapshot(SVC, float("nan"))
        with self.assertRaises(ValueError):
            tracker().snapshot(SVC, 10 ** 400)

    def test_may_retry_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            tracker().may_retry(SVC, None)  # type: ignore[arg-type]

    def test_snapshots_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            tracker().snapshots([])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
