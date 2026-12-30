import dataclasses
import unittest

from repo_ready.d30a_retry_budget_027 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    CircuitTransition,
    RetryBudgetTracker,
    RetryObservation,
    ServiceBudget,
    evaluate_retry_budget,
)


def obs(service: str, ts: float, retry: bool = False) -> RetryObservation:
    return RetryObservation(service=service, timestamp=ts, is_retry=retry)


def budget(service: str = "api", ratio: float = 0.5, window: float = 10.0,
           min_requests: int = 1) -> ServiceBudget:
    return ServiceBudget(
        service=service,
        max_retry_ratio=ratio,
        window_seconds=window,
        min_requests=min_requests,
    )


class TestHappyPath(unittest.TestCase):
    def test_ratio_and_counts_inside_window(self) -> None:
        observations = [obs("api", 1), obs("api", 2, True), obs("api", 3), obs("api", 4, True)]
        (status,) = evaluate_retry_budget(observations, [budget(ratio=0.5)], now=5)
        self.assertEqual(status.requests, 4)
        self.assertEqual(status.retries, 2)
        self.assertEqual(status.retry_ratio, 0.5)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)
        self.assertFalse(status.is_open)

    def test_ratio_above_budget_opens_circuit(self) -> None:
        observations = [obs("api", 1, True), obs("api", 2, True), obs("api", 3)]
        (status,) = evaluate_retry_budget(observations, [budget(ratio=0.5)], now=4)
        self.assertAlmostEqual(status.retry_ratio, 2 / 3)
        self.assertEqual(status.circuit, CIRCUIT_OPEN)
        self.assertTrue(status.is_open)

    def test_old_observations_slide_out_of_window(self) -> None:
        observations = [obs("api", 1, True), obs("api", 2, True), obs("api", 15)]
        (status,) = evaluate_retry_budget(observations, [budget(ratio=0.5, window=10)], now=16)
        self.assertEqual(status.requests, 1)
        self.assertEqual(status.retries, 0)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)

    def test_window_is_half_open_at_both_ends(self) -> None:
        # window (now - 10, now] = (5, 15]
        observations = [obs("api", 5, True), obs("api", 15), obs("api", 5.5)]
        (status,) = evaluate_retry_budget(observations, [budget(window=10)], now=15)
        self.assertEqual(status.requests, 2)
        self.assertEqual(status.retries, 0)

    def test_future_observations_are_excluded(self) -> None:
        observations = [obs("api", 1), obs("api", 20, True)]
        (status,) = evaluate_retry_budget(observations, [budget()], now=5)
        self.assertEqual(status.requests, 1)
        self.assertEqual(status.retries, 0)

    def test_min_requests_gates_opening(self) -> None:
        observations = [obs("api", 1, True)]
        (status,) = evaluate_retry_budget(observations, [budget(min_requests=2)], now=2)
        self.assertEqual(status.retry_ratio, 1.0)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        observations = [obs("api", 1, True), obs("api", 2)]
        (status,) = evaluate_retry_budget(observations, [budget(ratio=0.5)], now=3)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)

    def test_budget_ratio_of_one_never_opens(self) -> None:
        observations = [obs("api", 1, True), obs("api", 2, True)]
        (status,) = evaluate_retry_budget(observations, [budget(ratio=1.0)], now=3)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)

    def test_services_are_isolated(self) -> None:
        observations = [obs("a", 1, True), obs("b", 1), obs("b", 2)]
        statuses = evaluate_retry_budget(observations, [budget("a"), budget("b")], now=3)
        by_name = {s.service: s for s in statuses}
        self.assertEqual(by_name["a"].circuit, CIRCUIT_OPEN)
        self.assertEqual(by_name["b"].circuit, CIRCUIT_CLOSED)
        self.assertEqual(by_name["b"].requests, 2)

    def test_observations_for_unbudgeted_service_are_ignored(self) -> None:
        observations = [obs("ghost", 1, True)]
        (status,) = evaluate_retry_budget(observations, [budget("api")], now=2)
        self.assertEqual(status.requests, 0)
        self.assertEqual(status.retry_ratio, 0.0)


class TestDeterminism(unittest.TestCase):
    def test_statuses_sorted_by_service_name(self) -> None:
        budgets = [budget("zeta"), budget("alpha"), budget("mid")]
        statuses = evaluate_retry_budget([], budgets, now=1)
        self.assertEqual([s.service for s in statuses], ["alpha", "mid", "zeta"])

    def test_order_of_observations_does_not_change_result(self) -> None:
        items = [obs("api", 1, True), obs("api", 2), obs("api", 3, True)]
        first = evaluate_retry_budget(items, [budget()], now=4)
        second = evaluate_retry_budget(list(reversed(items)), [budget()], now=4)
        self.assertEqual(first, second)

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budget([], [], now=0), ())
        (status,) = evaluate_retry_budget([], [budget()], now=0)
        self.assertEqual(status.requests, 0)
        self.assertEqual(status.retry_ratio, 0.0)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)

    def test_accepts_generators(self) -> None:
        statuses = evaluate_retry_budget(
            (o for o in [obs("api", 1)]), (b for b in [budget()]), now=2
        )
        self.assertEqual(statuses[0].requests, 1)


class TestTracker(unittest.TestCase):
    def test_transition_recorded_on_open(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5)])
        tracker.record(obs("api", 1, True))
        tracker.evaluate(now=1)
        self.assertEqual(tracker.state("api"), CIRCUIT_OPEN)
        self.assertEqual(
            tracker.transitions,
            (CircuitTransition("api", 1.0, CIRCUIT_CLOSED, CIRCUIT_OPEN),),
        )

    def test_no_transition_when_state_unchanged(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(obs("api", 1))
        tracker.evaluate(now=2)
        tracker.evaluate(now=3)
        self.assertEqual(tracker.transitions, ())

    def test_circuit_closes_when_retries_slide_out(self) -> None:
        tracker = RetryBudgetTracker([budget(ratio=0.5, window=10)])
        tracker.record(obs("api", 1, True))
        tracker.evaluate(now=2)
        tracker.record(obs("api", 20))
        (status,) = tracker.evaluate(now=20)
        self.assertEqual(status.circuit, CIRCUIT_CLOSED)
        self.assertEqual(
            [(t.previous, t.current) for t in tracker.transitions],
            [(CIRCUIT_CLOSED, CIRCUIT_OPEN), (CIRCUIT_OPEN, CIRCUIT_CLOSED)],
        )

    def test_transitions_ordered_by_service_name(self) -> None:
        tracker = RetryBudgetTracker([budget("b"), budget("a")])
        tracker.record(obs("a", 1, True))
        tracker.record(obs("b", 1, True))
        tracker.evaluate(now=1)
        self.assertEqual([t.service for t in tracker.transitions], ["a", "b"])

    def test_record_rejects_unknown_service(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            tracker.record(obs("other", 1))

    def test_record_rejects_non_observation(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(TypeError):
            tracker.record(("api", 1.0, False))  # type: ignore[arg-type]

    def test_state_rejects_unknown_service(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            tracker.state("other")

    def test_state_rejects_blank_service(self) -> None:
        tracker = RetryBudgetTracker([budget("api")])
        with self.assertRaises(ValueError):
            tracker.state("  ")

    def test_duplicate_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("api"), budget("api", ratio=0.1)])

    def test_budget_item_must_be_service_budget(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([{"service": "api"}])  # type: ignore[list-item]

    def test_transitions_property_is_a_copy(self) -> None:
        tracker = RetryBudgetTracker([budget()])
        tracker.record(obs("api", 1, True))
        tracker.evaluate(now=1)
        self.assertIsInstance(tracker.transitions, tuple)


class TestObservationValidation(unittest.TestCase):
    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            obs(["api"], 1)  # type: ignore[arg-type]

    def test_service_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            obs("   ", 1)

    def test_timestamp_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            obs("api", "1")  # type: ignore[arg-type]

    def test_timestamp_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            obs("api", True)  # type: ignore[arg-type]

    def test_timestamp_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", float("nan"))

    def test_timestamp_infinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", float("inf"))

    def test_timestamp_huge_int_rejected_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", 10 ** 400)

    def test_is_retry_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation("api", 1.0, 1)  # type: ignore[arg-type]

    def test_is_retry_list_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation("api", 1.0, [True])  # type: ignore[arg-type]

    def test_int_timestamp_is_normalised_to_float(self) -> None:
        self.assertIsInstance(obs("api", 3).timestamp, float)

    def test_observation_is_frozen(self) -> None:
        item = obs("api", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.timestamp = 2.0  # type: ignore[misc]


class TestBudgetValidation(unittest.TestCase):
    def test_ratio_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(ratio=0.0)

    def test_ratio_above_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(ratio=1.5)

    def test_ratio_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(ratio=-0.1)

    def test_ratio_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(ratio=float("nan"))

    def test_ratio_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            budget(ratio="0.5")  # type: ignore[arg-type]

    def test_ratio_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(ratio=True)  # type: ignore[arg-type]

    def test_window_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=0)

    def test_window_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=-1)

    def test_window_infinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=float("inf"))

    def test_window_huge_int_rejected_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=10 ** 400)

    def test_window_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            budget(window=None)  # type: ignore[arg-type]

    def test_min_requests_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_requests=0)

    def test_min_requests_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_requests=1.0)  # type: ignore[arg-type]

    def test_min_requests_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_requests=True)  # type: ignore[arg-type]

    def test_service_blank_rejected(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="")

    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=None)  # type: ignore[arg-type]


class TestFunctionValidation(unittest.TestCase):
    def test_now_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget([], [budget()], now="1")  # type: ignore[arg-type]

    def test_now_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget([], [budget()], now=float("nan"))

    def test_now_huge_int_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget([], [budget()], now=10 ** 400)

    def test_observations_must_be_observations(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget([["api", 1.0, False]], [budget()], now=1)  # type: ignore[list-item]

    def test_budgets_must_be_budgets(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget([], [("api", 0.5, 10.0)], now=1)  # type: ignore[list-item]

    def test_duplicate_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budget([], [budget("api"), budget("api")], now=1)

    def test_non_iterable_observations_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget(None, [budget()], now=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
