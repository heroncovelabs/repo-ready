import dataclasses
import unittest

from repo_ready.d29a_retry_budget_167 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    CircuitReplay,
    RetryObservation,
    ServiceBudget,
    replay_all,
    replay_circuit,
)


def obs(service: str, ts: float, retry: bool = False) -> RetryObservation:
    return RetryObservation(service=service, timestamp=ts, is_retry=retry)


def budget(**overrides) -> ServiceBudget:
    values = dict(
        service="api",
        max_retry_ratio=0.5,
        window_seconds=10,
        min_attempts=1,
        cooldown_seconds=0,
    )
    values.update(overrides)
    return ServiceBudget(**values)


class TestRetryObservation(unittest.TestCase):
    def test_valid_record(self) -> None:
        item = obs("api", 1.5, True)
        self.assertEqual((item.service, item.timestamp, item.is_retry), ("api", 1.5, True))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            obs("api", 1).timestamp = 2  # type: ignore[misc]

    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation(service=None, timestamp=1, is_retry=False)  # type: ignore[arg-type]

    def test_service_must_not_be_list(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation(service=["api"], timestamp=1, is_retry=False)  # type: ignore[arg-type]

    def test_service_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            obs("   ", 1)

    def test_timestamp_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation(service="api", timestamp=True, is_retry=False)  # type: ignore[arg-type]

    def test_timestamp_rejects_str(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation(service="api", timestamp="1", is_retry=False)  # type: ignore[arg-type]

    def test_timestamp_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", -0.1)

    def test_timestamp_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", float("nan"))

    def test_timestamp_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", float("inf"))

    def test_timestamp_rejects_huge_int(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", 10**400)

    def test_is_retry_must_be_bool(self) -> None:
        for bad in (1, 0, None, "yes", []):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    RetryObservation(service="api", timestamp=1, is_retry=bad)  # type: ignore[arg-type]


class TestServiceBudget(unittest.TestCase):
    def test_defaults(self) -> None:
        b = ServiceBudget(service="api", max_retry_ratio=0, window_seconds=1)
        self.assertEqual((b.min_attempts, b.cooldown_seconds), (1, 0.0))

    def test_ratio_bounds_inclusive(self) -> None:
        self.assertEqual(budget(max_retry_ratio=0).max_retry_ratio, 0)
        self.assertEqual(budget(max_retry_ratio=1).max_retry_ratio, 1)

    def test_ratio_out_of_range(self) -> None:
        for bad in (-0.01, 1.01):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    budget(max_retry_ratio=bad)

    def test_ratio_rejects_bool_and_str(self) -> None:
        for bad in (True, "0.5"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    budget(max_retry_ratio=bad)

    def test_ratio_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            budget(max_retry_ratio=float("nan"))

    def test_window_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=0)
        with self.assertRaises(ValueError):
            budget(window_seconds=-5)

    def test_window_rejects_huge_int(self) -> None:
        with self.assertRaises(ValueError):
            budget(window_seconds=10**400)

    def test_window_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            budget(window_seconds=True)

    def test_min_attempts_must_be_int_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_attempts=0)
        with self.assertRaises(TypeError):
            budget(min_attempts=1.0)
        with self.assertRaises(TypeError):
            budget(min_attempts=True)

    def test_cooldown_must_be_non_negative(self) -> None:
        with self.assertRaises(ValueError):
            budget(cooldown_seconds=-1)
        with self.assertRaises(TypeError):
            budget(cooldown_seconds=None)

    def test_service_validated(self) -> None:
        with self.assertRaises(ValueError):
            budget(service="")


class TestReplayCircuit(unittest.TestCase):
    def test_empty_input_is_closed_and_quiet(self) -> None:
        result = replay_circuit([], budget())
        self.assertIsInstance(result, CircuitReplay)
        self.assertEqual(result.final_state, CIRCUIT_CLOSED)
        self.assertEqual(result.samples, ())
        self.assertEqual(result.transitions, ())

    def test_generator_input_accepted(self) -> None:
        result = replay_circuit((obs("api", t) for t in (1, 2)), budget())
        self.assertEqual(len(result.samples), 2)

    def test_opens_when_ratio_exceeds_budget(self) -> None:
        items = [obs("api", 1), obs("api", 2, True), obs("api", 3, True)]
        result = replay_circuit(items, budget(max_retry_ratio=0.5))
        self.assertEqual(result.final_state, CIRCUIT_OPEN)
        self.assertEqual(len(result.transitions), 1)
        t = result.transitions[0]
        self.assertEqual((t.state, t.timestamp), (CIRCUIT_OPEN, 3))
        self.assertEqual((t.attempts, t.retries), (3, 2))
        self.assertAlmostEqual(t.ratio, 2 / 3)

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        items = [obs("api", 1), obs("api", 2, True)]
        result = replay_circuit(items, budget(max_retry_ratio=0.5))
        self.assertEqual(result.final_state, CIRCUIT_CLOSED)
        self.assertEqual(result.transitions, ())

    def test_min_attempts_blocks_early_open(self) -> None:
        items = [obs("api", 1, True)]
        result = replay_circuit(items, budget(max_retry_ratio=0.5, min_attempts=2))
        self.assertEqual(result.final_state, CIRCUIT_CLOSED)
        items.append(obs("api", 2, True))
        result = replay_circuit(items, budget(max_retry_ratio=0.5, min_attempts=2))
        self.assertEqual(result.final_state, CIRCUIT_OPEN)

    def test_window_evicts_old_observations(self) -> None:
        # Retry at t=0 falls out of the 10 s window at t=10 (start exclusive).
        items = [obs("api", 0, True), obs("api", 10), obs("api", 11)]
        result = replay_circuit(
            items, budget(max_retry_ratio=0.4, window_seconds=10, min_attempts=2)
        )
        self.assertEqual(result.samples[0].attempts, 1)
        self.assertEqual(result.samples[1].attempts, 1)
        self.assertEqual(result.samples[1].retries, 0)
        self.assertEqual(result.samples[2].attempts, 2)
        self.assertEqual(result.samples[2].retries, 0)
        self.assertEqual(result.transitions, ())

    def test_retry_inside_window_still_counts_at_boundary_minus_epsilon(self) -> None:
        items = [obs("api", 0, True), obs("api", 9.999)]
        result = replay_circuit(items, budget(max_retry_ratio=0.4, window_seconds=10))
        self.assertEqual(result.samples[1].retries, 1)
        self.assertEqual(result.final_state, CIRCUIT_OPEN)

    def test_cooldown_keeps_circuit_open(self) -> None:
        items = [
            obs("api", 0, True),       # opens (1 of 1 retried)
            obs("api", 1),             # ratio 0.5, within budget, but cooling down
            obs("api", 2),             # ratio 1/3, still cooling down
        ]
        b = budget(max_retry_ratio=0.4, window_seconds=100, cooldown_seconds=5)
        result = replay_circuit(items, b)
        self.assertEqual([s.state for s in result.samples], ["open", "open", "open"])
        self.assertEqual(len(result.transitions), 1)

    def test_closes_after_cooldown_when_within_budget(self) -> None:
        items = [
            obs("api", 0, True),
            obs("api", 5),   # cooldown elapsed (5 >= 5) and ratio 0.5 > 0.4: stays open
            obs("api", 6),   # ratio 1/3 within budget -> closes
        ]
        b = budget(max_retry_ratio=0.4, window_seconds=100, cooldown_seconds=5)
        result = replay_circuit(items, b)
        self.assertEqual([s.state for s in result.samples], ["open", "open", "closed"])
        self.assertEqual([t.state for t in result.transitions], ["open", "closed"])
        self.assertEqual(result.transitions[1].timestamp, 6)

    def test_reopens_after_closing(self) -> None:
        items = [
            obs("api", 0, True),
            obs("api", 1),
            obs("api", 2),
            obs("api", 3, True),
            obs("api", 4, True),
        ]
        b = budget(max_retry_ratio=0.5, window_seconds=100)
        result = replay_circuit(items, b)
        self.assertEqual(
            [t.state for t in result.transitions],
            ["open", "closed", "open"],
        )

    def test_equal_timestamps_applied_in_input_order(self) -> None:
        forward = replay_circuit([obs("api", 1, True), obs("api", 1)], budget())
        backward = replay_circuit([obs("api", 1), obs("api", 1, True)], budget())
        self.assertEqual(forward.samples[0].retries, 1)
        self.assertEqual(backward.samples[0].retries, 0)

    def test_unsorted_input_is_ordered_by_timestamp(self) -> None:
        shuffled = [obs("api", 3, True), obs("api", 1), obs("api", 2)]
        ordered = [obs("api", 1), obs("api", 2), obs("api", 3, True)]
        self.assertEqual(
            replay_circuit(shuffled, budget()).samples,
            replay_circuit(ordered, budget()).samples,
        )

    def test_same_input_gives_same_result(self) -> None:
        items = [obs("api", t, t % 3 == 0) for t in range(20)]
        self.assertEqual(replay_circuit(items, budget()), replay_circuit(items, budget()))

    def test_zero_budget_opens_on_first_retry(self) -> None:
        result = replay_circuit([obs("api", 1), obs("api", 2, True)], budget(max_retry_ratio=0))
        self.assertEqual(result.transitions[0].timestamp, 2)

    def test_one_budget_never_opens(self) -> None:
        items = [obs("api", t, True) for t in range(5)]
        result = replay_circuit(items, budget(max_retry_ratio=1))
        self.assertEqual(result.transitions, ())

    def test_rejects_foreign_service(self) -> None:
        with self.assertRaises(ValueError):
            replay_circuit([obs("db", 1)], budget(service="api"))

    def test_rejects_non_observation_items(self) -> None:
        with self.assertRaises(TypeError):
            replay_circuit([("api", 1, False)], budget())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            replay_circuit([None], budget())  # type: ignore[list-item]

    def test_rejects_bad_observations_container(self) -> None:
        with self.assertRaises(TypeError):
            replay_circuit(obs("api", 1), budget())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay_circuit("abc", budget())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay_circuit({obs("api", 1): 1}, budget())  # type: ignore[arg-type]

    def test_rejects_non_budget(self) -> None:
        with self.assertRaises(TypeError):
            replay_circuit([], {"service": "api"})  # type: ignore[arg-type]

    def test_list_element_does_not_crash_comparison(self) -> None:
        with self.assertRaises(TypeError):
            replay_circuit([[obs("api", 1)]], budget())  # type: ignore[list-item]


class TestReplayAll(unittest.TestCase):
    def test_results_sorted_by_service(self) -> None:
        budgets = [budget(service="web"), budget(service="api")]
        items = [obs("web", 1, True), obs("api", 1)]
        results = replay_all(items, budgets)
        self.assertEqual([r.service for r in results], ["api", "web"])
        self.assertEqual(results[0].final_state, CIRCUIT_CLOSED)
        self.assertEqual(results[1].final_state, CIRCUIT_OPEN)

    def test_service_without_observations_reported_closed(self) -> None:
        results = replay_all([], [budget(service="idle")])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].final_state, CIRCUIT_CLOSED)
        self.assertEqual(results[0].samples, ())

    def test_empty_budgets_with_observations_rejected(self) -> None:
        with self.assertRaises(ValueError):
            replay_all([obs("api", 1)], [])

    def test_empty_everything(self) -> None:
        self.assertEqual(replay_all([], []), ())

    def test_duplicate_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            replay_all([], [budget(), budget()])

    def test_non_budget_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_all([], [budget(), "api"])  # type: ignore[list-item]

    def test_budgets_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(TypeError):
            replay_all([], "api")  # type: ignore[arg-type]

    def test_observation_without_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            replay_all([obs("db", 1)], [budget(service="api")])

    def test_non_observation_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_all([{"service": "api"}], [budget()])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
