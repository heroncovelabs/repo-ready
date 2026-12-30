import dataclasses
import unittest

from repo_ready.d30b_retry_budget_147 import (
    CIRCUIT_STATES,
    MAX_COUNT,
    MAX_TIME,
    BudgetPolicy,
    CircuitState,
    RetryObservation,
    evaluate_retry_budgets,
)


def policy(service: str = "api", ratio: float = 0.5, window: int = 10, **kwargs: int) -> BudgetPolicy:
    return BudgetPolicy(service, ratio, window, **kwargs)


def obs(service: str, timestamp: int, requests: int, retries: int) -> RetryObservation:
    return RetryObservation(service, timestamp, requests, retries)


class TestRetryObservation(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = obs("api", 5, 10, 3)
        self.assertEqual((record.service, record.timestamp, record.requests, record.retries), ("api", 5, 10, 3))

    def test_zero_requests_and_retries_allowed(self) -> None:
        self.assertEqual(obs("api", 0, 0, 0).requests, 0)

    def test_retries_equal_requests_allowed(self) -> None:
        self.assertEqual(obs("api", 0, 4, 4).retries, 4)

    def test_retries_above_requests_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", 0, 2, 3)

    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            obs(None, 0, 1, 0)  # type: ignore[arg-type]

    def test_service_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            obs("   ", 0, 1, 0)

    def test_empty_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("", 0, 1, 0)

    def test_timestamp_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation("api", 1.0, 1, 0)  # type: ignore[arg-type]

    def test_timestamp_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation("api", True, 1, 0)  # type: ignore[arg-type]

    def test_negative_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", -1, 1, 0)

    def test_timestamp_above_max_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", MAX_TIME + 1, 1, 0)

    def test_requests_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation("api", 0, "1", 0)  # type: ignore[arg-type]

    def test_requests_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", 0, -1, 0)

    def test_requests_huge_int_rejected_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", 0, 10**400, 0)

    def test_retries_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation("api", 0, 1, 0.5)  # type: ignore[arg-type]

    def test_retries_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetryObservation("api", 0, 1, False)  # type: ignore[arg-type]

    def test_retries_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", 0, 5, -1)

    def test_retries_above_max_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            obs("api", 0, MAX_COUNT + 1, MAX_COUNT + 1)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            obs("api", 0, 1, 0).requests = 2  # type: ignore[misc]


class TestBudgetPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        budget = BudgetPolicy("api", 0.5, 10)
        self.assertEqual((budget.min_requests, budget.cooldown_seconds), (1, 0))

    def test_ratio_one_allowed(self) -> None:
        self.assertEqual(BudgetPolicy("api", 1, 10).max_retry_ratio, 1)

    def test_ratio_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            BudgetPolicy("api", "0.5", 10)  # type: ignore[arg-type]

    def test_ratio_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BudgetPolicy("api", True, 10)  # type: ignore[arg-type]

    def test_ratio_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BudgetPolicy("api", None, 10)  # type: ignore[arg-type]

    def test_ratio_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BudgetPolicy("api", 0.0, 10)

    def test_ratio_above_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BudgetPolicy("api", 1.01, 10)

    def test_ratio_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BudgetPolicy("api", float("nan"), 10)

    def test_ratio_infinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BudgetPolicy("api", float("inf"), 10)

    def test_ratio_huge_int_rejected_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            BudgetPolicy("api", 10**400, 10)

    def test_window_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BudgetPolicy("api", 0.5, 0)

    def test_window_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            BudgetPolicy("api", 0.5, 1.5)  # type: ignore[arg-type]

    def test_min_requests_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            policy(min_requests=0)

    def test_min_requests_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            policy(min_requests="2")  # type: ignore[arg-type]

    def test_cooldown_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            policy(cooldown_seconds=-1)

    def test_cooldown_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            policy(cooldown_seconds=True)

    def test_service_validated(self) -> None:
        with self.assertRaises(TypeError):
            BudgetPolicy(b"api", 0.5, 10)  # type: ignore[arg-type]


class TestEvaluateInputValidation(unittest.TestCase):
    def test_policies_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets({policy()}, [], 0)  # type: ignore[arg-type]

    def test_observations_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([policy()], None, 0)  # type: ignore[arg-type]

    def test_observations_generator_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([policy()], (o for o in []), 0)  # type: ignore[arg-type]

    def test_now_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([policy()], [], 1.0)  # type: ignore[arg-type]

    def test_now_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([policy()], [], -1)

    def test_policy_element_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([("api", 0.5, 10)], [], 0)  # type: ignore[list-item]

    def test_policy_element_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([[policy()]], [], 0)  # type: ignore[list-item]

    def test_observation_element_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([policy()], [("api", 0, 1, 0)], 0)  # type: ignore[list-item]

    def test_observation_element_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([policy()], [None], 0)  # type: ignore[list-item]

    def test_duplicate_policy_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([policy("api"), policy("api", 0.9)], [], 0)

    def test_observation_after_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([policy()], [obs("api", 11, 1, 0)], 10)

    def test_observation_after_now_rejected_even_for_unknown_service(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([policy()], [obs("other", 11, 1, 0)], 10)


class TestEvaluateBehavior(unittest.TestCase):
    def test_empty_inputs_return_empty_list(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], [], 0), [])

    def test_tuples_accepted(self) -> None:
        states = evaluate_retry_budgets((policy(),), (obs("api", 1, 2, 0),), 1)
        self.assertEqual(len(states), 1)

    def test_policy_without_observations_is_closed_and_empty(self) -> None:
        (state,) = evaluate_retry_budgets([policy("api")], [], 5)
        self.assertEqual(
            state,
            CircuitState("api", "closed", 5, 0, 0, None, None),
        )
        self.assertFalse(state.is_open)

    def test_observations_without_policy_are_ignored(self) -> None:
        (state,) = evaluate_retry_budgets([policy("api")], [obs("other", 1, 10, 10)], 5)
        self.assertEqual(state.state, "closed")
        self.assertEqual(state.window_requests, 0)

    def test_ratio_at_budget_does_not_open(self) -> None:
        states = evaluate_retry_budgets([policy(ratio=0.5)], [obs("api", 1, 10, 5)], 1)
        self.assertEqual(states[0].state, "closed")
        self.assertEqual(states[0].retry_ratio, 0.5)

    def test_ratio_above_budget_opens(self) -> None:
        states = evaluate_retry_budgets([policy(ratio=0.5)], [obs("api", 1, 10, 6)], 1)
        self.assertEqual(states[0].state, "open")
        self.assertEqual(states[0].opened_at, 1)
        self.assertTrue(states[0].is_open)

    def test_min_requests_gate_blocks_opening(self) -> None:
        states = evaluate_retry_budgets(
            [policy(ratio=0.5, min_requests=10)], [obs("api", 1, 9, 9)], 1
        )
        self.assertEqual(states[0].state, "closed")
        self.assertEqual(states[0].retry_ratio, 1.0)

    def test_min_requests_exact_count_opens(self) -> None:
        states = evaluate_retry_budgets(
            [policy(ratio=0.5, min_requests=10)], [obs("api", 1, 10, 6)], 1
        )
        self.assertEqual(states[0].state, "open")

    def test_window_slides_old_retries_drop_out(self) -> None:
        # Retries at t=1 fall out of the 10 s window at t=12, so the ratio drops.
        observations = [obs("api", 1, 10, 9), obs("api", 12, 10, 0)]
        (state,) = evaluate_retry_budgets([policy(ratio=0.5, window=10)], observations, 12)
        self.assertEqual(state.window_requests, 10)
        self.assertEqual(state.window_retries, 0)

    def test_window_boundary_is_exclusive_at_start(self) -> None:
        # Window at now=11 with size 10 is (1, 11], so the record at t=1 is excluded.
        (state,) = evaluate_retry_budgets([policy(window=10)], [obs("api", 1, 4, 4)], 11)
        self.assertEqual(state.window_requests, 0)
        self.assertIsNone(state.retry_ratio)

    def test_window_boundary_inclusive_at_now(self) -> None:
        (state,) = evaluate_retry_budgets([policy(ratio=1, window=10)], [obs("api", 1, 4, 4)], 10)
        self.assertEqual(state.window_requests, 4)

    def test_window_size_one_only_counts_current_second(self) -> None:
        observations = [obs("api", 4, 10, 0), obs("api", 5, 10, 9)]
        (state,) = evaluate_retry_budgets([policy(ratio=0.5, window=1)], observations, 5)
        self.assertEqual(state.state, "open")
        self.assertEqual(state.window_requests, 10)

    def test_same_timestamp_records_are_summed(self) -> None:
        observations = [obs("api", 3, 5, 3), obs("api", 3, 5, 3)]
        (state,) = evaluate_retry_budgets([policy(ratio=0.5)], observations, 3)
        self.assertEqual(state.window_requests, 10)
        self.assertEqual(state.window_retries, 6)
        self.assertEqual(state.state, "open")

    def test_input_order_does_not_change_result(self) -> None:
        observations = [obs("api", 2, 5, 3), obs("api", 2, 5, 0), obs("api", 1, 4, 1)]
        forward = evaluate_retry_budgets([policy(ratio=0.4)], observations, 3)
        backward = evaluate_retry_budgets([policy(ratio=0.4)], list(reversed(observations)), 3)
        self.assertEqual(forward, backward)

    def test_output_sorted_by_service(self) -> None:
        policies = [policy("zeta"), policy("alpha"), policy("mid")]
        states = evaluate_retry_budgets(policies, [], 0)
        self.assertEqual([s.service for s in states], ["alpha", "mid", "zeta"])

    def test_policies_evaluated_independently(self) -> None:
        policies = [policy("a", ratio=0.5), policy("b", ratio=0.5)]
        observations = [obs("a", 1, 10, 9), obs("b", 1, 10, 1)]
        states = {s.service: s.state for s in evaluate_retry_budgets(policies, observations, 1)}
        self.assertEqual(states, {"a": "open", "b": "closed"})

    def test_open_circuit_ignores_new_observations(self) -> None:
        observations = [obs("api", 1, 10, 10), obs("api", 2, 100, 0)]
        (state,) = evaluate_retry_budgets([policy(ratio=0.5, cooldown_seconds=100)], observations, 2)
        self.assertEqual(state.state, "open")
        self.assertEqual(state.opened_at, 1)
        self.assertEqual(state.window_requests, 10)

    def test_cooldown_keeps_circuit_open_until_expiry(self) -> None:
        observations = [obs("api", 1, 10, 10)]
        budget = policy(ratio=0.5, cooldown_seconds=5)
        self.assertEqual(evaluate_retry_budgets([budget], observations, 5)[0].state, "open")
        self.assertEqual(evaluate_retry_budgets([budget], observations, 6)[0].state, "closed")

    def test_cooldown_expiry_exact_second_closes(self) -> None:
        observations = [obs("api", 1, 10, 10)]
        budget = policy(ratio=0.5, cooldown_seconds=5)
        (state,) = evaluate_retry_budgets([budget], observations, 6)
        self.assertEqual(state.state, "closed")
        self.assertIsNone(state.opened_at)

    def test_closed_window_starts_empty_after_cooldown(self) -> None:
        # Old retries from the open period must not re-trip the circuit after cooldown.
        observations = [obs("api", 1, 10, 10), obs("api", 7, 10, 0)]
        (state,) = evaluate_retry_budgets([policy(ratio=0.5, window=100, cooldown_seconds=5)], observations, 7)
        self.assertEqual(state.state, "closed")
        self.assertEqual(state.window_requests, 10)
        self.assertEqual(state.window_retries, 0)

    def test_circuit_reopens_on_new_overload_after_cooldown(self) -> None:
        observations = [obs("api", 1, 10, 10), obs("api", 7, 10, 10)]
        (state,) = evaluate_retry_budgets([policy(ratio=0.5, window=100, cooldown_seconds=5)], observations, 7)
        self.assertEqual(state.state, "open")
        self.assertEqual(state.opened_at, 7)

    def test_zero_cooldown_closes_on_next_second(self) -> None:
        observations = [obs("api", 1, 10, 10), obs("api", 2, 10, 0)]
        (state,) = evaluate_retry_budgets([policy(ratio=0.5, window=100, cooldown_seconds=0)], observations, 2)
        self.assertEqual(state.state, "closed")

    def test_retry_ratio_none_when_window_empty(self) -> None:
        (state,) = evaluate_retry_budgets([policy()], [obs("api", 0, 0, 0)], 0)
        self.assertIsNone(state.retry_ratio)

    def test_retry_ratio_value(self) -> None:
        (state,) = evaluate_retry_budgets([policy(ratio=1)], [obs("api", 0, 4, 1)], 0)
        self.assertEqual(state.retry_ratio, 0.25)

    def test_ratio_one_never_opens(self) -> None:
        (state,) = evaluate_retry_budgets([policy(ratio=1)], [obs("api", 0, 4, 4)], 0)
        self.assertEqual(state.state, "closed")

    def test_open_state_reports_window_that_tripped(self) -> None:
        (state,) = evaluate_retry_budgets([policy(ratio=0.5, window=100, cooldown_seconds=50)], [obs("api", 3, 4, 4)], 4)
        self.assertEqual(state.state, "open")
        self.assertEqual(state.window_requests, 4)
        self.assertEqual(state.window_retries, 4)

    def test_boundary_now_zero_and_max(self) -> None:
        (state,) = evaluate_retry_budgets([policy()], [obs("api", MAX_TIME, 1, 1)], MAX_TIME)
        self.assertEqual(state.evaluated_at, MAX_TIME)
        self.assertEqual(state.state, "open")

    def test_results_are_circuit_states(self) -> None:
        (state,) = evaluate_retry_budgets([policy()], [], 0)
        self.assertIsInstance(state, CircuitState)
        self.assertIn(state.state, CIRCUIT_STATES)


if __name__ == "__main__":
    unittest.main()
