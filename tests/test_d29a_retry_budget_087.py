import dataclasses
import unittest

from repo_ready.d29a_retry_budget_087 import (
    RetryBudgetError,
    RetryBudgetPolicy,
    RetrySample,
    ServiceRetryStatus,
    evaluate_retry_budgets,
)


def policy(service="svc", budget=0.2, window=60, min_attempts=1):
    return RetryBudgetPolicy(
        service=service, budget_ratio=budget, window_seconds=window, min_attempts=min_attempts
    )


def sample(service="svc", timestamp=100, attempts=10, retries=0):
    return RetrySample(service=service, timestamp=timestamp, attempts=attempts, retries=retries)


def one(policies, samples, now=100, previous=None):
    result = evaluate_retry_budgets(policies, samples, now, previous)
    assert len(result) == 1
    return result[0]


class HappyPathTests(unittest.TestCase):
    def test_closed_when_ratio_within_budget(self):
        status = one([policy(budget=0.2)], [sample(attempts=10, retries=2)])
        self.assertEqual(status.state, "closed")
        self.assertEqual(status.window_attempts, 10)
        self.assertEqual(status.window_retries, 2)
        self.assertAlmostEqual(status.retry_ratio, 0.2)
        self.assertIsNone(status.transition)

    def test_open_when_ratio_exceeds_budget(self):
        status = one([policy(budget=0.2)], [sample(attempts=10, retries=3)])
        self.assertEqual(status.state, "open")
        self.assertAlmostEqual(status.retry_ratio, 0.3)

    def test_sums_samples_inside_window(self):
        samples = [
            sample(timestamp=50, attempts=10, retries=5),
            sample(timestamp=70, attempts=10, retries=1),
            sample(timestamp=100, attempts=20, retries=2),
        ]
        status = one([policy(budget=0.2, window=60)], samples)
        self.assertEqual(status.window_attempts, 40)
        self.assertEqual(status.window_retries, 8)
        self.assertEqual(status.state, "closed")

    def test_result_is_frozen_dataclass(self):
        status = one([policy()], [sample()])
        self.assertIsInstance(status, ServiceRetryStatus)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            status.state = "open"

    def test_policy_fields_are_echoed(self):
        status = one([policy(budget=0.5, window=30)], [])
        self.assertEqual(status.budget_ratio, 0.5)
        self.assertEqual(status.window_seconds, 30)


class WindowBoundaryTests(unittest.TestCase):
    def test_sample_at_window_start_is_excluded(self):
        # window (40, 100] for now=100, window=60: timestamp 40 is excluded.
        status = one([policy(window=60)], [sample(timestamp=40, attempts=10, retries=9)], now=100)
        self.assertEqual(status.window_attempts, 0)
        self.assertEqual(status.state, "closed")

    def test_sample_just_inside_window_start_is_included(self):
        status = one([policy(window=60)], [sample(timestamp=41, attempts=10, retries=9)], now=100)
        self.assertEqual(status.window_attempts, 10)
        self.assertEqual(status.state, "open")

    def test_sample_at_now_is_included(self):
        status = one([policy(window=60)], [sample(timestamp=100, attempts=4, retries=4)], now=100)
        self.assertEqual(status.window_attempts, 4)

    def test_window_of_one_second(self):
        status = one([policy(window=1)], [sample(timestamp=100, attempts=5, retries=5)], now=100)
        self.assertEqual(status.window_attempts, 5)
        status = one([policy(window=1)], [sample(timestamp=99, attempts=5, retries=5)], now=100)
        self.assertEqual(status.window_attempts, 0)

    def test_timestamp_zero_and_now_zero(self):
        status = one([policy(window=10)], [sample(timestamp=0, attempts=2, retries=0)], now=0)
        self.assertEqual(status.window_attempts, 2)

    def test_window_larger_than_now_keeps_all_samples(self):
        status = one([policy(window=10**12)], [sample(timestamp=0, attempts=3, retries=1)], now=5)
        self.assertEqual(status.window_attempts, 3)


class CircuitBoundaryTests(unittest.TestCase):
    def test_ratio_equal_to_budget_stays_closed(self):
        status = one([policy(budget=0.5)], [sample(attempts=4, retries=2)])
        self.assertEqual(status.state, "closed")

    def test_ratio_just_above_budget_opens(self):
        status = one([policy(budget=0.5)], [sample(attempts=4, retries=3)])
        self.assertEqual(status.state, "open")

    def test_budget_zero_opens_on_any_retry(self):
        self.assertEqual(one([policy(budget=0)], [sample(attempts=10, retries=1)]).state, "open")
        self.assertEqual(one([policy(budget=0)], [sample(attempts=10, retries=0)]).state, "closed")

    def test_budget_one_never_opens(self):
        status = one([policy(budget=1)], [sample(attempts=10, retries=10)])
        self.assertEqual(status.state, "closed")

    def test_min_attempts_gates_enforcement(self):
        status = one([policy(budget=0.1, min_attempts=10)], [sample(attempts=9, retries=9)])
        self.assertEqual(status.state, "closed")
        status = one([policy(budget=0.1, min_attempts=10)], [sample(attempts=10, retries=9)])
        self.assertEqual(status.state, "open")

    def test_min_attempts_counts_window_not_single_sample(self):
        samples = [sample(timestamp=90, attempts=5, retries=5), sample(timestamp=95, attempts=5, retries=5)]
        status = one([policy(budget=0.5, min_attempts=10)], samples)
        self.assertEqual(status.state, "open")


class EmptyInputTests(unittest.TestCase):
    def test_no_policies_returns_empty_list(self):
        self.assertEqual(evaluate_retry_budgets([], [], 100), [])

    def test_sample_without_policy_is_rejected(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([], [sample()], 100)

    def test_no_samples_is_closed_with_no_ratio(self):
        status = one([policy()], [])
        self.assertEqual(status.window_attempts, 0)
        self.assertIsNone(status.retry_ratio)
        self.assertEqual(status.state, "closed")

    def test_zero_attempts_sample_has_no_ratio(self):
        status = one([policy()], [sample(attempts=0, retries=0)])
        self.assertIsNone(status.retry_ratio)
        self.assertEqual(status.state, "closed")

    def test_generators_are_accepted(self):
        result = evaluate_retry_budgets((p for p in [policy()]), (s for s in [sample()]), 100)
        self.assertEqual(len(result), 1)

    def test_samples_outside_window_are_ignored_but_validated_for_service(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], [sample(service="other")], 100)


class OrderingTests(unittest.TestCase):
    def test_sorted_by_service_name(self):
        result = evaluate_retry_budgets(
            [policy("zeta"), policy("alpha"), policy("mid")],
            [sample("zeta"), sample("alpha"), sample("mid")],
            100,
        )
        self.assertEqual([s.service for s in result], ["alpha", "mid", "zeta"])

    def test_input_order_does_not_change_output(self):
        p = [policy("b"), policy("a")]
        s = [sample("a", attempts=5, retries=5), sample("b", attempts=5, retries=0)]
        first = evaluate_retry_budgets(p, s, 100)
        second = evaluate_retry_budgets(list(reversed(p)), list(reversed(s)), 100)
        self.assertEqual(first, second)

    def test_sample_order_does_not_change_totals(self):
        s = [sample(timestamp=60, attempts=3, retries=1), sample(timestamp=80, attempts=7, retries=2)]
        self.assertEqual(
            one([policy()], s).window_retries, one([policy()], list(reversed(s))).window_retries
        )


class TransitionTests(unittest.TestCase):
    def test_closed_to_open_reports_opened(self):
        status = one([policy(budget=0.1)], [sample(attempts=10, retries=5)], previous={"svc": "closed"})
        self.assertEqual(status.transition, "opened")

    def test_open_to_closed_reports_closed(self):
        status = one([policy(budget=0.1)], [sample(attempts=10, retries=0)], previous={"svc": "open"})
        self.assertEqual(status.transition, "closed")

    def test_no_change_reports_none(self):
        status = one([policy(budget=0.1)], [sample(attempts=10, retries=5)], previous={"svc": "open"})
        self.assertIsNone(status.transition)

    def test_missing_previous_state_reports_none(self):
        status = one([policy(budget=0.1)], [sample(attempts=10, retries=5)], previous={"other": "closed"})
        self.assertIsNone(status.transition)

    def test_empty_previous_mapping_accepted(self):
        status = one([policy(budget=0.1)], [sample(attempts=10, retries=5)], previous={})
        self.assertIsNone(status.transition)

    def test_transition_is_deterministic_across_calls(self):
        args = ([policy(budget=0.1)], [sample(attempts=10, retries=5)], 100, {"svc": "closed"})
        self.assertEqual(one(*args), one(*args))


class ValidationPolicyTests(unittest.TestCase):
    def test_service_must_be_str(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service=1, budget_ratio=0.1, window_seconds=1)

    def test_service_must_not_be_blank(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="   ", budget_ratio=0.1, window_seconds=1)

    def test_budget_must_not_be_bool(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=True, window_seconds=1)

    def test_budget_must_not_be_str(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio="0.1", window_seconds=1)

    def test_budget_above_one_rejected(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=1.0001, window_seconds=1)

    def test_budget_negative_rejected(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=-0.0001, window_seconds=1)

    def test_budget_nan_rejected(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=float("nan"), window_seconds=1)

    def test_budget_infinite_rejected(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=float("inf"), window_seconds=1)

    def test_budget_huge_int_rejected_without_overflow(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=10**400, window_seconds=1)

    def test_budget_int_zero_and_one_accepted(self):
        self.assertEqual(RetryBudgetPolicy(service="s", budget_ratio=0, window_seconds=1).budget_ratio, 0.0)
        self.assertEqual(RetryBudgetPolicy(service="s", budget_ratio=1, window_seconds=1).budget_ratio, 1.0)

    def test_budget_boundaries_accepted(self):
        self.assertEqual(RetryBudgetPolicy(service="s", budget_ratio=0.0, window_seconds=1).budget_ratio, 0.0)
        self.assertEqual(RetryBudgetPolicy(service="s", budget_ratio=1.0, window_seconds=1).budget_ratio, 1.0)

    def test_window_must_be_positive_int(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=0.1, window_seconds=0)

    def test_window_must_not_be_float(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=0.1, window_seconds=60.0)

    def test_window_must_not_be_bool(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=0.1, window_seconds=True)

    def test_min_attempts_must_be_at_least_one(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=0.1, window_seconds=1, min_attempts=0)

    def test_min_attempts_must_be_int(self):
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy(service="s", budget_ratio=0.1, window_seconds=1, min_attempts="3")

    def test_policy_is_frozen(self):
        p = policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.budget_ratio = 0.9


class ValidationSampleTests(unittest.TestCase):
    def test_service_must_be_str(self):
        with self.assertRaises(RetryBudgetError):
            RetrySample(service=None, timestamp=0, attempts=1, retries=0)

    def test_timestamp_must_be_non_negative_int(self):
        with self.assertRaises(RetryBudgetError):
            RetrySample(service="s", timestamp=-1, attempts=1, retries=0)
        with self.assertRaises(RetryBudgetError):
            RetrySample(service="s", timestamp=1.5, attempts=1, retries=0)

    def test_timestamp_must_not_be_bool(self):
        with self.assertRaises(RetryBudgetError):
            RetrySample(service="s", timestamp=False, attempts=1, retries=0)

    def test_attempts_must_be_non_negative_int(self):
        with self.assertRaises(RetryBudgetError):
            RetrySample(service="s", timestamp=0, attempts=-1, retries=0)
        with self.assertRaises(RetryBudgetError):
            RetrySample(service="s", timestamp=0, attempts=None, retries=0)

    def test_retries_must_be_non_negative_int(self):
        with self.assertRaises(RetryBudgetError):
            RetrySample(service="s", timestamp=0, attempts=1, retries=-1)
        with self.assertRaises(RetryBudgetError):
            RetrySample(service="s", timestamp=0, attempts=1, retries=[0])

    def test_retries_cannot_exceed_attempts(self):
        with self.assertRaises(RetryBudgetError):
            RetrySample(service="s", timestamp=0, attempts=2, retries=3)

    def test_zero_timestamp_accepted(self):
        self.assertEqual(RetrySample(service="s", timestamp=0, attempts=0, retries=0).timestamp, 0)


class ValidationArgumentTests(unittest.TestCase):
    def test_policies_must_be_iterable(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets(None, [], 100)

    def test_policies_must_not_be_string(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets("abc", [], 100)

    def test_samples_must_be_iterable(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], 5, 100)

    def test_policy_list_must_hold_policies(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([["svc"]], [], 100)

    def test_sample_list_must_hold_samples(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], [[("svc", 1, 1, 0)]], 100)

    def test_dict_record_rejected_cleanly(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], [{"service": "svc"}], 100)

    def test_now_must_be_non_negative_int(self):
        for bad in (-1, 1.0, True, None, "100"):
            with self.subTest(now=bad):
                with self.assertRaises(RetryBudgetError):
                    evaluate_retry_budgets([], [], bad)

    def test_huge_now_does_not_overflow(self):
        result = evaluate_retry_budgets([policy(window=10)], [sample(timestamp=10**400)], 10**400)
        self.assertEqual(result[0].window_attempts, 10)

    def test_duplicate_policy_rejected(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy("a"), policy("a")], [], 100)

    def test_sample_for_unknown_service_rejected(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy("a")], [sample("b")], 100)

    def test_future_sample_rejected(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], [sample(timestamp=101)], 100)

    def test_previous_states_must_be_mapping(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], [], 100, previous_states=["svc"])

    def test_previous_state_value_must_be_known(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], [], 100, previous_states={"svc": "half_open"})

    def test_previous_state_value_must_be_str(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], [], 100, previous_states={"svc": ["open"]})

    def test_previous_state_key_must_be_non_blank_str(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], [], 100, previous_states={"": "open"})

    def test_empty_previous_states_string_not_treated_as_none(self):
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budgets([policy()], [], 100, previous_states="")

    def test_all_errors_are_value_errors(self):
        self.assertTrue(issubclass(RetryBudgetError, ValueError))


if __name__ == "__main__":
    unittest.main()
