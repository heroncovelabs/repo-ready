import dataclasses
import unittest

from repo_ready.d29a_retry_budget_227 import (
    CLOSED,
    OPEN,
    STATES,
    RetryRecord,
    ServicePolicy,
    ServiceStatus,
    evaluate_service,
    evaluate_services,
)

NOW = 10_000


def rec(service="api", ts=NOW, retry=False, error=False):
    return RetryRecord(service, ts, retry, error)


def policy(service="api", window=1_000, retry=0.5, budget=0.5):
    return ServicePolicy(service, window, retry, budget)


class TestRetryRecord(unittest.TestCase):
    def test_valid_record(self):
        r = rec(retry=True, error=True)
        self.assertEqual((r.service, r.timestamp_ms, r.is_retry, r.is_error), ("api", NOW, True, True))

    def test_is_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec().service = "other"

    def test_service_must_be_str(self):
        with self.assertRaises(TypeError):
            RetryRecord(["api"], NOW, False, False)

    def test_service_must_not_be_blank(self):
        with self.assertRaises(ValueError):
            RetryRecord("   ", NOW, False, False)

    def test_timestamp_must_be_int(self):
        with self.assertRaises(TypeError):
            RetryRecord("api", 1.5, False, False)

    def test_timestamp_bool_rejected(self):
        with self.assertRaises(TypeError):
            RetryRecord("api", True, False, False)

    def test_timestamp_negative_rejected(self):
        with self.assertRaises(ValueError):
            RetryRecord("api", -1, False, False)

    def test_timestamp_zero_allowed(self):
        self.assertEqual(RetryRecord("api", 0, False, False).timestamp_ms, 0)

    def test_is_retry_must_be_bool(self):
        with self.assertRaises(TypeError):
            RetryRecord("api", NOW, 1, False)

    def test_is_error_must_be_bool(self):
        with self.assertRaises(TypeError):
            RetryRecord("api", NOW, False, None)


class TestServicePolicy(unittest.TestCase):
    def test_valid_policy(self):
        p = policy()
        self.assertEqual(p.window_ms, 1_000)
        self.assertEqual(p.max_retry_ratio, 0.5)

    def test_int_ratio_bounds_accepted(self):
        p = ServicePolicy("api", 1, 0, 1)
        self.assertEqual((p.max_retry_ratio, p.error_budget), (0.0, 1.0))

    def test_service_validated(self):
        with self.assertRaises(TypeError):
            ServicePolicy(None, 1, 0.5, 0.5)
        with self.assertRaises(ValueError):
            ServicePolicy("", 1, 0.5, 0.5)

    def test_window_must_be_int(self):
        with self.assertRaises(TypeError):
            ServicePolicy("api", 1.0, 0.5, 0.5)
        with self.assertRaises(TypeError):
            ServicePolicy("api", True, 0.5, 0.5)

    def test_window_must_be_positive(self):
        with self.assertRaises(ValueError):
            ServicePolicy("api", 0, 0.5, 0.5)
        with self.assertRaises(ValueError):
            ServicePolicy("api", -5, 0.5, 0.5)

    def test_ratio_type_checked(self):
        with self.assertRaises(TypeError):
            ServicePolicy("api", 1, "0.5", 0.5)
        with self.assertRaises(TypeError):
            ServicePolicy("api", 1, 0.5, [0.5])
        with self.assertRaises(TypeError):
            ServicePolicy("api", 1, True, 0.5)

    def test_ratio_range_checked(self):
        with self.assertRaises(ValueError):
            ServicePolicy("api", 1, 1.5, 0.5)
        with self.assertRaises(ValueError):
            ServicePolicy("api", 1, 0.5, -0.1)

    def test_ratio_must_be_finite(self):
        with self.assertRaises(ValueError):
            ServicePolicy("api", 1, float("nan"), 0.5)
        with self.assertRaises(ValueError):
            ServicePolicy("api", 1, 0.5, float("inf"))

    def test_huge_int_ratio_is_value_error_not_overflow(self):
        with self.assertRaises(ValueError):
            ServicePolicy("api", 1, 10**400, 0.5)
        with self.assertRaises(ValueError):
            ServicePolicy("api", 1, 0.5, -(10**400))


class TestEvaluateServiceHappyPath(unittest.TestCase):
    def test_no_records_is_closed_with_zero_ratios(self):
        s = evaluate_service(policy(), [], NOW)
        self.assertIsInstance(s, ServiceStatus)
        self.assertEqual((s.state, s.attempts, s.retry_ratio, s.error_ratio), (CLOSED, 0, 0.0, 0.0))
        self.assertEqual(s.reasons, ())
        self.assertFalse(s.transitioned)

    def test_counts_within_window(self):
        records = [rec(retry=True), rec(error=True), rec()]
        s = evaluate_service(policy(retry=0.9, budget=0.9), records, NOW)
        self.assertEqual((s.attempts, s.retries, s.errors), (3, 1, 1))
        self.assertAlmostEqual(s.retry_ratio, 1 / 3)
        self.assertAlmostEqual(s.error_ratio, 1 / 3)
        self.assertEqual(s.state, CLOSED)

    def test_retry_ratio_breach_opens_circuit(self):
        records = [rec(retry=True), rec(retry=True), rec()]
        s = evaluate_service(policy(retry=0.5, budget=1), records, NOW)
        self.assertEqual(s.state, OPEN)
        self.assertEqual(s.reasons, ("retry_ratio_exceeded",))
        self.assertTrue(s.transitioned)

    def test_error_budget_breach_opens_circuit(self):
        records = [rec(error=True), rec(error=True), rec()]
        s = evaluate_service(policy(retry=1, budget=0.5), records, NOW)
        self.assertEqual(s.state, OPEN)
        self.assertEqual(s.reasons, ("error_budget_exceeded",))

    def test_both_breaches_listed_in_order(self):
        records = [rec(retry=True, error=True)]
        s = evaluate_service(policy(retry=0.5, budget=0.5), records, NOW)
        self.assertEqual(s.reasons, ("retry_ratio_exceeded", "error_budget_exceeded"))

    def test_open_circuit_stays_open_without_transition(self):
        records = [rec(retry=True)]
        s = evaluate_service(policy(retry=0.5), records, NOW, previous_state=OPEN)
        self.assertEqual(s.state, OPEN)
        self.assertFalse(s.transitioned)
        self.assertEqual(s.previous_state, OPEN)

    def test_open_circuit_recovers_when_window_clears(self):
        s = evaluate_service(policy(), [rec()], NOW, previous_state=OPEN)
        self.assertEqual(s.state, CLOSED)
        self.assertTrue(s.transitioned)

    def test_closed_to_open_reports_transition(self):
        s = evaluate_service(policy(retry=0.0), [rec(retry=True)], NOW, previous_state=CLOSED)
        self.assertEqual((s.previous_state, s.state, s.transitioned), (CLOSED, OPEN, True))

    def test_records_of_other_services_are_ignored(self):
        records = [rec(service="other", retry=True, error=True), rec()]
        s = evaluate_service(policy(retry=0.5, budget=0.5), records, NOW)
        self.assertEqual((s.attempts, s.retries, s.errors, s.state), (1, 0, 0, CLOSED))

    def test_accepts_generator_of_records(self):
        s = evaluate_service(policy(), (rec() for _ in range(2)), NOW)
        self.assertEqual(s.attempts, 2)

    def test_result_is_frozen(self):
        s = evaluate_service(policy(), [], NOW)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.state = OPEN


class TestWindowBoundaries(unittest.TestCase):
    def test_window_is_half_open_at_start(self):
        # window (NOW-1000, NOW]: a record exactly window_ms old is excluded.
        p = policy(window=1_000)
        s = evaluate_service(p, [rec(ts=NOW - 1_000, retry=True)], NOW)
        self.assertEqual(s.attempts, 0)
        s = evaluate_service(p, [rec(ts=NOW - 999, retry=True)], NOW)
        self.assertEqual(s.attempts, 1)

    def test_record_at_now_is_included(self):
        s = evaluate_service(policy(), [rec(ts=NOW)], NOW)
        self.assertEqual(s.attempts, 1)

    def test_record_after_now_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_service(policy(), [rec(ts=NOW + 1)], NOW)

    def test_future_record_of_other_service_not_counted(self):
        s = evaluate_service(policy(), [rec(service="other", ts=NOW + 5)], NOW)
        self.assertEqual(s.attempts, 0)

    def test_now_zero_with_window_larger_than_now(self):
        s = evaluate_service(policy(window=1_000), [rec(ts=0)], 0)
        self.assertEqual(s.attempts, 1)

    def test_exact_ratio_equal_to_limit_is_within_budget(self):
        records = [rec(retry=True), rec()]
        s = evaluate_service(policy(retry=0.5, budget=0.5), records, NOW)
        self.assertEqual(s.state, CLOSED)
        self.assertEqual(s.reasons, ())

    def test_ratio_just_over_limit_breaches(self):
        records = [rec(retry=True), rec(), rec()]
        s = evaluate_service(policy(retry=0.33, budget=1), records, NOW)
        self.assertEqual(s.state, OPEN)

    def test_zero_limit_any_retry_breaches(self):
        s = evaluate_service(policy(retry=0, budget=1), [rec(retry=True)], NOW)
        self.assertEqual(s.state, OPEN)

    def test_limit_one_never_breaches(self):
        s = evaluate_service(policy(retry=1, budget=1), [rec(retry=True, error=True)], NOW)
        self.assertEqual(s.state, CLOSED)


class TestEvaluateServiceValidation(unittest.TestCase):
    def test_policy_type(self):
        with self.assertRaises(TypeError):
            evaluate_service({"service": "api"}, [], NOW)

    def test_records_must_be_iterable(self):
        with self.assertRaises(TypeError):
            evaluate_service(policy(), 5, NOW)

    def test_records_string_rejected(self):
        with self.assertRaises(TypeError):
            evaluate_service(policy(), "abc", NOW)

    def test_records_mapping_rejected(self):
        with self.assertRaises(TypeError):
            evaluate_service(policy(), {"a": 1}, NOW)

    def test_record_must_be_retry_record(self):
        with self.assertRaises(TypeError):
            evaluate_service(policy(), [("api", NOW, False, False)], NOW)

    def test_record_with_list_element_raises_type_error(self):
        with self.assertRaises(TypeError):
            evaluate_service(policy(), [["api"]], NOW)

    def test_bad_record_of_other_service_still_rejected(self):
        bogus = object.__new__(RetryRecord)
        object.__setattr__(bogus, "service", "other")
        object.__setattr__(bogus, "timestamp_ms", -1)
        object.__setattr__(bogus, "is_retry", False)
        object.__setattr__(bogus, "is_error", False)
        with self.assertRaises(ValueError):
            evaluate_service(policy(), [bogus], NOW)

    def test_record_bypassing_init_is_revalidated(self):
        bogus = object.__new__(RetryRecord)
        object.__setattr__(bogus, "service", "api")
        object.__setattr__(bogus, "timestamp_ms", NOW)
        object.__setattr__(bogus, "is_retry", 1)
        object.__setattr__(bogus, "is_error", False)
        with self.assertRaises(TypeError):
            evaluate_service(policy(), [bogus], NOW)

    def test_now_must_be_int(self):
        with self.assertRaises(TypeError):
            evaluate_service(policy(), [], 1.0)
        with self.assertRaises(TypeError):
            evaluate_service(policy(), [], True)

    def test_now_negative_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_service(policy(), [], -1)

    def test_now_huge_int_accepted_without_overflow(self):
        s = evaluate_service(policy(), [], 10**400)
        self.assertEqual(s.attempts, 0)

    def test_previous_state_validated(self):
        with self.assertRaises(ValueError):
            evaluate_service(policy(), [], NOW, previous_state="half-open")
        with self.assertRaises(TypeError):
            evaluate_service(policy(), [], NOW, previous_state=None)

    def test_states_constant(self):
        self.assertEqual(STATES, (CLOSED, OPEN))


class TestEvaluateServices(unittest.TestCase):
    def test_sorted_by_service_name(self):
        out = evaluate_services([policy("zeta"), policy("alpha")], [], NOW)
        self.assertEqual([s.service for s in out], ["alpha", "zeta"])

    def test_order_of_input_records_does_not_change_result(self):
        records = [rec(retry=True), rec(error=True), rec(), rec(retry=True, error=True)]
        a = evaluate_services([policy()], records, NOW)
        b = evaluate_services([policy()], list(reversed(records)), NOW)
        self.assertEqual(a, b)

    def test_empty_policies(self):
        self.assertEqual(evaluate_services([], [rec()], NOW), ())

    def test_previous_states_applied_per_service(self):
        out = evaluate_services(
            [policy("api"), policy("db")],
            [rec(retry=True)],
            NOW,
            previous_states={"api": OPEN},
        )
        by_name = {s.service: s for s in out}
        self.assertEqual(by_name["api"].state, OPEN)
        self.assertFalse(by_name["api"].transitioned)
        self.assertEqual(by_name["db"].previous_state, CLOSED)

    def test_previous_states_none_means_closed(self):
        out = evaluate_services([policy()], [], NOW, previous_states=None)
        self.assertEqual(out[0].previous_state, CLOSED)

    def test_duplicate_policy_services_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_services([policy("api"), policy("api", window=5)], [], NOW)

    def test_policy_entries_must_be_service_policy(self):
        with self.assertRaises(TypeError):
            evaluate_services([policy(), ("api", 1, 0.5, 0.5)], [], NOW)

    def test_policies_must_be_iterable(self):
        with self.assertRaises(TypeError):
            evaluate_services(policy(), [], NOW)

    def test_records_validated_even_without_matching_policy(self):
        with self.assertRaises(TypeError):
            evaluate_services([policy()], [("api", NOW, False, False)], NOW)

    def test_future_record_rejected_across_services(self):
        with self.assertRaises(ValueError):
            evaluate_services([policy()], [rec(ts=NOW + 1)], NOW)

    def test_previous_states_must_be_mapping(self):
        with self.assertRaises(TypeError):
            evaluate_services([policy()], [], NOW, previous_states=[("api", OPEN)])

    def test_previous_states_value_validated(self):
        with self.assertRaises(ValueError):
            evaluate_services([policy()], [], NOW, previous_states={"api": "bogus"})
        with self.assertRaises(TypeError):
            evaluate_services([policy()], [], NOW, previous_states={"api": 1})

    def test_previous_states_key_validated(self):
        with self.assertRaises(TypeError):
            evaluate_services([policy()], [], NOW, previous_states={1: CLOSED})
        with self.assertRaises(ValueError):
            evaluate_services([policy()], [], NOW, previous_states={" ": CLOSED})

    def test_now_validated(self):
        with self.assertRaises(TypeError):
            evaluate_services([policy()], [], "now")

    def test_unknown_previous_state_service_is_ignored_after_validation(self):
        out = evaluate_services([policy("api")], [], NOW, previous_states={"ghost": OPEN})
        self.assertEqual([s.service for s in out], ["api"])


if __name__ == "__main__":
    unittest.main()
