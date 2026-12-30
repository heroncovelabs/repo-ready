import dataclasses
import unittest

from repo_ready.d30b_retry_budget_017 import (
    CallRecord,
    CircuitState,
    CircuitTransition,
    RetryBudgetError,
    RetryBudgetPolicy,
    evaluate_retry_budget,
)

CLOSED = CircuitState.CLOSED
OPEN = CircuitState.OPEN


def policy(service="svc", budget=0.5, window=1000, min_calls=2, cooldown=500):
    return RetryBudgetPolicy(service, budget, window, min_calls, cooldown)


def call(service="svc", ts=0, retry=False):
    return CallRecord(service, ts, retry)


class TestHappyPath(unittest.TestCase):
    def test_no_records_yields_closed_summary(self) -> None:
        report = evaluate_retry_budget([policy()], [])
        self.assertEqual(report.transitions, ())
        self.assertEqual(len(report.services), 1)
        s = report.services[0]
        self.assertEqual((s.service, s.final_state, s.admitted_calls, s.shed_calls),
                         ("svc", CLOSED, 0, 0))

    def test_below_budget_stays_closed(self) -> None:
        records = [call(ts=0), call(ts=10, retry=True), call(ts=20), call(ts=30)]
        report = evaluate_retry_budget([policy(budget=0.5)], records)
        self.assertEqual(report.transitions, ())
        self.assertEqual(report.services[0].final_state, CLOSED)
        self.assertEqual(report.services[0].admitted_calls, 4)

    def test_exceeding_budget_opens_circuit(self) -> None:
        records = [call(ts=0), call(ts=10, retry=True), call(ts=20, retry=True)]
        report = evaluate_retry_budget([policy(budget=0.5)], records)
        self.assertEqual(len(report.transitions), 1)
        t = report.transitions[0]
        self.assertEqual((t.service, t.timestamp_ms, t.from_state, t.to_state),
                         ("svc", 20, CLOSED, OPEN))
        self.assertIn("2/3", t.reason)
        self.assertEqual(report.services[0].final_state, OPEN)

    def test_cooldown_closes_circuit_and_resets_window(self) -> None:
        p = policy(budget=0.5, cooldown=100)
        records = [
            call(ts=0), call(ts=1, retry=True), call(ts=2, retry=True),  # opens at 2
            call(ts=50),          # shed (open until 102)
            call(ts=102),         # cooldown elapsed -> closed, window empty
        ]
        report = evaluate_retry_budget([p], records)
        self.assertEqual(
            [(t.timestamp_ms, t.from_state, t.to_state) for t in report.transitions],
            [(2, CLOSED, OPEN), (102, OPEN, CLOSED)],
        )
        s = report.services[0]
        self.assertEqual((s.final_state, s.admitted_calls, s.shed_calls),
                         (CLOSED, 4, 1))

    def test_old_retries_slide_out_of_window(self) -> None:
        p = policy(budget=0.5, window=100, min_calls=2)
        records = [call(ts=0, retry=True), call(ts=50), call(ts=200), call(ts=210)]
        report = evaluate_retry_budget([p], records)
        self.assertEqual(report.transitions, ())

    def test_min_calls_defers_enforcement(self) -> None:
        p = policy(budget=0.0, min_calls=3)
        records = [call(ts=0, retry=True), call(ts=1, retry=True)]
        report = evaluate_retry_budget([p], records)
        self.assertEqual(report.transitions, ())
        records.append(call(ts=2))
        report = evaluate_retry_budget([p], records)
        self.assertEqual(len(report.transitions), 1)

    def test_multiple_services_are_independent_and_sorted(self) -> None:
        pa = policy("beta", budget=0.0, min_calls=1)
        pb = policy("alpha", budget=1.0, min_calls=1)
        records = [call("beta", 5, True), call("alpha", 5, True), call("alpha", 6, True)]
        report = evaluate_retry_budget([pa, pb], records)
        self.assertEqual([s.service for s in report.services], ["alpha", "beta"])
        self.assertEqual([t.service for t in report.transitions], ["beta"])
        self.assertEqual(report.services[0].final_state, CLOSED)
        self.assertEqual(report.services[1].final_state, OPEN)

    def test_service_without_records_still_reported(self) -> None:
        report = evaluate_retry_budget([policy("idle")], [])
        self.assertEqual(report.services[0].service, "idle")

    def test_zero_budget_with_retry_opens_immediately_when_min_calls_one(self) -> None:
        p = policy(budget=0, min_calls=1)
        report = evaluate_retry_budget([p], [call(ts=7, retry=True)])
        self.assertEqual(report.transitions[0].timestamp_ms, 7)

    def test_full_budget_never_opens(self) -> None:
        p = policy(budget=1, min_calls=1)
        records = [call(ts=i, retry=True) for i in range(10)]
        report = evaluate_retry_budget([p], records)
        self.assertEqual(report.transitions, ())

    def test_result_is_deterministic_for_shuffled_input(self) -> None:
        p = policy(budget=0.3, min_calls=2)
        records = [call(ts=i * 3, retry=(i % 2 == 0)) for i in range(20)]
        a = evaluate_retry_budget([p], records)
        b = evaluate_retry_budget([p], list(reversed(records)))
        self.assertEqual(a, b)

    def test_equal_timestamps_keep_input_order(self) -> None:
        p = policy(budget=0.5, min_calls=2)
        a = evaluate_retry_budget([p], [call(ts=0), call(ts=0, retry=True), call(ts=0, retry=True)])
        self.assertEqual(a.transitions[0].timestamp_ms, 0)

    def test_exact_ratio_boundary_does_not_open(self) -> None:
        # 1/2 == 0.5 exactly: ratio must strictly exceed the budget.
        p = policy(budget=0.5, min_calls=2)
        report = evaluate_retry_budget([p], [call(ts=0), call(ts=1, retry=True)])
        self.assertEqual(report.transitions, ())

    def test_transitions_sorted_by_timestamp_then_service(self) -> None:
        pa = policy("a", budget=0.0, min_calls=1, cooldown=10)
        pb = policy("b", budget=0.0, min_calls=1, cooldown=10)
        records = [call("b", 3, True), call("a", 3, True)]
        report = evaluate_retry_budget([pb, pa], records)
        self.assertEqual([(t.timestamp_ms, t.service) for t in report.transitions],
                         [(3, "a"), (3, "b")])

    def test_records_and_policies_accept_tuples(self) -> None:
        report = evaluate_retry_budget((policy(),), (call(),))
        self.assertEqual(report.services[0].admitted_calls, 1)

    def test_dataclasses_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            call().timestamp_ms = 5  # type: ignore[misc]

    def test_transition_is_typed_record(self) -> None:
        p = policy(budget=0.0, min_calls=1)
        report = evaluate_retry_budget([p], [call(ts=1, retry=True)])
        self.assertIsInstance(report.transitions[0], CircuitTransition)


class TestPolicyValidation(unittest.TestCase):
    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetPolicy(None, 0.5, 1, 1, 1)  # type: ignore[arg-type]

    def test_service_name_must_match_format(self) -> None:
        for bad in ("", " svc", "svc\n", "a/b", "-x", "x" * 129):
            with self.subTest(bad=bad):
                with self.assertRaises(RetryBudgetError):
                    RetryBudgetPolicy(bad, 0.5, 1, 1, 1)

    def test_budget_must_be_number_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetPolicy("svc", True, 1, 1, 1)
        with self.assertRaises(TypeError):
            RetryBudgetPolicy("svc", "0.5", 1, 1, 1)  # type: ignore[arg-type]

    def test_budget_must_be_in_unit_interval(self) -> None:
        for bad in (-0.1, 1.01, -1, 2):
            with self.subTest(bad=bad):
                with self.assertRaises(RetryBudgetError):
                    RetryBudgetPolicy("svc", bad, 1, 1, 1)

    def test_budget_rejects_nan_and_inf(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(RetryBudgetError):
                    RetryBudgetPolicy("svc", bad, 1, 1, 1)

    def test_budget_huge_int_is_range_error_not_overflow(self) -> None:
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy("svc", 10 ** 400, 1, 1, 1)

    def test_window_must_be_positive_int(self) -> None:
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy("svc", 0.5, 0, 1, 1)
        with self.assertRaises(TypeError):
            RetryBudgetPolicy("svc", 0.5, 1.0, 1, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetryBudgetPolicy("svc", 0.5, True, 1, 1)

    def test_min_calls_must_be_at_least_one(self) -> None:
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy("svc", 0.5, 1, 0, 1)
        with self.assertRaises(TypeError):
            RetryBudgetPolicy("svc", 0.5, 1, None, 1)  # type: ignore[arg-type]

    def test_cooldown_must_be_positive_int(self) -> None:
        with self.assertRaises(RetryBudgetError):
            RetryBudgetPolicy("svc", 0.5, 1, 1, 0)
        with self.assertRaises(TypeError):
            RetryBudgetPolicy("svc", 0.5, 1, 1, "5")  # type: ignore[arg-type]


class TestCallRecordValidation(unittest.TestCase):
    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            CallRecord(["svc"], 0, False)  # type: ignore[arg-type]

    def test_service_name_must_match_format(self) -> None:
        with self.assertRaises(RetryBudgetError):
            CallRecord("bad name", 0, False)

    def test_timestamp_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            CallRecord("svc", 1.5, False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CallRecord("svc", True, False)

    def test_timestamp_must_be_non_negative(self) -> None:
        with self.assertRaises(RetryBudgetError):
            CallRecord("svc", -1, False)

    def test_is_retry_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            CallRecord("svc", 0, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CallRecord("svc", 0, None)  # type: ignore[arg-type]


class TestEvaluateValidation(unittest.TestCase):
    def test_policies_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget({policy()}, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budget(None, [])  # type: ignore[arg-type]

    def test_records_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget([policy()], "svc")  # type: ignore[arg-type]

    def test_records_argument_rejects_empty_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget([policy()], {})  # type: ignore[arg-type]

    def test_policy_entry_must_be_policy(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget([["svc"]], [])  # type: ignore[list-item]

    def test_record_entry_must_be_call_record(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget([policy()], [("svc", 0, False)])  # type: ignore[list-item]

    def test_nested_list_record_is_type_error_not_hash_error(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budget([policy()], [[call()]])  # type: ignore[list-item]

    def test_duplicate_policy_rejected(self) -> None:
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budget([policy("svc"), policy("svc")], [])

    def test_record_without_policy_rejected(self) -> None:
        with self.assertRaises(RetryBudgetError):
            evaluate_retry_budget([policy("svc")], [call("other")])


if __name__ == "__main__":
    unittest.main()
