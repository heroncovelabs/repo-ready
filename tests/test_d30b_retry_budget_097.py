import unittest

from repo_ready.d30b_retry_budget_097 import (
    AttemptRecord,
    CircuitSnapshot,
    CircuitState,
    RetryPolicy,
    advance_circuit,
    evaluate_retry_budgets,
    retry_ratio,
)


def policy(service="api", ratio=0.5, window=100, min_attempts=1, cooldown=0):
    return RetryPolicy(
        service=service,
        max_retry_ratio=ratio,
        window_ms=window,
        min_attempts=min_attempts,
        cooldown_ms=cooldown,
    )


def rec(service="api", ts=0, retry=False):
    return AttemptRecord(service=service, timestamp_ms=ts, is_retry=retry)


class TestRetryRatio(unittest.TestCase):
    def test_ratio_value(self) -> None:
        self.assertEqual(retry_ratio(1, 4), 0.25)

    def test_zero_attempts_is_zero(self) -> None:
        self.assertEqual(retry_ratio(0, 0), 0.0)

    def test_all_retries(self) -> None:
        self.assertEqual(retry_ratio(3, 3), 1.0)

    def test_retries_exceed_attempts(self) -> None:
        with self.assertRaises(ValueError):
            retry_ratio(3, 2)

    def test_negative_values(self) -> None:
        with self.assertRaises(ValueError):
            retry_ratio(-1, 2)
        with self.assertRaises(ValueError):
            retry_ratio(0, -1)

    def test_wrong_types(self) -> None:
        for args in ((1.0, 2), (1, "2"), (True, 2), (None, 1)):
            with self.subTest(args=args):
                with self.assertRaises(TypeError):
                    retry_ratio(*args)


class TestRetryPolicyValidation(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        p = policy(ratio=0, window=1, min_attempts=1, cooldown=0)
        self.assertEqual(p.max_retry_ratio, 0)
        p = policy(ratio=1, window=10**12, min_attempts=10**6, cooldown=10**12)
        self.assertEqual(p.max_retry_ratio, 1)

    def test_int_and_float_ratio_accepted(self) -> None:
        policy(ratio=1)
        policy(ratio=0.0)

    def test_ratio_out_of_range(self) -> None:
        for value in (-0.01, 1.01, 2, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(ratio=value)

    def test_ratio_nan_and_inf(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(ratio=value)

    def test_ratio_huge_int_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            policy(ratio=10**400)

    def test_ratio_wrong_types(self) -> None:
        for value in (True, "0.5", None, [0.5]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    policy(ratio=value)

    def test_window_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            policy(window=0)
        with self.assertRaises(TypeError):
            policy(window=1.0)
        with self.assertRaises(TypeError):
            policy(window=True)

    def test_min_attempts_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            policy(min_attempts=0)
        with self.assertRaises(TypeError):
            policy(min_attempts="1")

    def test_cooldown_non_negative(self) -> None:
        policy(cooldown=0)
        with self.assertRaises(ValueError):
            policy(cooldown=-1)
        with self.assertRaises(TypeError):
            policy(cooldown=None)

    def test_service_validation(self) -> None:
        with self.assertRaises(ValueError):
            policy(service="")
        with self.assertRaises(ValueError):
            policy(service="   ")
        with self.assertRaises(TypeError):
            policy(service=["api"])
        with self.assertRaises(TypeError):
            policy(service=None)


class TestAttemptRecordValidation(unittest.TestCase):
    def test_valid(self) -> None:
        r = rec(ts=0, retry=True)
        self.assertEqual(r.timestamp_ms, 0)

    def test_negative_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            rec(ts=-1)

    def test_timestamp_type(self) -> None:
        with self.assertRaises(TypeError):
            rec(ts=1.5)
        with self.assertRaises(TypeError):
            rec(ts=False)

    def test_is_retry_must_be_bool(self) -> None:
        for value in (0, 1, "yes", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    rec(retry=value)

    def test_service_empty(self) -> None:
        with self.assertRaises(ValueError):
            rec(service="")


class TestCircuitSnapshotValidation(unittest.TestCase):
    def test_closed_default(self) -> None:
        self.assertEqual(CircuitSnapshot().state, CircuitState.CLOSED)

    def test_open_requires_opened_at(self) -> None:
        with self.assertRaises(ValueError):
            CircuitSnapshot(CircuitState.OPEN, None)

    def test_opened_at_only_when_open(self) -> None:
        with self.assertRaises(ValueError):
            CircuitSnapshot(CircuitState.CLOSED, 5)
        with self.assertRaises(ValueError):
            CircuitSnapshot(CircuitState.HALF_OPEN, 5)

    def test_state_must_be_enum(self) -> None:
        with self.assertRaises(TypeError):
            CircuitSnapshot("open", 1)

    def test_opened_at_type_and_range(self) -> None:
        with self.assertRaises(TypeError):
            CircuitSnapshot(CircuitState.OPEN, 1.0)
        with self.assertRaises(ValueError):
            CircuitSnapshot(CircuitState.OPEN, -1)


class TestAdvanceCircuit(unittest.TestCase):
    def test_closed_stays_closed_within_budget(self) -> None:
        prev = CircuitSnapshot()
        self.assertEqual(advance_circuit(prev, policy(), False, 10), prev)

    def test_closed_opens_when_exceeded(self) -> None:
        out = advance_circuit(CircuitSnapshot(), policy(), True, 10)
        self.assertEqual(out, CircuitSnapshot(CircuitState.OPEN, 10))

    def test_open_stays_open_before_cooldown(self) -> None:
        prev = CircuitSnapshot(CircuitState.OPEN, 100)
        out = advance_circuit(prev, policy(cooldown=50), False, 149)
        self.assertEqual(out, prev)

    def test_open_goes_half_open_at_cooldown_boundary(self) -> None:
        prev = CircuitSnapshot(CircuitState.OPEN, 100)
        out = advance_circuit(prev, policy(cooldown=50), True, 150)
        self.assertEqual(out, CircuitSnapshot(CircuitState.HALF_OPEN, None))

    def test_half_open_closes_when_within_budget(self) -> None:
        prev = CircuitSnapshot(CircuitState.HALF_OPEN, None)
        out = advance_circuit(prev, policy(), False, 200)
        self.assertEqual(out, CircuitSnapshot())

    def test_half_open_reopens_when_exceeded(self) -> None:
        prev = CircuitSnapshot(CircuitState.HALF_OPEN, None)
        out = advance_circuit(prev, policy(), True, 200)
        self.assertEqual(out, CircuitSnapshot(CircuitState.OPEN, 200))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            advance_circuit("closed", policy(), False, 0)
        with self.assertRaises(TypeError):
            advance_circuit(CircuitSnapshot(), None, False, 0)
        with self.assertRaises(TypeError):
            advance_circuit(CircuitSnapshot(), policy(), 1, 0)
        with self.assertRaises(ValueError):
            advance_circuit(CircuitSnapshot(), policy(), False, -1)
        with self.assertRaises(TypeError):
            advance_circuit(CircuitSnapshot(), policy(), False, 1.5)


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], [], 0), ())

    def test_policy_without_records(self) -> None:
        (status,) = evaluate_retry_budgets([], [policy("svc")], 50)
        self.assertEqual(status.service, "svc")
        self.assertEqual(status.attempts, 0)
        self.assertEqual(status.retry_ratio, 0.0)
        self.assertFalse(status.budget_exceeded)
        self.assertEqual(status.circuit, CircuitSnapshot())

    def test_ratio_within_budget(self) -> None:
        records = [rec(ts=1), rec(ts=2, retry=True), rec(ts=3), rec(ts=4)]
        (status,) = evaluate_retry_budgets(records, [policy(ratio=0.25)], 10)
        self.assertEqual((status.attempts, status.retries), (4, 1))
        self.assertEqual(status.retry_ratio, 0.25)
        self.assertFalse(status.budget_exceeded)
        self.assertEqual(status.circuit.state, CircuitState.CLOSED)

    def test_ratio_exceeds_budget_opens_circuit(self) -> None:
        records = [rec(ts=1, retry=True), rec(ts=2)]
        (status,) = evaluate_retry_budgets(records, [policy(ratio=0.4)], 10)
        self.assertTrue(status.budget_exceeded)
        self.assertEqual(status.circuit, CircuitSnapshot(CircuitState.OPEN, 10))

    def test_ratio_equal_to_budget_is_not_exceeded(self) -> None:
        records = [rec(ts=1, retry=True), rec(ts=2)]
        (status,) = evaluate_retry_budgets(records, [policy(ratio=0.5)], 10)
        self.assertFalse(status.budget_exceeded)

    def test_min_attempts_gates_enforcement(self) -> None:
        records = [rec(ts=1, retry=True)]
        (status,) = evaluate_retry_budgets(records, [policy(min_attempts=2)], 10)
        self.assertEqual(status.retry_ratio, 1.0)
        self.assertFalse(status.budget_exceeded)
        (status,) = evaluate_retry_budgets(records, [policy(min_attempts=1)], 10)
        self.assertTrue(status.budget_exceeded)

    def test_window_lower_bound_is_exclusive(self) -> None:
        # window (now-100, now] = (0, 100]: ts=0 is outside, ts=1 inside, ts=100 inside.
        records = [rec(ts=0, retry=True), rec(ts=1), rec(ts=100)]
        (status,) = evaluate_retry_budgets(records, [policy(window=100)], 100)
        self.assertEqual(status.attempts, 2)
        self.assertEqual(status.retries, 0)

    def test_record_at_now_is_included(self) -> None:
        (status,) = evaluate_retry_budgets([rec(ts=50)], [policy()], 50)
        self.assertEqual(status.attempts, 1)

    def test_old_records_are_ignored_but_validated(self) -> None:
        records = [rec(ts=0, retry=True)]
        (status,) = evaluate_retry_budgets(records, [policy(window=10)], 1000)
        self.assertEqual(status.attempts, 0)

    def test_future_record_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec(ts=11)], [policy()], 10)

    def test_unknown_service_record_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec(service="other")], [policy()], 10)

    def test_duplicate_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [policy("a"), policy("a")], 0)

    def test_output_sorted_by_service_and_order_independent(self) -> None:
        policies = [policy("zeta"), policy("alpha"), policy("mid")]
        records = [
            rec("zeta", 1, True),
            rec("alpha", 2),
            rec("mid", 3, True),
            rec("zeta", 4),
        ]
        first = evaluate_retry_budgets(records, policies, 10)
        second = evaluate_retry_budgets(list(reversed(records)), list(reversed(policies)), 10)
        self.assertEqual([s.service for s in first], ["alpha", "mid", "zeta"])
        self.assertEqual(first, second)

    def test_previous_state_drives_transition(self) -> None:
        prev = {"api": CircuitSnapshot(CircuitState.OPEN, 0)}
        p = policy(cooldown=10)
        (status,) = evaluate_retry_budgets([rec(ts=20)], [p], 20, previous=prev)
        self.assertEqual(status.circuit, CircuitSnapshot(CircuitState.HALF_OPEN, None))

    def test_full_cycle_across_evaluations(self) -> None:
        p = policy(ratio=0.5, window=10, cooldown=5)
        # CLOSED -> OPEN
        (s1,) = evaluate_retry_budgets([rec(ts=1, retry=True)], [p], 1)
        self.assertEqual(s1.circuit, CircuitSnapshot(CircuitState.OPEN, 1))
        # cooldown elapsed (6 - 1 >= 5) -> HALF_OPEN
        (s2,) = evaluate_retry_budgets([rec(ts=1, retry=True)], [p], 6, previous={"api": s1.circuit})
        self.assertEqual(s2.circuit, CircuitSnapshot(CircuitState.HALF_OPEN, None))
        # probe still over budget -> OPEN again, reopened at 7
        (s3,) = evaluate_retry_budgets([rec(ts=7, retry=True)], [p], 7, previous={"api": s2.circuit})
        self.assertEqual(s3.circuit, CircuitSnapshot(CircuitState.OPEN, 7))
        # cooldown elapsed again -> HALF_OPEN
        (s4,) = evaluate_retry_budgets([rec(ts=12)], [p], 12, previous={"api": s3.circuit})
        self.assertEqual(s4.circuit.state, CircuitState.HALF_OPEN)
        # probe within budget -> CLOSED
        (s5,) = evaluate_retry_budgets([rec(ts=20)], [p], 20, previous={"api": s4.circuit})
        self.assertEqual(s5.circuit, CircuitSnapshot())

    def test_previous_unknown_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [policy("a")], 0, previous={"b": CircuitSnapshot()})

    def test_previous_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [policy("a")], 0, previous=["a"])
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [policy("a")], 0, previous={"a": "open"})
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [policy("a")], 0, previous={1: CircuitSnapshot()})

    def test_top_level_type_checks(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(None, [], 0)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(rec(), [], 0)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], None, 0)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [], "0")
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], [], -1)

    def test_wrong_element_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([("api", 1, False)], [policy()], 10)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], [("api",)], 10)
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([[rec()]], [policy()], 10)

    def test_huge_now_does_not_overflow(self) -> None:
        big = 10**30
        (status,) = evaluate_retry_budgets([rec(ts=big)], [policy()], big)
        self.assertEqual(status.attempts, 1)


if __name__ == "__main__":
    unittest.main()
