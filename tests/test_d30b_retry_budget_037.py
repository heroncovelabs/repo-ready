import dataclasses
import unittest

from repo_ready.d30b_retry_budget_037 import (
    CircuitState,
    CircuitTransition,
    RetryBudgetPolicy,
    RetryRecord,
    ServiceBudgetStatus,
    evaluate_retry_budgets,
)


def rec(service: str, ts: int, retry: bool = False) -> RetryRecord:
    return RetryRecord(service, ts, retry)


POLICY = RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=10, min_samples=1, cooldown_seconds=5)


class TestPolicyValidation(unittest.TestCase):
    def test_valid_policy_defaults(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.2, window_seconds=60)
        self.assertEqual(p.min_samples, 1)
        self.assertEqual(p.cooldown_seconds, 0)

    def test_ratio_boundaries_accepted(self) -> None:
        RetryBudgetPolicy(max_retry_ratio=0, window_seconds=1)
        RetryBudgetPolicy(max_retry_ratio=1, window_seconds=1)
        RetryBudgetPolicy(max_retry_ratio=1.0, window_seconds=1)

    def test_ratio_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetPolicy(max_retry_ratio=True, window_seconds=1)

    def test_ratio_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetPolicy(max_retry_ratio="0.5", window_seconds=1)

    def test_ratio_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetPolicy(max_retry_ratio=None, window_seconds=1)

    def test_ratio_rejects_out_of_range(self) -> None:
        for bad in (-0.01, 1.01, 2, -1):
            with self.subTest(ratio=bad):
                with self.assertRaises(ValueError):
                    RetryBudgetPolicy(max_retry_ratio=bad, window_seconds=1)

    def test_ratio_rejects_nan_and_infinity(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(ratio=bad):
                with self.assertRaises(ValueError):
                    RetryBudgetPolicy(max_retry_ratio=bad, window_seconds=1)

    def test_window_rejects_bool_float_and_none(self) -> None:
        for bad in (True, 10.0, None, "10"):
            with self.subTest(window=bad):
                with self.assertRaises(TypeError):
                    RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=bad)

    def test_window_must_be_positive(self) -> None:
        for bad in (0, -1):
            with self.subTest(window=bad):
                with self.assertRaises(ValueError):
                    RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=bad)

    def test_min_samples_type_and_range(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=1, min_samples=True)
        with self.assertRaises(ValueError):
            RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=1, min_samples=0)

    def test_cooldown_type_and_range(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=1, cooldown_seconds=1.5)
        with self.assertRaises(ValueError):
            RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=1, cooldown_seconds=-1)

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            POLICY.window_seconds = 99  # type: ignore[misc]


class TestRecordValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = RetryRecord("api", 0, False)
        self.assertEqual(r.service, "api")

    def test_service_type(self) -> None:
        for bad in (None, 1, b"api", ["api"]):
            with self.subTest(service=bad):
                with self.assertRaises(TypeError):
                    RetryRecord(bad, 0, False)

    def test_service_empty_or_blank(self) -> None:
        for bad in ("", "   "):
            with self.subTest(service=bad):
                with self.assertRaises(ValueError):
                    RetryRecord(bad, 0, False)

    def test_timestamp_type(self) -> None:
        for bad in (True, 1.0, "1", None):
            with self.subTest(timestamp=bad):
                with self.assertRaises(TypeError):
                    RetryRecord("api", bad, False)

    def test_timestamp_negative(self) -> None:
        with self.assertRaises(ValueError):
            RetryRecord("api", -1, False)

    def test_is_retry_must_be_bool(self) -> None:
        for bad in (0, 1, "yes", None):
            with self.subTest(is_retry=bad):
                with self.assertRaises(TypeError):
                    RetryRecord("api", 0, bad)


class TestEvaluateInputs(unittest.TestCase):
    def test_empty_records_gives_empty_tuple(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], POLICY), ())
        self.assertEqual(evaluate_retry_budgets((), POLICY), ())

    def test_records_must_be_list_or_tuple(self) -> None:
        for bad in (None, rec("a", 0), "abc", {"a": 1}, (x for x in [rec("a", 0)])):
            with self.subTest(records=type(bad).__name__):
                with self.assertRaises(TypeError):
                    evaluate_retry_budgets(bad, POLICY)

    def test_every_element_must_be_record(self) -> None:
        for bad in ([["api", 0, False]], [None], [rec("a", 0), {"service": "a"}]):
            with self.subTest(records=bad):
                with self.assertRaises(TypeError):
                    evaluate_retry_budgets(bad, POLICY)

    def test_policy_must_be_policy(self) -> None:
        for bad in (None, {"max_retry_ratio": 0.5}, 0.5):
            with self.subTest(policy=bad):
                with self.assertRaises(TypeError):
                    evaluate_retry_budgets([rec("a", 0)], bad)

    def test_tuple_input_accepted(self) -> None:
        out = evaluate_retry_budgets((rec("a", 0),), POLICY)
        self.assertEqual(len(out), 1)


class TestEvaluateBehaviour(unittest.TestCase):
    def test_single_service_counts_window(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=1.0, window_seconds=100)
        (status,) = evaluate_retry_budgets(
            [rec("a", 1), rec("a", 2, True), rec("a", 3)], p
        )
        self.assertEqual(status.service, "a")
        self.assertEqual(status.state, CircuitState.CLOSED)
        self.assertEqual(status.attempts_in_window, 3)
        self.assertEqual(status.retries_in_window, 1)
        self.assertAlmostEqual(status.retry_ratio, 1 / 3)
        self.assertEqual(status.transitions, ())
        self.assertEqual(status.shed_count, 0)

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=100)
        (status,) = evaluate_retry_budgets([rec("a", 1), rec("a", 2, True)], p)
        self.assertEqual(status.state, CircuitState.CLOSED)
        self.assertEqual(status.transitions, ())

    def test_ratio_above_budget_opens_at_that_record(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=100)
        (status,) = evaluate_retry_budgets(
            [rec("a", 1), rec("a", 2, True), rec("a", 3, True)], p
        )
        self.assertEqual(status.state, CircuitState.OPEN)
        self.assertEqual(status.transitions, (CircuitTransition(3, CircuitState.OPEN),))

    def test_min_samples_gates_opening(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.0, window_seconds=100, min_samples=3)
        (status,) = evaluate_retry_budgets([rec("a", 1, True), rec("a", 2, True)], p)
        self.assertEqual(status.state, CircuitState.CLOSED)
        (status,) = evaluate_retry_budgets(
            [rec("a", 1, True), rec("a", 2, True), rec("a", 3, True)], p
        )
        self.assertEqual(status.state, CircuitState.OPEN)

    def test_window_boundary_evicts_record_exactly_window_old(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=10)
        # retry at t=0 is outside the window (0, 10] when record at t=10 arrives
        (status,) = evaluate_retry_budgets(
            [rec("a", 0, True), rec("a", 10)], p
        )
        self.assertEqual(status.attempts_in_window, 1)
        self.assertEqual(status.retries_in_window, 0)
        self.assertEqual(status.state, CircuitState.CLOSED)

    def test_window_keeps_record_one_second_inside(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=1.0, window_seconds=10)
        (status,) = evaluate_retry_budgets([rec("a", 1, True), rec("a", 10)], p)
        self.assertEqual(status.attempts_in_window, 2)
        self.assertEqual(status.retries_in_window, 1)

    def test_window_eviction_prevents_trip(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=5)
        (status,) = evaluate_retry_budgets(
            [rec("a", 0), rec("a", 1, True), rec("a", 20)], p
        )
        self.assertEqual(status.state, CircuitState.CLOSED)
        self.assertEqual(status.attempts_in_window, 1)
        self.assertEqual(status.retries_in_window, 0)

    def test_cooldown_boundary_closes_circuit_on_next_record(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.0, window_seconds=100, cooldown_seconds=5)
        (status,) = evaluate_retry_budgets(
            [rec("a", 0, True), rec("a", 4), rec("a", 5), rec("a", 6)], p
        )
        self.assertEqual(status.shed_count, 1)
        self.assertEqual(
            status.transitions,
            (
                CircuitTransition(0, CircuitState.OPEN),
                CircuitTransition(5, CircuitState.CLOSED),
            ),
        )

    def test_shed_records_not_counted_in_window(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.0, window_seconds=100, cooldown_seconds=50)
        (status,) = evaluate_retry_budgets(
            [rec("a", 0, True), rec("a", 1), rec("a", 2)], p
        )
        self.assertEqual(status.shed_count, 2)
        self.assertEqual(status.state, CircuitState.OPEN)
        self.assertEqual(status.attempts_in_window, 1)
        self.assertEqual(status.retries_in_window, 1)

    def test_zero_cooldown_reopens_on_next_bad_record(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.0, window_seconds=100, cooldown_seconds=0)
        (status,) = evaluate_retry_budgets([rec("a", 0, True), rec("a", 1, True)], p)
        self.assertEqual(status.shed_count, 0)
        self.assertEqual(status.state, CircuitState.OPEN)
        self.assertEqual(
            status.transitions,
            (
                CircuitTransition(0, CircuitState.OPEN),
                CircuitTransition(1, CircuitState.CLOSED),
                CircuitTransition(1, CircuitState.OPEN),
            ),
        )

    def test_empty_window_ratio_is_zero(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=5)
        (status,) = evaluate_retry_budgets([rec("a", 0, True), rec("a", 100)], p)
        self.assertEqual(status.attempts_in_window, 1)
        self.assertEqual(status.retries_in_window, 0)
        self.assertEqual(status.retry_ratio, 0.0)

    def test_services_are_independent_and_sorted(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=100)
        out = evaluate_retry_budgets(
            [rec("zeta", 1, True), rec("alpha", 1), rec("zeta", 2, True), rec("alpha", 2)],
            p,
        )
        self.assertEqual([s.service for s in out], ["alpha", "zeta"])
        self.assertEqual(out[0].state, CircuitState.CLOSED)
        self.assertEqual(out[1].state, CircuitState.OPEN)

    def test_result_independent_of_input_order(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=100, cooldown_seconds=2)
        records = [
            rec("a", 3, True),
            rec("a", 1),
            rec("a", 3),
            rec("b", 2, True),
            rec("a", 2, True),
            rec("a", 9),
        ]
        forward = evaluate_retry_budgets(records, p)
        backward = evaluate_retry_budgets(list(reversed(records)), p)
        self.assertEqual(forward, backward)

    def test_same_timestamp_attempt_sorted_before_retry(self) -> None:
        p = RetryBudgetPolicy(max_retry_ratio=0.5, window_seconds=100)
        (status,) = evaluate_retry_budgets([rec("a", 1, True), rec("a", 1)], p)
        # one attempt then one retry: ratio 0.5, not above budget
        self.assertEqual(status.state, CircuitState.CLOSED)
        self.assertEqual(status.attempts_in_window, 2)

    def test_large_timestamps_and_integer_ratio(self) -> None:
        big = 10**30
        p = RetryBudgetPolicy(max_retry_ratio=1, window_seconds=10**30)
        (status,) = evaluate_retry_budgets([rec("a", big, True), rec("a", big + 1)], p)
        self.assertEqual(status.state, CircuitState.CLOSED)
        self.assertEqual(status.attempts_in_window, 2)

    def test_status_is_dataclass_type(self) -> None:
        (status,) = evaluate_retry_budgets([rec("a", 0)], POLICY)
        self.assertIsInstance(status, ServiceBudgetStatus)
        self.assertIsInstance(status.transitions, tuple)


if __name__ == "__main__":
    unittest.main()
