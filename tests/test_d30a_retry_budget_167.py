import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_retry_budget_167 import (
    CLOSED,
    OPEN,
    CircuitTransition,
    RequestRecord,
    RetryBudgetPolicy,
    ServiceBudgetStatus,
    evaluate_retry_budgets,
    parse_record,
    parse_records,
    simulate_circuit,
)


def rec(service: str, timestamp: int, is_retry: bool = False) -> RequestRecord:
    return RequestRecord(service=service, timestamp=timestamp, is_retry=is_retry)


class TestRetryBudgetPolicy(unittest.TestCase):
    def test_accepts_boundaries(self) -> None:
        self.assertEqual(RetryBudgetPolicy(1, 0.0).min_requests, 1)
        self.assertEqual(RetryBudgetPolicy(60, 1, 5).max_retry_ratio, 1)

    def test_is_frozen(self) -> None:
        policy = RetryBudgetPolicy(10, 0.5)
        with self.assertRaises(FrozenInstanceError):
            policy.window_s = 5  # type: ignore[misc]

    def test_rejects_bad_window(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RetryBudgetPolicy(value, 0.5)
        for value in (1.5, "10", True, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                RetryBudgetPolicy(value, 0.5)  # type: ignore[arg-type]

    def test_rejects_bad_ratio(self) -> None:
        for value in (-0.01, 1.01, math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RetryBudgetPolicy(10, value)
        for value in ("0.5", True, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                RetryBudgetPolicy(10, value)  # type: ignore[arg-type]

    def test_rejects_bad_min_requests(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetPolicy(10, 0.5, 0)
        with self.assertRaises(TypeError):
            RetryBudgetPolicy(10, 0.5, False)


class TestRequestRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = rec("api-gw.v2_east", 0, True)
        self.assertEqual(record.service, "api-gw.v2_east")
        self.assertTrue(record.is_retry)

    def test_rejects_bad_service(self) -> None:
        for name in ("", "API", "-api", "api-", "a b", "api\n", " api", "a" * 65):
            with self.subTest(name=name), self.assertRaises(ValueError):
                rec(name, 0)
        with self.assertRaises(TypeError):
            rec(None, 0)  # type: ignore[arg-type]

    def test_accepts_service_length_limits(self) -> None:
        self.assertEqual(rec("a", 0).service, "a")
        self.assertEqual(len(rec("a" * 64, 0).service), 64)

    def test_rejects_bad_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            rec("api", -1)
        for value in (1.0, "1", True):
            with self.subTest(value=value), self.assertRaises(TypeError):
                rec("api", value)  # type: ignore[arg-type]

    def test_rejects_non_bool_retry(self) -> None:
        for value in (0, 1, "yes", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                RequestRecord("api", 0, value)  # type: ignore[arg-type]


class TestParseRecords(unittest.TestCase):
    def test_parses_mapping(self) -> None:
        raw = {"service": "api", "timestamp": 5, "is_retry": False}
        self.assertEqual(parse_record(raw), rec("api", 5))

    def test_empty_input(self) -> None:
        self.assertEqual(parse_records([]), [])

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            parse_record(["api", 5, False])

    def test_rejects_missing_and_unknown_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing keys: is_retry"):
            parse_record({"service": "api", "timestamp": 5})
        with self.assertRaisesRegex(ValueError, "unknown keys: extra"):
            parse_record({"service": "api", "timestamp": 5, "is_retry": False, "extra": 1})

    def test_reports_index_of_malformed_record(self) -> None:
        raws = [
            {"service": "api", "timestamp": 1, "is_retry": False},
            {"service": "api", "timestamp": "2", "is_retry": False},
        ]
        with self.assertRaisesRegex(TypeError, "^record 1: timestamp"):
            parse_records(raws)
        with self.assertRaisesRegex(ValueError, "^record 0: invalid service"):
            parse_records([{"service": "", "timestamp": 1, "is_retry": False}])


class TestSimulateCircuit(unittest.TestCase):
    def test_empty_records(self) -> None:
        self.assertEqual(simulate_circuit([], {"api": RetryBudgetPolicy(10, 0.5)}), [])

    def test_opens_when_ratio_exceeds_budget_and_closes_when_within(self) -> None:
        policies = {"api": RetryBudgetPolicy(10, 0.5, min_requests=2)}
        records = [
            rec("api", 0, True),  # 1 request: below min_requests
            rec("api", 1, True),  # 2/2 retries -> open
            rec("api", 2),  # 2/3 -> still open
            rec("api", 3),  # 2/4 == budget -> close
        ]
        self.assertEqual(
            simulate_circuit(records, policies),
            [
                CircuitTransition("api", 1, CLOSED, OPEN, 2, 2, 1.0),
                CircuitTransition("api", 3, OPEN, CLOSED, 4, 2, 0.5),
            ],
        )

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        policies = {"api": RetryBudgetPolicy(10, 0.5)}
        records = [rec("api", 0), rec("api", 1, True)]
        self.assertEqual(simulate_circuit(records, policies), [])

    def test_zero_budget_opens_on_first_retry(self) -> None:
        policies = {"api": RetryBudgetPolicy(10, 0.0)}
        transitions = simulate_circuit([rec("api", 0), rec("api", 4, True)], policies)
        self.assertEqual([(t.timestamp, t.to_state) for t in transitions], [(4, OPEN)])

    def test_full_budget_never_opens(self) -> None:
        policies = {"api": RetryBudgetPolicy(10, 1.0)}
        self.assertEqual(simulate_circuit([rec("api", t, True) for t in range(5)], policies), [])

    def test_old_records_expire_at_window_boundary(self) -> None:
        policies = {"api": RetryBudgetPolicy(10, 0.5)}
        records = [rec("api", 0, True), rec("api", 10)]
        # The retry at t=0 falls outside (0, 10] so the window holds 1 clean request.
        transitions = simulate_circuit(records, policies)
        self.assertEqual(
            transitions,
            [
                CircuitTransition("api", 0, CLOSED, OPEN, 1, 1, 1.0),
                CircuitTransition("api", 10, OPEN, CLOSED, 1, 0, 0.0),
            ],
        )

    def test_record_just_inside_window_is_kept(self) -> None:
        policies = {"api": RetryBudgetPolicy(10, 0.5)}
        transitions = simulate_circuit([rec("api", 0, True), rec("api", 9)], policies)
        self.assertEqual(transitions[-1], CircuitTransition("api", 9, OPEN, CLOSED, 2, 1, 0.5))

    def test_order_is_deterministic_regardless_of_input_order(self) -> None:
        policies = {
            "billing": RetryBudgetPolicy(5, 0.0),
            "auth": RetryBudgetPolicy(5, 0.0),
        }
        records = [rec("billing", 3, True), rec("auth", 3, True), rec("auth", 1, True)]
        expected = [
            CircuitTransition("auth", 1, CLOSED, OPEN, 1, 1, 1.0),
            CircuitTransition("billing", 3, CLOSED, OPEN, 1, 1, 1.0),
        ]
        self.assertEqual(simulate_circuit(records, policies), expected)
        self.assertEqual(simulate_circuit(list(reversed(records)), policies), expected)

    def test_same_timestamp_keeps_input_order(self) -> None:
        policies = {"api": RetryBudgetPolicy(10, 0.5)}
        transitions = simulate_circuit([rec("api", 0, True), rec("api", 0)], policies)
        self.assertEqual(
            [(t.to_state, t.requests) for t in transitions], [(OPEN, 1), (CLOSED, 2)]
        )

    def test_services_are_tracked_independently(self) -> None:
        policies = {"a": RetryBudgetPolicy(10, 0.5), "b": RetryBudgetPolicy(10, 0.5)}
        records = [rec("a", 0, True), rec("b", 1), rec("b", 2)]
        self.assertEqual([t.service for t in simulate_circuit(records, policies)], ["a"])

    def test_accepts_generator_input(self) -> None:
        policies = {"api": RetryBudgetPolicy(10, 0.0)}
        transitions = simulate_circuit((rec("api", t, True) for t in range(3)), policies)
        self.assertEqual(len(transitions), 1)

    def test_rejects_unknown_service(self) -> None:
        with self.assertRaisesRegex(ValueError, "no budget defined for service 'other'"):
            simulate_circuit([rec("other", 0)], {"api": RetryBudgetPolicy(10, 0.5)})

    def test_rejects_malformed_inputs(self) -> None:
        policy = RetryBudgetPolicy(10, 0.5)
        raw = {"service": "api", "timestamp": 0, "is_retry": False}
        with self.assertRaises(TypeError):
            simulate_circuit([raw], {"api": policy})  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            simulate_circuit([], {"api": {"window_s": 10}})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            simulate_circuit([], {"Bad Name": policy})


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_no_records_reports_closed_status_for_every_policy(self) -> None:
        policies = {"b": RetryBudgetPolicy(10, 0.2), "a": RetryBudgetPolicy(10, 0.3)}
        self.assertEqual(
            evaluate_retry_budgets([], policies, now=0),
            [
                ServiceBudgetStatus("a", 0, 0, 0.0, 0.3, CLOSED),
                ServiceBudgetStatus("b", 0, 0, 0.0, 0.2, CLOSED),
            ],
        )

    def test_empty_policies(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], {}, now=100), [])

    def test_snapshot_uses_sliding_window(self) -> None:
        policies = {
            "api": RetryBudgetPolicy(60, 0.25, min_requests=4),
            "db": RetryBudgetPolicy(60, 0.25, min_requests=4),
        }
        records = [
            rec("api", 40, True),  # expired at now=100
            rec("api", 41, True),
            rec("api", 50, True),
            rec("api", 60),
            rec("api", 99),
            rec("db", 90, True),
            rec("db", 95, True),
        ]
        self.assertEqual(
            evaluate_retry_budgets(records, policies, now=100),
            [
                ServiceBudgetStatus("api", 4, 2, 0.5, 0.25, OPEN),
                ServiceBudgetStatus("db", 2, 2, 1.0, 0.25, CLOSED),
            ],
        )

    def test_record_at_now_is_included(self) -> None:
        policies = {"api": RetryBudgetPolicy(1, 0.0)}
        [status] = evaluate_retry_budgets([rec("api", 0), rec("api", 7, True)], policies, now=7)
        self.assertEqual((status.requests, status.retries, status.state), (1, 1, OPEN))

    def test_rejects_future_records(self) -> None:
        with self.assertRaisesRegex(ValueError, "after now=5"):
            evaluate_retry_budgets([rec("api", 6)], {"api": RetryBudgetPolicy(10, 0.5)}, now=5)

    def test_rejects_bad_now(self) -> None:
        policies = {"api": RetryBudgetPolicy(10, 0.5)}
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], policies, now=-1)
        for value in (1.5, "1", True):
            with self.subTest(value=value), self.assertRaises(TypeError):
                evaluate_retry_budgets([], policies, now=value)  # type: ignore[arg-type]

    def test_rejects_malformed_policies(self) -> None:
        for policies in ({"api": {"window_s": 10}}, [("api", RetryBudgetPolicy(10, 0.5))]):
            with self.subTest(policies=policies), self.assertRaises(TypeError):
                evaluate_retry_budgets([], policies, now=0)  # type: ignore[arg-type]

    def test_agrees_with_final_simulated_state(self) -> None:
        policies = {"api": RetryBudgetPolicy(5, 0.4, min_requests=3)}
        records = [rec("api", t, t % 2 == 0) for t in range(12)]
        transitions = simulate_circuit(records, policies)
        final_state = transitions[-1].to_state if transitions else CLOSED
        [status] = evaluate_retry_budgets(records, policies, now=11)
        self.assertEqual(status.state, final_state)


if __name__ == "__main__":
    unittest.main()
