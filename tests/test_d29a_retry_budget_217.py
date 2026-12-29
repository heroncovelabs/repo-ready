import dataclasses
import unittest

from repo_ready.d29a_retry_budget_217 import (
    CLOSED,
    HALF_OPEN,
    MAX_MIN_ATTEMPTS,
    MAX_SECONDS,
    OPEN,
    STATES,
    AttemptRecord,
    BudgetPolicy,
    CircuitSnapshot,
    RetryBudgetTracker,
    evaluate_retry_budgets,
)


def policy(**overrides: object) -> BudgetPolicy:
    values: dict[str, object] = {
        "retry_budget_ratio": 0.5,
        "window_s": 10.0,
        "min_attempts": 4,
        "cooldown_s": 5.0,
    }
    values.update(overrides)
    return BudgetPolicy(**values)  # type: ignore[arg-type]


def rec(service: str = "api", t: float = 0.0, retry: bool = False, failed: bool = False) -> AttemptRecord:
    return AttemptRecord(service=service, timestamp_s=t, is_retry=retry, failed=failed)


class TestBudgetPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        p = BudgetPolicy()
        self.assertEqual(p.retry_budget_ratio, 0.2)
        self.assertEqual(p.window_s, 60.0)
        self.assertEqual(p.min_attempts, 10)
        self.assertEqual(p.cooldown_s, 30.0)

    def test_int_ratio_one_is_accepted_and_stored_as_float(self) -> None:
        p = BudgetPolicy(retry_budget_ratio=1)
        self.assertIsInstance(p.retry_budget_ratio, float)
        self.assertEqual(p.retry_budget_ratio, 1.0)

    def test_ratio_must_be_in_zero_one(self) -> None:
        for value in (0, 0.0, -0.1, 1.5, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BudgetPolicy(retry_budget_ratio=value)

    def test_ratio_rejects_wrong_type(self) -> None:
        for value in (True, "0.5", None, [0.5]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BudgetPolicy(retry_budget_ratio=value)

    def test_window_must_be_positive_and_bounded(self) -> None:
        for value in (0, 0.0, -1, float("nan"), MAX_SECONDS * 10):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BudgetPolicy(window_s=value)

    def test_huge_int_duration_is_range_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            BudgetPolicy(window_s=10**400)
        with self.assertRaises(ValueError):
            BudgetPolicy(cooldown_s=10**400)

    def test_cooldown_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BudgetPolicy(cooldown_s=0)

    def test_duration_rejects_wrong_type(self) -> None:
        for value in (True, "10", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BudgetPolicy(window_s=value)
                with self.assertRaises(TypeError):
                    BudgetPolicy(cooldown_s=value)

    def test_min_attempts_bounds_and_type(self) -> None:
        for value in (0, -3, MAX_MIN_ATTEMPTS + 1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BudgetPolicy(min_attempts=value)
        for value in (True, 2.0, "4", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BudgetPolicy(min_attempts=value)

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy().min_attempts = 1  # type: ignore[misc]


class TestAttemptRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = AttemptRecord("svc", 3, True, False)
        self.assertEqual(r.timestamp_s, 3)
        self.assertTrue(r.is_retry)

    def test_empty_or_non_string_service_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord("", 0.0)
        for value in (None, 1, b"api", ["api"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    AttemptRecord(value, 0.0)  # type: ignore[arg-type]

    def test_timestamp_must_be_finite_non_negative(self) -> None:
        for value in (-0.5, float("nan"), float("inf"), MAX_SECONDS * 2):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    AttemptRecord("svc", value)

    def test_huge_int_timestamp_is_range_error(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord("svc", 10**400)

    def test_timestamp_rejects_wrong_type(self) -> None:
        for value in (True, "1", None, [1.0]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    AttemptRecord("svc", value)  # type: ignore[arg-type]

    def test_flags_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord("svc", 0.0, is_retry=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            AttemptRecord("svc", 0.0, failed="yes")  # type: ignore[arg-type]

    def test_record_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec().failed = True  # type: ignore[misc]


class TestTrackerConstruction(unittest.TestCase):
    def test_requires_budget_policy(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker({"retry_budget_ratio": 0.5})  # type: ignore[arg-type]

    def test_policy_property(self) -> None:
        p = policy()
        self.assertIs(RetryBudgetTracker(p).policy, p)


class TestRecordingAndRatio(unittest.TestCase):
    def test_empty_tracker_snapshots_are_empty(self) -> None:
        self.assertEqual(RetryBudgetTracker(policy()).snapshots(0), ())

    def test_unknown_service_is_closed_with_zero_counts(self) -> None:
        snap = RetryBudgetTracker(policy()).snapshot("nobody", 0)
        self.assertEqual(snap, CircuitSnapshot("nobody", CLOSED, 0, 0, 0.0, None))

    def test_ratio_counts_retries_over_attempts(self) -> None:
        t = RetryBudgetTracker(policy(min_attempts=100))
        for ts, retry in ((0, False), (1, True), (2, False), (3, True)):
            t.record(rec(t=ts, retry=retry))
        snap = t.snapshot("api", 3)
        self.assertEqual((snap.attempts, snap.retries), (4, 2))
        self.assertEqual(snap.retry_ratio, 0.5)

    def test_window_slides_old_attempts_out(self) -> None:
        t = RetryBudgetTracker(policy(window_s=10.0, min_attempts=100))
        t.record(rec(t=0, retry=True))
        t.record(rec(t=5))
        self.assertEqual(t.snapshot("api", 9).attempts, 2)
        # attempt at t=0 is at the cutoff for now=10 and leaves the window
        snap = t.snapshot("api", 10)
        self.assertEqual((snap.attempts, snap.retries), (1, 0))

    def test_record_returns_state(self) -> None:
        t = RetryBudgetTracker(policy())
        self.assertEqual(t.record(rec(t=0)), CLOSED)

    def test_record_rejects_non_record(self) -> None:
        t = RetryBudgetTracker(policy())
        for value in (None, ("api", 0.0), {"service": "api"}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    t.record(value)  # type: ignore[arg-type]

    def test_out_of_order_record_rejected(self) -> None:
        t = RetryBudgetTracker(policy())
        t.record(rec(t=5))
        with self.assertRaises(ValueError):
            t.record(rec(t=4))

    def test_same_timestamp_is_allowed(self) -> None:
        t = RetryBudgetTracker(policy(min_attempts=100))
        t.record(rec(t=5))
        t.record(rec(t=5, retry=True))
        self.assertEqual(t.snapshot("api", 5).attempts, 2)

    def test_query_earlier_than_clock_rejected(self) -> None:
        t = RetryBudgetTracker(policy())
        t.state("api", 10)
        with self.assertRaises(ValueError):
            t.state("api", 9)
        with self.assertRaises(ValueError):
            t.record(rec(t=9))

    def test_services_are_independent(self) -> None:
        t = RetryBudgetTracker(policy(min_attempts=2))
        for ts in range(4):
            t.record(rec("a", ts, retry=True))
        t.record(rec("b", 0))
        self.assertEqual(t.state("a", 3), OPEN)
        self.assertEqual(t.state("b", 3), CLOSED)


class TestCircuitTransitions(unittest.TestCase):
    def test_opens_when_ratio_exceeds_budget_with_enough_attempts(self) -> None:
        t = RetryBudgetTracker(policy(retry_budget_ratio=0.5, min_attempts=4))
        self.assertEqual(t.record(rec(t=0)), CLOSED)
        self.assertEqual(t.record(rec(t=1, retry=True)), CLOSED)
        self.assertEqual(t.record(rec(t=2, retry=True)), CLOSED)
        # 3 attempts < min_attempts: no trip yet even though ratio is 2/3
        # 4th attempt: 3/4 > 0.5 with min_attempts reached
        self.assertEqual(t.record(rec(t=3, retry=True)), OPEN)
        self.assertEqual(t.snapshot("api", 3).opened_at_s, 3.0)

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        t = RetryBudgetTracker(policy(retry_budget_ratio=0.5, min_attempts=4))
        t.record(rec(t=0))
        t.record(rec(t=1, retry=True))
        t.record(rec(t=2))
        self.assertEqual(t.record(rec(t=3, retry=True)), CLOSED)  # 2/4 == 0.5

    def test_open_refuses_retries_until_cooldown(self) -> None:
        t = RetryBudgetTracker(policy(retry_budget_ratio=0.1, min_attempts=1, cooldown_s=5.0))
        t.record(rec(t=0, retry=True))
        self.assertEqual(t.state("api", 0), OPEN)
        self.assertFalse(t.allow_retry("api", 4.9))
        self.assertEqual(t.state("api", 5), HALF_OPEN)
        self.assertTrue(t.allow_retry("api", 5))

    def test_closed_allows_retries(self) -> None:
        t = RetryBudgetTracker(policy())
        self.assertTrue(t.allow_retry("api", 0))

    def test_successful_probe_closes_and_clears_window(self) -> None:
        t = RetryBudgetTracker(policy(retry_budget_ratio=0.1, min_attempts=1, cooldown_s=5.0))
        t.record(rec(t=0, retry=True))
        self.assertEqual(t.record(rec(t=5, failed=False)), CLOSED)
        snap = t.snapshot("api", 5)
        self.assertEqual((snap.attempts, snap.retries), (1, 0))
        self.assertIsNone(snap.opened_at_s)

    def test_failed_probe_reopens_with_new_open_time(self) -> None:
        t = RetryBudgetTracker(policy(retry_budget_ratio=0.1, min_attempts=1, cooldown_s=5.0))
        t.record(rec(t=0, retry=True))
        self.assertEqual(t.record(rec(t=6, failed=True)), OPEN)
        self.assertEqual(t.snapshot("api", 6).opened_at_s, 6.0)
        self.assertEqual(t.state("api", 10), OPEN)
        self.assertEqual(t.state("api", 11), HALF_OPEN)

    def test_half_open_state_without_probe_is_reported(self) -> None:
        t = RetryBudgetTracker(policy(retry_budget_ratio=0.1, min_attempts=1, cooldown_s=5.0))
        t.record(rec(t=0, retry=True))
        self.assertEqual(t.state("api", 7), HALF_OPEN)

    def test_closed_circuit_can_trip_by_aging_out_non_retries(self) -> None:
        t = RetryBudgetTracker(policy(retry_budget_ratio=0.5, window_s=10.0, min_attempts=2))
        t.record(rec(t=0))
        t.record(rec(t=1, retry=True))
        self.assertEqual(t.state("api", 1), CLOSED)  # 1/2 == 0.5, not above budget
        # at t=10 the non-retry at t=0 leaves the window; only the retry remains
        self.assertEqual(t.state("api", 10), CLOSED)  # 1 attempt < min_attempts
        t.record(rec(t=10, retry=True))
        self.assertEqual(t.state("api", 10), OPEN)

    def test_open_circuit_still_records_attempts(self) -> None:
        t = RetryBudgetTracker(policy(retry_budget_ratio=0.1, min_attempts=1, cooldown_s=50.0))
        t.record(rec(t=0, retry=True))
        t.record(rec(t=1))
        self.assertEqual(t.snapshot("api", 1).attempts, 2)
        self.assertEqual(t.state("api", 1), OPEN)

    def test_state_values_are_known(self) -> None:
        self.assertEqual(STATES, {CLOSED, OPEN, HALF_OPEN})

    def test_state_rejects_bad_arguments(self) -> None:
        t = RetryBudgetTracker(policy())
        with self.assertRaises(TypeError):
            t.state(None, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            t.state("", 0)
        with self.assertRaises(TypeError):
            t.state("api", "0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            t.state("api", -1)
        with self.assertRaises(ValueError):
            t.state("api", float("nan"))
        with self.assertRaises(ValueError):
            t.state("api", 10**400)

    def test_allow_retry_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(policy()).allow_retry("api", None)  # type: ignore[arg-type]


class TestSnapshotsAndOrdering(unittest.TestCase):
    def test_snapshots_sorted_by_service_name(self) -> None:
        t = RetryBudgetTracker(policy())
        for name in ("zeta", "alpha", "mid"):
            t.record(rec(name, 0))
        names = [s.service for s in t.snapshots(0)]
        self.assertEqual(names, ["alpha", "mid", "zeta"])

    def test_snapshot_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(policy()).snapshots(True)  # type: ignore[arg-type]

    def test_snapshot_is_frozen(self) -> None:
        snap = CircuitSnapshot("api", CLOSED, 0, 0, 0.0, None)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.state = OPEN  # type: ignore[misc]


class TestEvaluateRetryBudgets(unittest.TestCase):
    def test_empty_input_gives_empty_result(self) -> None:
        self.assertEqual(evaluate_retry_budgets([], policy(), 0), ())

    def test_result_independent_of_input_order(self) -> None:
        records = [
            rec("b", 1, retry=True),
            rec("a", 0),
            rec("a", 1, retry=True),
            rec("b", 0),
            rec("a", 1, retry=False, failed=True),
        ]
        first = evaluate_retry_budgets(records, policy(min_attempts=2), 5)
        second = evaluate_retry_budgets(list(reversed(records)), policy(min_attempts=2), 5)
        self.assertEqual(first, second)

    def test_matches_manual_replay(self) -> None:
        # retries from t=2; at t=3 the ratio is 2/4 (not above 0.5), at t=4 it is 3/5
        records = [rec("api", t, retry=(t >= 2)) for t in range(6)]
        result = evaluate_retry_budgets(records, policy(retry_budget_ratio=0.5, min_attempts=4), 5)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].state, OPEN)
        self.assertEqual(result[0].opened_at_s, 4.0)

    def test_accepts_tuple_and_generator(self) -> None:
        records = (rec("api", 0),)
        self.assertEqual(len(evaluate_retry_budgets(records, policy(), 0)), 1)
        self.assertEqual(len(evaluate_retry_budgets((r for r in records), policy(), 0)), 1)

    def test_rejects_string_as_records(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets("api", policy(), 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(b"api", policy(), 0)  # type: ignore[arg-type]

    def test_rejects_non_record_elements(self) -> None:
        for bad in ([["api", 0.0]], [None], [{"service": "api"}], [rec(), "api"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    evaluate_retry_budgets(bad, policy(), 0)  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(None, policy(), 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_retry_budgets(5, policy(), 0)  # type: ignore[arg-type]

    def test_rejects_wrong_policy_type(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], {"min_attempts": 1}, 0)  # type: ignore[arg-type]

    def test_now_must_not_precede_records(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([rec(t=5)], policy(), 4)

    def test_now_validation(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_retry_budgets([], policy(), "5")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], policy(), float("inf"))
        with self.assertRaises(ValueError):
            evaluate_retry_budgets([], policy(), 10**400)


if __name__ == "__main__":
    unittest.main()
