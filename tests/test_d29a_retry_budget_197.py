import dataclasses
import unittest

from repo_ready.d29a_retry_budget_197 import (
    CIRCUIT_CLOSED,
    CIRCUIT_OPEN,
    CIRCUIT_STATES,
    RETRY_BUDGET_VARIANT,
    BudgetSnapshot,
    RequestRecord,
    RetryBudgetPolicy,
    RetryBudgetTracker,
    retry_ratio,
)


def policy(**overrides: object) -> RetryBudgetPolicy:
    kwargs: dict[str, object] = {
        "window_seconds": 10,
        "max_retry_ratio": 0.5,
        "min_requests": 1,
        "cooldown_seconds": 5,
    }
    kwargs.update(overrides)
    return RetryBudgetPolicy(**kwargs)  # type: ignore[arg-type]


def rec(service: str, ts: object, retry: object = False) -> RequestRecord:
    return RequestRecord(service, ts, retry)  # type: ignore[arg-type]


class TestConstants(unittest.TestCase):
    def test_variant_identifier(self) -> None:
        self.assertEqual(RETRY_BUDGET_VARIANT, "d29a-197")

    def test_circuit_states(self) -> None:
        self.assertEqual(CIRCUIT_CLOSED, "closed")
        self.assertEqual(CIRCUIT_OPEN, "open")
        self.assertEqual(CIRCUIT_STATES, ("closed", "open"))


class TestPolicyValidation(unittest.TestCase):
    def test_valid_policy_is_stored(self) -> None:
        p = policy(window_seconds=3, max_retry_ratio=1, min_requests=2, cooldown_seconds=0)
        self.assertEqual(p.window_seconds, 3.0)
        self.assertEqual(p.max_retry_ratio, 1.0)
        self.assertEqual(p.min_requests, 2)
        self.assertEqual(p.cooldown_seconds, 0.0)

    def test_defaults(self) -> None:
        p = RetryBudgetPolicy(window_seconds=1, max_retry_ratio=0.1)
        self.assertEqual(p.min_requests, 1)
        self.assertEqual(p.cooldown_seconds, 0.0)

    def test_window_must_be_positive(self) -> None:
        for value in (0, -1, -0.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(window_seconds=value)

    def test_window_rejects_bool_and_str(self) -> None:
        for value in (True, "10", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    policy(window_seconds=value)

    def test_window_rejects_nan_and_inf(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(window_seconds=value)

    def test_window_rejects_huge_int(self) -> None:
        with self.assertRaises(ValueError):
            policy(window_seconds=10**400)

    def test_ratio_must_be_in_zero_one(self) -> None:
        for value in (0, 0.0, -0.1, 1.01, 2):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(max_retry_ratio=value)

    def test_ratio_accepts_upper_bound(self) -> None:
        self.assertEqual(policy(max_retry_ratio=1).max_retry_ratio, 1.0)

    def test_ratio_rejects_bool_and_nan(self) -> None:
        with self.assertRaises(TypeError):
            policy(max_retry_ratio=True)
        with self.assertRaises(ValueError):
            policy(max_retry_ratio=float("nan"))

    def test_min_requests_must_be_int_at_least_one(self) -> None:
        with self.assertRaises(TypeError):
            policy(min_requests=1.0)
        with self.assertRaises(TypeError):
            policy(min_requests=True)
        with self.assertRaises(ValueError):
            policy(min_requests=0)
        with self.assertRaises(ValueError):
            policy(min_requests=-3)

    def test_cooldown_must_be_non_negative_real(self) -> None:
        self.assertEqual(policy(cooldown_seconds=0).cooldown_seconds, 0.0)
        with self.assertRaises(ValueError):
            policy(cooldown_seconds=-1)
        with self.assertRaises(TypeError):
            policy(cooldown_seconds="5")
        with self.assertRaises(ValueError):
            policy(cooldown_seconds=float("inf"))

    def test_policy_is_frozen(self) -> None:
        p = policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.window_seconds = 99  # type: ignore[misc]


class TestRequestRecordValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = rec("api", 1.5, True)
        self.assertEqual((r.service, r.timestamp, r.is_retry), ("api", 1.5, True))

    def test_integer_timestamp_is_normalised_to_float(self) -> None:
        self.assertIsInstance(rec("api", 3).timestamp, float)

    def test_service_must_be_non_empty_str(self) -> None:
        for value in ("", "   ", None, 5, b"api", ["api"]):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    rec(value, 1)  # type: ignore[arg-type]

    def test_service_wrong_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            rec(["api"], 1)  # type: ignore[arg-type]

    def test_timestamp_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            rec("api", -0.001)

    def test_timestamp_rejects_nan_inf(self) -> None:
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    rec("api", value)

    def test_timestamp_rejects_bool_and_str(self) -> None:
        for value in (True, "1", None, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    rec("api", value)

    def test_timestamp_rejects_huge_int_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            rec("api", 10**400)

    def test_is_retry_must_be_exact_bool(self) -> None:
        for value in (1, 0, None, "yes", []):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    rec("api", 1, value)


class TestTrackerConstruction(unittest.TestCase):
    def test_policy_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker({"window_seconds": 1})  # type: ignore[arg-type]

    def test_policy_property(self) -> None:
        p = policy()
        self.assertIs(RetryBudgetTracker(p).policy, p)

    def test_new_tracker_has_no_services(self) -> None:
        self.assertEqual(RetryBudgetTracker(policy()).services(), ())


class TestRecordAndEvaluate(unittest.TestCase):
    def test_empty_service_evaluates_closed_and_zero(self) -> None:
        snap = RetryBudgetTracker(policy()).evaluate("api", 1)
        self.assertEqual(snap.requests, 0)
        self.assertEqual(snap.retries, 0)
        self.assertEqual(snap.retry_ratio, 0.0)
        self.assertEqual(snap.state, CIRCUIT_CLOSED)
        self.assertFalse(snap.transitioned)
        self.assertIsNone(snap.open_until)

    def test_ratio_counts_retries(self) -> None:
        t = RetryBudgetTracker(policy(max_retry_ratio=1))
        t.record(rec("api", 1, False))
        t.record(rec("api", 2, True))
        t.record(rec("api", 3, True))
        t.record(rec("api", 4, False))
        snap = t.evaluate("api", 4)
        self.assertEqual((snap.requests, snap.retries), (4, 2))
        self.assertEqual(snap.retry_ratio, 0.5)
        self.assertEqual(snap.state, CIRCUIT_CLOSED)

    def test_ratio_equal_to_budget_does_not_open(self) -> None:
        t = RetryBudgetTracker(policy(max_retry_ratio=0.5))
        t.record(rec("api", 1, True))
        t.record(rec("api", 2, False))
        self.assertEqual(t.evaluate("api", 2).state, CIRCUIT_CLOSED)

    def test_ratio_above_budget_opens_circuit(self) -> None:
        t = RetryBudgetTracker(policy(max_retry_ratio=0.5, cooldown_seconds=5))
        t.record(rec("api", 1, True))
        snap = t.evaluate("api", 1)
        self.assertEqual(snap.state, CIRCUIT_OPEN)
        self.assertTrue(snap.transitioned)
        self.assertEqual(snap.open_until, 6.0)

    def test_min_requests_gates_opening(self) -> None:
        t = RetryBudgetTracker(policy(min_requests=3, max_retry_ratio=0.5))
        t.record(rec("api", 1, True))
        t.record(rec("api", 2, True))
        self.assertEqual(t.evaluate("api", 2).state, CIRCUIT_CLOSED)
        t.record(rec("api", 3, True))
        self.assertEqual(t.evaluate("api", 3).state, CIRCUIT_OPEN)

    def test_open_circuit_stays_open_during_cooldown(self) -> None:
        t = RetryBudgetTracker(policy(window_seconds=2, cooldown_seconds=10))
        t.record(rec("api", 0, True))
        self.assertEqual(t.evaluate("api", 0).state, CIRCUIT_OPEN)
        # Window has fully expired, but cooldown still holds the circuit open.
        snap = t.evaluate("api", 5)
        self.assertEqual(snap.requests, 0)
        self.assertEqual(snap.state, CIRCUIT_OPEN)
        self.assertFalse(snap.transitioned)
        self.assertEqual(snap.open_until, 10.0)

    def test_circuit_closes_after_cooldown_when_window_healthy(self) -> None:
        t = RetryBudgetTracker(policy(window_seconds=2, cooldown_seconds=3))
        t.record(rec("api", 0, True))
        t.evaluate("api", 0)
        snap = t.evaluate("api", 3)
        self.assertEqual(snap.state, CIRCUIT_CLOSED)
        self.assertTrue(snap.transitioned)
        self.assertIsNone(snap.open_until)

    def test_circuit_reopens_after_cooldown_if_still_bad(self) -> None:
        t = RetryBudgetTracker(policy(window_seconds=10, cooldown_seconds=2))
        t.record(rec("api", 0, True))
        t.evaluate("api", 0)
        t.record(rec("api", 2, True))
        snap = t.evaluate("api", 2)
        self.assertEqual(snap.state, CIRCUIT_OPEN)
        # Cooldown expired and the circuit tripped again: state stays open,
        # so no state change is reported, but the new deadline is set.
        self.assertFalse(snap.transitioned)
        self.assertEqual(snap.open_until, 4.0)

    def test_zero_cooldown_does_not_hold_circuit(self) -> None:
        t = RetryBudgetTracker(policy(window_seconds=2, cooldown_seconds=0))
        t.record(rec("api", 0, True))
        self.assertEqual(t.evaluate("api", 0).state, CIRCUIT_OPEN)
        snap = t.evaluate("api", 5)
        self.assertEqual(snap.state, CIRCUIT_CLOSED)
        self.assertTrue(snap.transitioned)

    def test_transition_flag_false_when_state_unchanged(self) -> None:
        t = RetryBudgetTracker(policy())
        t.record(rec("api", 1, False))
        self.assertFalse(t.evaluate("api", 1).transitioned)
        self.assertFalse(t.evaluate("api", 2).transitioned)

    def test_window_is_half_open_on_the_left(self) -> None:
        # Window of 10 at now=10 covers (0, 10]: event at 0 is excluded.
        t = RetryBudgetTracker(policy(window_seconds=10, max_retry_ratio=1))
        t.record(rec("api", 0, False))
        t.record(rec("api", 10, True))
        snap = t.evaluate("api", 10)
        self.assertEqual((snap.requests, snap.retries), (1, 1))

    def test_old_events_are_pruned_from_window(self) -> None:
        t = RetryBudgetTracker(policy(window_seconds=5, max_retry_ratio=1))
        t.record(rec("api", 1, True))
        t.record(rec("api", 9, False))
        snap = t.evaluate("api", 9)
        self.assertEqual((snap.requests, snap.retries), (1, 0))

    def test_services_are_isolated(self) -> None:
        t = RetryBudgetTracker(policy())
        t.record(rec("a", 1, True))
        t.record(rec("b", 1, False))
        self.assertEqual(t.evaluate("a", 1).state, CIRCUIT_OPEN)
        self.assertEqual(t.evaluate("b", 1).state, CIRCUIT_CLOSED)

    def test_record_rejects_non_record(self) -> None:
        t = RetryBudgetTracker(policy())
        with self.assertRaises(TypeError):
            t.record(("api", 1, True))  # type: ignore[arg-type]

    def test_record_rejects_out_of_order_timestamp(self) -> None:
        t = RetryBudgetTracker(policy())
        t.record(rec("api", 5))
        with self.assertRaises(ValueError):
            t.record(rec("api", 4))

    def test_record_allows_equal_timestamp(self) -> None:
        t = RetryBudgetTracker(policy(max_retry_ratio=1))
        t.record(rec("api", 5))
        t.record(rec("api", 5, True))
        self.assertEqual(t.evaluate("api", 5).requests, 2)

    def test_out_of_order_is_checked_per_service(self) -> None:
        t = RetryBudgetTracker(policy())
        t.record(rec("a", 10))
        t.record(rec("b", 1))  # other service, earlier time: fine
        self.assertEqual(t.services(), ("a", "b"))

    def test_evaluate_rejects_time_going_backwards(self) -> None:
        t = RetryBudgetTracker(policy())
        t.evaluate("api", 10)
        with self.assertRaises(ValueError):
            t.evaluate("api", 9)

    def test_record_rejects_time_before_last_evaluation(self) -> None:
        t = RetryBudgetTracker(policy())
        t.evaluate("api", 10)
        with self.assertRaises(ValueError):
            t.record(rec("api", 9))

    def test_evaluate_validates_service_and_now(self) -> None:
        t = RetryBudgetTracker(policy())
        with self.assertRaises(ValueError):
            t.evaluate("  ", 1)
        with self.assertRaises(TypeError):
            t.evaluate(None, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            t.evaluate("api", True)
        with self.assertRaises(ValueError):
            t.evaluate("api", float("nan"))
        with self.assertRaises(ValueError):
            t.evaluate("api", -1)

    def test_snapshot_is_frozen_dataclass(self) -> None:
        snap = RetryBudgetTracker(policy()).evaluate("api", 1)
        self.assertIsInstance(snap, BudgetSnapshot)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.state = CIRCUIT_OPEN  # type: ignore[misc]


class TestRecordMany(unittest.TestCase):
    def test_records_in_order(self) -> None:
        t = RetryBudgetTracker(policy(max_retry_ratio=1))
        t.record_many([rec("api", 1), rec("api", 2, True)])
        self.assertEqual(t.evaluate("api", 2).requests, 2)

    def test_empty_iterable_is_noop(self) -> None:
        t = RetryBudgetTracker(policy())
        t.record_many([])
        self.assertEqual(t.services(), ())

    def test_rejects_string_and_non_iterable(self) -> None:
        t = RetryBudgetTracker(policy())
        with self.assertRaises(TypeError):
            t.record_many("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            t.record_many(42)  # type: ignore[arg-type]

    def test_rejects_non_record_item(self) -> None:
        t = RetryBudgetTracker(policy())
        with self.assertRaises(TypeError):
            t.record_many([rec("api", 1), {"service": "api"}])  # type: ignore[list-item]


class TestEvaluateAllAndOrdering(unittest.TestCase):
    def test_services_sorted(self) -> None:
        t = RetryBudgetTracker(policy())
        for name in ("zeta", "alpha", "mid"):
            t.record(rec(name, 1))
        self.assertEqual(t.services(), ("alpha", "mid", "zeta"))

    def test_evaluate_all_is_sorted_and_deterministic(self) -> None:
        def build() -> tuple[BudgetSnapshot, ...]:
            t = RetryBudgetTracker(policy())
            t.record(rec("b", 1, True))
            t.record(rec("a", 1, False))
            t.record(rec("c", 1, True))
            return t.evaluate_all(1)

        first = build()
        self.assertEqual(tuple(s.service for s in first), ("a", "b", "c"))
        self.assertEqual(first, build())

    def test_evaluate_all_empty_tracker(self) -> None:
        self.assertEqual(RetryBudgetTracker(policy()).evaluate_all(0), ())

    def test_evaluate_all_validates_now(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker(policy()).evaluate_all(-1)


class TestRetryRatioHelper(unittest.TestCase):
    def test_ratio_inside_window(self) -> None:
        records = [rec("api", 1, True), rec("api", 5, False), rec("api", 8, True)]
        self.assertAlmostEqual(retry_ratio(records, 10, 8), 2 / 3)

    def test_records_outside_window_are_excluded(self) -> None:
        records = [rec("api", 1, True), rec("api", 9, False)]
        self.assertEqual(retry_ratio(records, 5, 9), 0.0)

    def test_records_after_now_are_excluded(self) -> None:
        records = [rec("api", 5, True), rec("api", 20, False)]
        self.assertEqual(retry_ratio(records, 100, 10), 1.0)

    def test_empty_records_give_zero(self) -> None:
        self.assertEqual(retry_ratio([], 10, 1), 0.0)

    def test_validates_window_and_now(self) -> None:
        with self.assertRaises(ValueError):
            retry_ratio([], 0, 1)
        with self.assertRaises(TypeError):
            retry_ratio([], "10", 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            retry_ratio([], 10, float("inf"))

    def test_rejects_non_iterable_and_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            retry_ratio(5, 10, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            retry_ratio(["api"], 10, 1)  # type: ignore[list-item]

    def test_validates_records_outside_window_too(self) -> None:
        # Even a record that cannot affect the result must be a RequestRecord.
        with self.assertRaises(TypeError):
            retry_ratio([rec("api", 1, True), object()], 1, 100)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
