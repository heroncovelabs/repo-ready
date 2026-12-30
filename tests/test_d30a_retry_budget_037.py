import unittest

from repo_ready.d30a_retry_budget_037 import (
    AttemptRecord,
    CircuitState,
    RetryBudgetPolicy,
    RetryBudgetTracker,
    ServiceStatus,
    window_retry_ratio,
)


def att(service: str, ts: float, retry: bool = False) -> AttemptRecord:
    return AttemptRecord(service=service, timestamp=ts, is_retry=retry)


def policy(**kw) -> RetryBudgetPolicy:
    base = dict(window_seconds=10.0, max_retry_ratio=0.5, min_samples=2, cooldown_seconds=5.0)
    base.update(kw)
    return RetryBudgetPolicy(**base)


class TestAttemptRecordValidation(unittest.TestCase):
    def test_valid_record_is_normalised_to_float(self) -> None:
        r = AttemptRecord(service="api", timestamp=3, is_retry=True)
        self.assertEqual(r.timestamp, 3.0)
        self.assertIsInstance(r.timestamp, float)

    def test_rejects_blank_service(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord(service="  ", timestamp=0.0, is_retry=False)

    def test_rejects_non_str_service(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service=["api"], timestamp=0.0, is_retry=False)

    def test_rejects_bool_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="api", timestamp=True, is_retry=False)

    def test_rejects_string_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            AttemptRecord(service="api", timestamp="1", is_retry=False)

    def test_rejects_negative_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord(service="api", timestamp=-0.1, is_retry=False)

    def test_rejects_nan_and_inf_timestamp(self) -> None:
        for ts in (float("nan"), float("inf")):
            with self.subTest(ts=ts):
                with self.assertRaises(ValueError):
                    AttemptRecord(service="api", timestamp=ts, is_retry=False)

    def test_rejects_huge_int_timestamp_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            AttemptRecord(service="api", timestamp=10**400, is_retry=False)

    def test_rejects_non_bool_is_retry(self) -> None:
        for value in (1, 0, "yes", None, []):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    AttemptRecord(service="api", timestamp=0.0, is_retry=value)


class TestPolicyValidation(unittest.TestCase):
    def test_valid_policy(self) -> None:
        p = policy()
        self.assertEqual(p.window_seconds, 10.0)
        self.assertEqual(p.min_samples, 2)

    def test_default_min_samples_and_cooldown(self) -> None:
        p = RetryBudgetPolicy(window_seconds=1, max_retry_ratio=0.1)
        self.assertEqual(p.min_samples, 1)
        self.assertEqual(p.cooldown_seconds, 0.0)

    def test_window_must_be_positive(self) -> None:
        for value in (0, -1, 0.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(window_seconds=value)

    def test_window_rejects_bool_and_str(self) -> None:
        for value in (True, "10"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    policy(window_seconds=value)

    def test_ratio_bounds(self) -> None:
        for value in (-0.01, 1.01):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(max_retry_ratio=value)
        self.assertEqual(policy(max_retry_ratio=0).max_retry_ratio, 0.0)
        self.assertEqual(policy(max_retry_ratio=1).max_retry_ratio, 1.0)

    def test_ratio_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            policy(max_retry_ratio=float("nan"))

    def test_min_samples_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            policy(min_samples=0)
        for value in (1.0, True, "2"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    policy(min_samples=value)

    def test_cooldown_must_be_non_negative(self) -> None:
        with self.assertRaises(ValueError):
            policy(cooldown_seconds=-1)
        with self.assertRaises(TypeError):
            policy(cooldown_seconds=None)


class TestWindowRetryRatio(unittest.TestCase):
    def test_empty_window_has_zero_ratio(self) -> None:
        self.assertEqual(window_retry_ratio([], 5.0, 10.0), (0, 0, 0.0))

    def test_counts_retries_in_window(self) -> None:
        attempts = [att("a", 1), att("a", 2, True), att("a", 3, True), att("a", 4)]
        self.assertEqual(window_retry_ratio(attempts, 5.0, 10.0), (4, 2, 0.5))

    def test_window_lower_bound_is_exclusive(self) -> None:
        # window (now - w, now] with now=10, w=5 -> (5, 10]
        attempts = [att("a", 5.0, True), att("a", 5.5), att("a", 10.0, True)]
        self.assertEqual(window_retry_ratio(attempts, 10.0, 5.0), (2, 1, 0.5))

    def test_upper_bound_is_inclusive(self) -> None:
        self.assertEqual(window_retry_ratio([att("a", 10.0, True)], 10.0, 5.0), (1, 1, 1.0))

    def test_rejects_future_attempt(self) -> None:
        with self.assertRaises(ValueError):
            window_retry_ratio([att("a", 11.0)], 10.0, 5.0)

    def test_rejects_non_record_items(self) -> None:
        with self.assertRaises(TypeError):
            window_retry_ratio([("a", 1.0, False)], 10.0, 5.0)

    def test_rejects_nested_list_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            window_retry_ratio([[att("a", 1.0)]], 10.0, 5.0)

    def test_rejects_single_record_and_string_as_iterable(self) -> None:
        with self.assertRaises(TypeError):
            window_retry_ratio(att("a", 1.0), 10.0, 5.0)
        with self.assertRaises(TypeError):
            window_retry_ratio("abc", 10.0, 5.0)

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            window_retry_ratio(None, 10.0, 5.0)

    def test_rejects_bad_now_and_window(self) -> None:
        with self.assertRaises(TypeError):
            window_retry_ratio([], True, 5.0)
        with self.assertRaises(ValueError):
            window_retry_ratio([], -1.0, 5.0)
        with self.assertRaises(ValueError):
            window_retry_ratio([], 1.0, 0.0)
        with self.assertRaises(ValueError):
            window_retry_ratio([], 1.0, float("inf"))


class TestTrackerConstruction(unittest.TestCase):
    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker({"window_seconds": 1})

    def test_empty_observe_returns_empty_tuple(self) -> None:
        tracker = RetryBudgetTracker(policy())
        self.assertEqual(tracker.observe(0.0), ())

    def test_policy_property(self) -> None:
        p = policy()
        self.assertIs(RetryBudgetTracker(p).policy, p)


class TestTrackerObserveValidation(unittest.TestCase):
    def test_rejects_string_attempts(self) -> None:
        tracker = RetryBudgetTracker(policy())
        with self.assertRaises(TypeError):
            tracker.observe(1.0, "abc")

    def test_rejects_single_record_as_attempts(self) -> None:
        tracker = RetryBudgetTracker(policy())
        with self.assertRaises(TypeError):
            tracker.observe(1.0, att("a", 1.0))

    def test_rejects_non_record_entries_before_mutating(self) -> None:
        tracker = RetryBudgetTracker(policy())
        with self.assertRaises(TypeError):
            tracker.observe(1.0, [att("a", 1.0), ["a", 1.0]])
        self.assertEqual(tracker.observe(1.0), ())

    def test_rejects_future_record(self) -> None:
        tracker = RetryBudgetTracker(policy())
        with self.assertRaises(ValueError):
            tracker.observe(1.0, [att("a", 2.0)])

    def test_rejects_decreasing_now(self) -> None:
        tracker = RetryBudgetTracker(policy())
        tracker.observe(5.0)
        with self.assertRaises(ValueError):
            tracker.observe(4.0)

    def test_rejects_bad_now(self) -> None:
        tracker = RetryBudgetTracker(policy())
        for value in (None, "1", False, float("nan")):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    tracker.observe(value)
        with self.assertRaises(ValueError):
            tracker.observe(-1.0)


class TestCircuitTransitions(unittest.TestCase):
    def test_stays_closed_below_min_samples(self) -> None:
        tracker = RetryBudgetTracker(policy(min_samples=3))
        statuses = tracker.observe(1.0, [att("a", 0.5, True), att("a", 1.0, True)])
        self.assertEqual(statuses[0].state, CircuitState.CLOSED)
        self.assertEqual(statuses[0].retry_ratio, 1.0)

    def test_trips_open_when_ratio_exceeds_budget(self) -> None:
        tracker = RetryBudgetTracker(policy())
        statuses = tracker.observe(2.0, [att("a", 1.0), att("a", 2.0, True), att("a", 2.0, True)])
        s = statuses[0]
        self.assertEqual(s.state, CircuitState.OPEN)
        self.assertEqual(s.opened_at, 2.0)
        self.assertEqual((s.attempts, s.retries), (3, 2))

    def test_ratio_equal_to_budget_does_not_trip(self) -> None:
        tracker = RetryBudgetTracker(policy(max_retry_ratio=0.5))
        statuses = tracker.observe(2.0, [att("a", 1.0), att("a", 2.0, True)])
        self.assertEqual(statuses[0].state, CircuitState.CLOSED)

    def test_open_moves_to_half_open_after_cooldown(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=100, cooldown_seconds=5))
        tracker.observe(1.0, [att("a", 1.0, True), att("a", 1.0, True)])
        still_open = tracker.observe(5.9)[0]
        self.assertEqual(still_open.state, CircuitState.OPEN)
        half = tracker.observe(6.0)[0]
        self.assertEqual(half.state, CircuitState.HALF_OPEN)
        self.assertEqual(half.opened_at, 1.0)

    def test_half_open_closes_when_window_recovers(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10, cooldown_seconds=0))
        tracker.observe(1.0, [att("a", 1.0, True), att("a", 1.0, True)])
        tracker.observe(2.0)  # OPEN -> HALF_OPEN
        recovered = tracker.observe(3.0, [att("a", 3.0), att("a", 3.0)])[0]
        self.assertEqual(recovered.state, CircuitState.CLOSED)
        self.assertIsNone(recovered.opened_at)

    def test_half_open_reopens_when_still_over_budget(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10, cooldown_seconds=0))
        tracker.observe(1.0, [att("a", 1.0, True), att("a", 1.0, True)])
        tracker.observe(2.0)  # HALF_OPEN
        reopened = tracker.observe(3.0, [att("a", 3.0, True), att("a", 3.0, True)])[0]
        self.assertEqual(reopened.state, CircuitState.OPEN)
        self.assertEqual(reopened.opened_at, 3.0)

    def test_half_open_stays_when_too_few_samples(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10, min_samples=2, cooldown_seconds=0))
        tracker.observe(1.0, [att("a", 1.0, True), att("a", 1.0, True)])
        tracker.observe(2.0)  # HALF_OPEN; window now holds the two old retries
        # Window at 20 is empty of old records; one clean attempt is below min_samples.
        s = tracker.observe(20.0, [att("a", 20.0)])[0]
        self.assertEqual(s.state, CircuitState.HALF_OPEN)

    def test_zero_budget_trips_on_any_retry(self) -> None:
        tracker = RetryBudgetTracker(policy(max_retry_ratio=0.0, min_samples=1))
        s = tracker.observe(1.0, [att("a", 1.0, True)])[0]
        self.assertEqual(s.state, CircuitState.OPEN)

    def test_one_transition_per_observe(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10, cooldown_seconds=0))
        tracker.observe(1.0, [att("a", 1.0, True), att("a", 1.0, True)])
        s = tracker.observe(50.0)[0]  # OPEN -> HALF_OPEN only, not further
        self.assertEqual(s.state, CircuitState.HALF_OPEN)

    def test_old_retries_expire_from_window(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10, min_samples=1))
        tracker.observe(1.0, [att("a", 1.0, True)])
        s = tracker.observe(20.0, [att("a", 20.0)])[0]
        self.assertEqual((s.attempts, s.retries, s.retry_ratio), (1, 0, 0.0))


class TestTrackerOrderingAndServices(unittest.TestCase):
    def test_statuses_sorted_by_service_name(self) -> None:
        tracker = RetryBudgetTracker(policy())
        statuses = tracker.observe(1.0, [att("zeta", 1.0), att("alpha", 1.0), att("mid", 1.0)])
        self.assertEqual([s.service for s in statuses], ["alpha", "mid", "zeta"])

    def test_input_order_does_not_change_result(self) -> None:
        records = [att("b", 1.0, True), att("a", 1.0), att("b", 2.0), att("a", 2.0, True)]
        first = RetryBudgetTracker(policy()).observe(3.0, records)
        second = RetryBudgetTracker(policy()).observe(3.0, list(reversed(records)))
        self.assertEqual(first, second)

    def test_services_are_isolated(self) -> None:
        tracker = RetryBudgetTracker(policy())
        statuses = tracker.observe(
            2.0, [att("bad", 1.0, True), att("bad", 2.0, True), att("good", 1.0), att("good", 2.0)]
        )
        by_name = {s.service: s for s in statuses}
        self.assertEqual(by_name["bad"].state, CircuitState.OPEN)
        self.assertEqual(by_name["good"].state, CircuitState.CLOSED)

    def test_known_service_persists_without_new_records(self) -> None:
        tracker = RetryBudgetTracker(policy(window_seconds=10))
        tracker.observe(1.0, [att("a", 1.0)])
        statuses = tracker.observe(50.0)
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0].attempts, 0)
        self.assertEqual(statuses[0].retry_ratio, 0.0)

    def test_status_is_frozen_dataclass(self) -> None:
        status = ServiceStatus("a", CircuitState.CLOSED, 0, 0, 0.0, None)
        with self.assertRaises(AttributeError):
            status.attempts = 3  # type: ignore[misc]

    def test_same_inputs_are_deterministic(self) -> None:
        def run():
            t = RetryBudgetTracker(policy(window_seconds=4, cooldown_seconds=1))
            out = []
            out.append(t.observe(1.0, [att("a", 1.0, True), att("a", 1.0, True)]))
            out.append(t.observe(2.0))
            out.append(t.observe(3.0, [att("a", 3.0)]))
            return out
        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
