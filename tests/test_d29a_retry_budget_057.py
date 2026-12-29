import dataclasses
import unittest

from repo_ready.d29a_retry_budget_057 import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    STATES,
    ErrorBudget,
    RetryAttempt,
    RetryBudgetTracker,
    ServiceStatus,
)


def budget(service="api", ratio=0.5, window=10.0, min_samples=4, cooldown=5.0):
    return ErrorBudget(
        service=service,
        max_retry_ratio=ratio,
        window_seconds=window,
        min_samples=min_samples,
        cooldown_seconds=cooldown,
    )


def attempt(service="api", ts=0.0, retry=False):
    return RetryAttempt(service=service, timestamp=ts, is_retry=retry)


class TestRetryAttemptValidation(unittest.TestCase):
    def test_valid_attempt_normalises_int_timestamp(self) -> None:
        a = attempt(ts=3)
        self.assertIsInstance(a.timestamp, float)
        self.assertEqual(a.timestamp, 3.0)

    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service=["api"], timestamp=0.0, is_retry=False)

    def test_service_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            attempt(service="   ")

    def test_timestamp_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service="api", timestamp=True, is_retry=False)

    def test_timestamp_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service="api", timestamp="1.0", is_retry=False)

    def test_timestamp_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            attempt(ts=-0.1)

    def test_timestamp_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            attempt(ts=float("nan"))

    def test_timestamp_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            attempt(ts=float("inf"))

    def test_timestamp_rejects_huge_int_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            attempt(ts=10**400)

    def test_is_retry_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service="api", timestamp=0.0, is_retry=1)

    def test_is_retry_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            RetryAttempt(service="api", timestamp=0.0, is_retry=None)

    def test_attempt_is_frozen(self) -> None:
        a = attempt()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            a.is_retry = True  # type: ignore[misc]


class TestErrorBudgetValidation(unittest.TestCase):
    def test_valid_budget_stores_values(self) -> None:
        b = budget(ratio=1, window=2, min_samples=1, cooldown=0)
        self.assertEqual(b.max_retry_ratio, 1.0)
        self.assertIsInstance(b.max_retry_ratio, float)
        self.assertEqual(b.window_seconds, 2.0)
        self.assertEqual(b.cooldown_seconds, 0.0)

    def test_ratio_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            budget(ratio=0)

    def test_ratio_rejects_above_one(self) -> None:
        with self.assertRaises(ValueError):
            budget(ratio=1.01)

    def test_ratio_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            budget(ratio=float("nan"))

    def test_ratio_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            budget(ratio=True)

    def test_ratio_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            budget(ratio="0.5")

    def test_window_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=0)

    def test_window_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=float("inf"))

    def test_window_rejects_huge_int_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            budget(window=10**400)

    def test_window_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            budget(window=None)

    def test_min_samples_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            budget(min_samples=0)

    def test_min_samples_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_samples=2.0)

    def test_min_samples_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            budget(min_samples=True)

    def test_cooldown_accepts_zero(self) -> None:
        self.assertEqual(budget(cooldown=0).cooldown_seconds, 0.0)

    def test_cooldown_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            budget(cooldown=-1)

    def test_cooldown_rejects_list(self) -> None:
        with self.assertRaises(TypeError):
            budget(cooldown=[1])

    def test_service_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            budget(service=None)


class TestTrackerConstruction(unittest.TestCase):
    def test_services_sorted(self) -> None:
        t = RetryBudgetTracker([budget("zeta"), budget("alpha")])
        self.assertEqual(t.services, ("alpha", "zeta"))

    def test_empty_budgets_allowed(self) -> None:
        t = RetryBudgetTracker([])
        self.assertEqual(t.services, ())
        self.assertEqual(t.snapshot(0), ())

    def test_generator_budgets_allowed(self) -> None:
        t = RetryBudgetTracker(budget(s) for s in ("a", "b"))
        self.assertEqual(t.services, ("a", "b"))

    def test_budgets_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(None)  # type: ignore[arg-type]

    def test_budgets_reject_string(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker("api")  # type: ignore[arg-type]

    def test_budgets_reject_wrong_element_type(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker([{"service": "api"}])  # type: ignore[list-item]

    def test_budgets_reject_duplicate_service(self) -> None:
        with self.assertRaises(ValueError):
            RetryBudgetTracker([budget("api"), budget("api", ratio=0.1)])


class TestRecordValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = RetryBudgetTracker([budget("api")])

    def test_record_rejects_non_attempt(self) -> None:
        with self.assertRaises(TypeError):
            self.tracker.record(("api", 0.0, False))  # type: ignore[arg-type]

    def test_record_rejects_unknown_service(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.record(attempt(service="billing"))

    def test_record_accepts_known_service(self) -> None:
        self.tracker.record(attempt(ts=1.0))
        self.assertEqual(self.tracker.status("api", 2.0).window_attempts, 1)


class TestStatusValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = RetryBudgetTracker([budget("api")])

    def test_status_rejects_unknown_service(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.status("billing", 0)

    def test_status_rejects_non_str_service(self) -> None:
        with self.assertRaises(TypeError):
            self.tracker.status(42, 0)  # type: ignore[arg-type]

    def test_status_rejects_bool_now(self) -> None:
        with self.assertRaises(TypeError):
            self.tracker.status("api", True)

    def test_status_rejects_none_now(self) -> None:
        with self.assertRaises(TypeError):
            self.tracker.status("api", None)

    def test_status_rejects_nan_now(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.status("api", float("nan"))

    def test_status_rejects_huge_int_now(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.status("api", 10**400)

    def test_status_rejects_decreasing_now(self) -> None:
        self.tracker.status("api", 10.0)
        with self.assertRaises(ValueError):
            self.tracker.status("api", 9.0)

    def test_status_allows_equal_now(self) -> None:
        self.tracker.status("api", 10.0)
        self.assertEqual(self.tracker.status("api", 10.0).state, CLOSED)


class TestWindowRatio(unittest.TestCase):
    def test_empty_window_has_zero_ratio_and_closed(self) -> None:
        t = RetryBudgetTracker([budget("api")])
        s = t.status("api", 0.0)
        self.assertEqual(s, ServiceStatus("api", CLOSED, 0, 0, 0.0, None))

    def test_ratio_counts_retries_over_attempts(self) -> None:
        t = RetryBudgetTracker([budget("api", ratio=0.9, min_samples=1)])
        for i, retry in enumerate([True, False, False, True]):
            t.record(attempt(ts=float(i), retry=retry))
        s = t.status("api", 4.0)
        self.assertEqual(s.window_attempts, 4)
        self.assertEqual(s.window_retries, 2)
        self.assertAlmostEqual(s.retry_ratio, 0.5)

    def test_attempt_exactly_at_window_start_is_excluded(self) -> None:
        t = RetryBudgetTracker([budget("api", window=10.0, min_samples=1)])
        t.record(attempt(ts=0.0, retry=True))
        t.record(attempt(ts=5.0, retry=False))
        s = t.status("api", 10.0)  # window is (0, 10]
        self.assertEqual(s.window_attempts, 1)
        self.assertEqual(s.window_retries, 0)

    def test_attempt_exactly_at_now_is_included(self) -> None:
        t = RetryBudgetTracker([budget("api", window=10.0, min_samples=1)])
        t.record(attempt(ts=10.0, retry=True))
        self.assertEqual(t.status("api", 10.0).window_attempts, 1)

    def test_future_attempt_is_excluded_until_its_time(self) -> None:
        t = RetryBudgetTracker([budget("api", min_samples=1)])
        t.record(attempt(ts=20.0, retry=True))
        self.assertEqual(t.status("api", 10.0).window_attempts, 0)
        self.assertEqual(t.status("api", 20.0).window_attempts, 1)

    def test_old_attempts_slide_out_of_window(self) -> None:
        t = RetryBudgetTracker([budget("api", window=10.0, min_samples=1, ratio=1.0)])
        t.record(attempt(ts=1.0, retry=True))
        t.record(attempt(ts=2.0, retry=False))
        self.assertEqual(t.status("api", 5.0).window_retries, 1)
        self.assertEqual(t.status("api", 12.5).window_attempts, 0)

    def test_services_are_isolated(self) -> None:
        t = RetryBudgetTracker([budget("a", min_samples=1), budget("b", min_samples=1)])
        t.record(attempt("a", 1.0, True))
        self.assertEqual(t.status("b", 2.0).window_attempts, 0)
        self.assertEqual(t.status("a", 2.0).window_attempts, 1)

    def test_out_of_order_records_are_counted(self) -> None:
        t = RetryBudgetTracker([budget("api", min_samples=1, ratio=1.0)])
        t.record(attempt(ts=5.0))
        t.record(attempt(ts=2.0, retry=True))
        s = t.status("api", 6.0)
        self.assertEqual((s.window_attempts, s.window_retries), (2, 1))


class TestCircuitTransitions(unittest.TestCase):
    def make(self, **kwargs):
        return RetryBudgetTracker([budget("api", **kwargs)])

    def test_stays_closed_below_min_samples_even_if_all_retries(self) -> None:
        t = self.make(min_samples=3, ratio=0.5)
        t.record(attempt(ts=1.0, retry=True))
        t.record(attempt(ts=2.0, retry=True))
        self.assertEqual(t.status("api", 3.0).state, CLOSED)

    def test_closed_to_open_when_ratio_exceeds_budget(self) -> None:
        t = self.make(min_samples=4, ratio=0.5)
        for i in range(3):
            t.record(attempt(ts=float(i), retry=True))
        t.record(attempt(ts=3.0, retry=False))
        s = t.status("api", 4.0)
        self.assertEqual(s.state, OPEN)
        self.assertEqual(s.opened_at, 4.0)

    def test_ratio_equal_to_budget_stays_closed(self) -> None:
        t = self.make(min_samples=4, ratio=0.5)
        t.record(attempt(ts=1.0, retry=True))
        t.record(attempt(ts=2.0, retry=False))
        t.record(attempt(ts=3.0, retry=True))
        t.record(attempt(ts=4.0, retry=False))
        self.assertEqual(t.status("api", 5.0).state, CLOSED)

    def test_open_stays_open_before_cooldown(self) -> None:
        t = self.make(min_samples=1, ratio=0.5, window=100.0, cooldown=10.0)
        t.record(attempt(ts=1.0, retry=True))
        self.assertEqual(t.status("api", 2.0).state, OPEN)
        self.assertEqual(t.status("api", 11.9).state, OPEN)

    def test_open_to_half_open_after_cooldown(self) -> None:
        t = self.make(min_samples=1, ratio=0.5, window=100.0, cooldown=10.0)
        t.record(attempt(ts=1.0, retry=True))
        self.assertEqual(t.status("api", 2.0).state, OPEN)
        self.assertEqual(t.status("api", 12.0).state, HALF_OPEN)

    def test_half_open_to_closed_when_window_recovers(self) -> None:
        t = self.make(min_samples=2, ratio=0.5, window=10.0, cooldown=1.0)
        t.record(attempt(ts=1.0, retry=True))
        t.record(attempt(ts=1.5, retry=True))
        self.assertEqual(t.status("api", 2.0).state, OPEN)
        # Old retries age out; fresh successful traffic lets the probe pass.
        t.record(attempt(ts=12.0, retry=False))
        t.record(attempt(ts=12.5, retry=False))
        s = t.status("api", 13.0)
        self.assertEqual(s.state, CLOSED)
        self.assertIsNone(s.opened_at)

    def test_half_open_back_to_open_when_still_over_budget(self) -> None:
        t = self.make(min_samples=2, ratio=0.5, window=10.0, cooldown=1.0)
        t.record(attempt(ts=1.0, retry=True))
        t.record(attempt(ts=1.5, retry=True))
        self.assertEqual(t.status("api", 2.0).state, OPEN)
        t.record(attempt(ts=12.0, retry=True))
        t.record(attempt(ts=12.5, retry=True))
        s = t.status("api", 13.0)
        self.assertEqual(s.state, OPEN)
        self.assertEqual(s.opened_at, 13.0)

    def test_half_open_probe_at_exact_budget_closes(self) -> None:
        t = self.make(min_samples=2, ratio=0.5, window=10.0, cooldown=1.0)
        t.record(attempt(ts=1.0, retry=True))
        t.record(attempt(ts=1.5, retry=True))
        self.assertEqual(t.status("api", 2.0).state, OPEN)
        t.record(attempt(ts=12.0, retry=True))
        t.record(attempt(ts=12.5, retry=False))
        self.assertEqual(t.status("api", 13.0).state, CLOSED)

    def test_probe_ignores_attempts_before_opening(self) -> None:
        t = self.make(min_samples=2, ratio=0.5, window=100.0, cooldown=1.0)
        t.record(attempt(ts=1.0, retry=True))
        t.record(attempt(ts=1.5, retry=True))
        self.assertEqual(t.status("api", 2.0).state, OPEN)
        t.record(attempt(ts=3.0, retry=False))
        t.record(attempt(ts=4.0, retry=False))
        s = t.status("api", 5.0)
        self.assertEqual(s.state, CLOSED)
        self.assertEqual(s.window_retries, 2)

    def test_half_open_unchanged_below_min_samples(self) -> None:
        t = self.make(min_samples=3, ratio=0.5, window=10.0, cooldown=1.0)
        for ts in (1.0, 1.1, 1.2):
            t.record(attempt(ts=ts, retry=True))
        self.assertEqual(t.status("api", 2.0).state, OPEN)
        t.record(attempt(ts=12.0, retry=False))
        self.assertEqual(t.status("api", 13.0).state, HALF_OPEN)

    def test_zero_cooldown_probes_immediately(self) -> None:
        t = self.make(min_samples=1, ratio=0.5, window=10.0, cooldown=0.0)
        t.record(attempt(ts=1.0, retry=True))
        # Opened and then cooled down in the same evaluation: it is probed.
        self.assertEqual(t.status("api", 1.0).state, HALF_OPEN)

    def test_transitions_are_deterministic_across_trackers(self) -> None:
        events = [attempt(ts=float(i), retry=(i % 2 == 0)) for i in range(10)]
        results = []
        for _ in range(2):
            t = self.make(min_samples=2, ratio=0.4, window=5.0, cooldown=2.0)
            for e in events:
                t.record(e)
            results.append(tuple(t.status("api", float(n)).state for n in range(12)))
        self.assertEqual(results[0], results[1])

    def test_state_values_are_known(self) -> None:
        t = self.make()
        self.assertIn(t.status("api", 0.0).state, STATES)


class TestSnapshot(unittest.TestCase):
    def test_snapshot_sorted_by_service(self) -> None:
        t = RetryBudgetTracker([budget("zeta"), budget("alpha")])
        names = [s.service for s in t.snapshot(0.0)]
        self.assertEqual(names, ["alpha", "zeta"])

    def test_snapshot_validates_now(self) -> None:
        t = RetryBudgetTracker([budget("api")])
        with self.assertRaises(TypeError):
            t.snapshot("0")  # type: ignore[arg-type]

    def test_snapshot_reports_each_service(self) -> None:
        t = RetryBudgetTracker([budget("a", min_samples=1), budget("b", min_samples=1)])
        t.record(attempt("a", 1.0, True))
        snap = {s.service: s for s in t.snapshot(2.0)}
        self.assertEqual(snap["a"].state, OPEN)
        self.assertEqual(snap["b"].state, CLOSED)


if __name__ == "__main__":
    unittest.main()
