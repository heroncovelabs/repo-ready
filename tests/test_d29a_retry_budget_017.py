import unittest

from repo_ready.d29a_retry_budget_017 import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    BudgetSnapshot,
    RequestOutcome,
    RetryBudgetConfig,
    RetryBudgetTracker,
    summarize,
)


def config(**overrides) -> RetryBudgetConfig:
    values = dict(
        window_seconds=10.0,
        max_retry_ratio=0.5,
        error_budget=0.5,
        min_requests=2,
        open_seconds=5.0,
    )
    values.update(overrides)
    return RetryBudgetConfig(**values)


def ok(t, retry=False):
    return RequestOutcome(timestamp=t, is_retry=retry, failed=False)


def bad(t, retry=False):
    return RequestOutcome(timestamp=t, is_retry=retry, failed=True)


class TestRequestOutcomeValidation(unittest.TestCase):
    def test_accepts_int_and_float_timestamps(self) -> None:
        self.assertEqual(RequestOutcome(3, False, True).timestamp, 3.0)
        self.assertEqual(RequestOutcome(3.5, False, True).timestamp, 3.5)

    def test_rejects_bool_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            RequestOutcome(True, False, False)

    def test_rejects_string_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            RequestOutcome("1", False, False)

    def test_rejects_non_finite_timestamp(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RequestOutcome(value, False, False)

    def test_rejects_overflowing_int_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            RequestOutcome(10**400, False, False)

    def test_rejects_non_bool_flags(self) -> None:
        with self.assertRaises(TypeError):
            RequestOutcome(1, 1, False)
        with self.assertRaises(TypeError):
            RequestOutcome(1, False, [])
        with self.assertRaises(TypeError):
            RequestOutcome(1, None, False)


class TestRetryBudgetConfigValidation(unittest.TestCase):
    def test_valid_config_defaults(self) -> None:
        cfg = RetryBudgetConfig(window_seconds=1, max_retry_ratio=0, error_budget=1)
        self.assertEqual(cfg.min_requests, 1)
        self.assertEqual(cfg.open_seconds, 30.0)
        self.assertEqual(cfg.window_seconds, 1.0)

    def test_window_must_be_positive(self) -> None:
        for value in (0, -1, 0.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    config(window_seconds=value)

    def test_open_seconds_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            config(open_seconds=0)

    def test_ratios_bounded_to_unit_interval(self) -> None:
        for field in ("max_retry_ratio", "error_budget"):
            for value in (-0.01, 1.01):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        config(**{field: value})
            with self.subTest(field=field, type="str"):
                with self.assertRaises(TypeError):
                    config(**{field: "0.5"})
            with self.subTest(field=field, type="bool"):
                with self.assertRaises(TypeError):
                    config(**{field: True})

    def test_ratio_boundaries_accepted(self) -> None:
        cfg = config(max_retry_ratio=0, error_budget=1)
        self.assertEqual(cfg.max_retry_ratio, 0.0)
        self.assertEqual(cfg.error_budget, 1.0)

    def test_min_requests_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            config(min_requests=0)
        with self.assertRaises(TypeError):
            config(min_requests=1.0)
        with self.assertRaises(TypeError):
            config(min_requests=True)

    def test_overflowing_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            config(window_seconds=10**400)

    def test_non_numeric_window_rejected(self) -> None:
        with self.assertRaises(TypeError):
            config(window_seconds=None)


class TestTrackerValidation(unittest.TestCase):
    def test_service_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(service=1, config=config())

    def test_service_must_be_non_empty(self) -> None:
        for name in ("", "   "):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    RetryBudgetTracker(service=name, config=config())

    def test_config_must_be_config(self) -> None:
        with self.assertRaises(TypeError):
            RetryBudgetTracker(service="api", config={"window_seconds": 1})

    def test_record_rejects_non_outcome(self) -> None:
        tracker = RetryBudgetTracker("api", config())
        for item in ([], "x", (1, False, False), None, {"timestamp": 1}):
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    tracker.record(item)

    def test_now_validation(self) -> None:
        tracker = RetryBudgetTracker("api", config())
        with self.assertRaises(TypeError):
            tracker.snapshot(None)
        with self.assertRaises(ValueError):
            tracker.snapshot(float("nan"))
        with self.assertRaises(TypeError):
            tracker.allow_request([])
        with self.assertRaises(ValueError):
            tracker.allow_request(10**400)

    def test_rejects_decreasing_timestamps(self) -> None:
        tracker = RetryBudgetTracker("api", config())
        tracker.record(ok(10))
        with self.assertRaises(ValueError):
            tracker.record(ok(9))
        with self.assertRaises(ValueError):
            tracker.snapshot(9)

    def test_equal_timestamps_allowed(self) -> None:
        tracker = RetryBudgetTracker("api", config())
        tracker.record(ok(10))
        tracker.record(ok(10))
        self.assertEqual(tracker.snapshot(10).requests, 2)


class TestWindowStatistics(unittest.TestCase):
    def test_empty_tracker_snapshot(self) -> None:
        snap = RetryBudgetTracker("api", config()).snapshot(0)
        self.assertEqual(snap, BudgetSnapshot("api", CLOSED, 0.0, 0, 0, 0, 0.0, 0.0))

    def test_ratios_computed(self) -> None:
        tracker = RetryBudgetTracker("api", config(max_retry_ratio=1, error_budget=1))
        tracker.record(ok(1))
        tracker.record(bad(2, retry=True))
        snap = tracker.snapshot(3)
        self.assertEqual((snap.requests, snap.retries, snap.failures), (2, 1, 1))
        self.assertEqual(snap.retry_ratio, 0.5)
        self.assertEqual(snap.error_ratio, 0.5)

    def test_old_outcomes_leave_window(self) -> None:
        tracker = RetryBudgetTracker("api", config(window_seconds=10, max_retry_ratio=1, error_budget=1))
        tracker.record(bad(0))
        snap = tracker.snapshot(10)
        self.assertEqual(snap.requests, 1)
        self.assertEqual(tracker.snapshot(10.5).requests, 0)

    def test_outcome_at_window_edge_is_kept(self) -> None:
        tracker = RetryBudgetTracker("api", config(window_seconds=10, max_retry_ratio=1, error_budget=1))
        tracker.record(ok(0))
        self.assertEqual(tracker.snapshot(10).requests, 1)


class TestCircuitTransitions(unittest.TestCase):
    def test_min_requests_gate(self) -> None:
        tracker = RetryBudgetTracker("api", config(min_requests=3, error_budget=0.0))
        tracker.record(bad(1))
        tracker.record(bad(2))
        self.assertEqual(tracker.state, CLOSED)
        tracker.record(bad(3))
        self.assertEqual(tracker.state, OPEN)

    def test_error_budget_breach_opens(self) -> None:
        tracker = RetryBudgetTracker("api", config(error_budget=0.5, max_retry_ratio=1))
        tracker.record(ok(1))
        self.assertEqual(tracker.record(bad(2)), CLOSED)  # exactly 0.5 is within budget
        self.assertEqual(tracker.record(bad(3)), OPEN)

    def test_retry_budget_breach_opens(self) -> None:
        tracker = RetryBudgetTracker("api", config(max_retry_ratio=0.5, error_budget=1))
        tracker.record(ok(1))
        self.assertEqual(tracker.record(ok(2, retry=True)), CLOSED)
        self.assertEqual(tracker.record(ok(3, retry=True)), OPEN)

    def test_open_refuses_requests(self) -> None:
        tracker = RetryBudgetTracker("api", config(error_budget=0.0, open_seconds=5, min_requests=1))
        tracker.record(bad(0))
        self.assertEqual(tracker.state, OPEN)
        self.assertFalse(tracker.allow_request(4.9))

    def test_open_moves_to_half_open_exactly_at_deadline(self) -> None:
        tracker = RetryBudgetTracker("api", config(error_budget=0.0, open_seconds=5, min_requests=1))
        tracker.record(bad(0))
        self.assertEqual(tracker.snapshot(4.999).state, OPEN)
        self.assertEqual(tracker.snapshot(5).state, HALF_OPEN)
        self.assertTrue(tracker.allow_request(5))

    def test_half_open_closes_on_clean_probes(self) -> None:
        tracker = RetryBudgetTracker("api", config(error_budget=0.0, open_seconds=5, min_requests=2))
        tracker.record(bad(0))
        tracker.record(bad(1))
        self.assertEqual(tracker.state, OPEN)
        tracker.record(ok(6))
        self.assertEqual(tracker.snapshot(6).state, HALF_OPEN)
        tracker.record(ok(7))
        self.assertEqual(tracker.state, CLOSED)
        # the window was reset, so the old failures no longer count
        self.assertEqual(tracker.snapshot(7).requests, 0)

    def test_half_open_reopens_on_failing_probe(self) -> None:
        tracker = RetryBudgetTracker("api", config(error_budget=0.0, open_seconds=5, min_requests=1))
        tracker.record(bad(0))
        self.assertEqual(tracker.state, OPEN)
        # the probe at t=5 is judged as soon as it is recorded
        self.assertEqual(tracker.record(bad(5)), OPEN)
        self.assertFalse(tracker.allow_request(7))
        # reopened at 5, so half-open again at 10
        self.assertEqual(tracker.snapshot(10).state, HALF_OPEN)

    def test_half_open_waits_for_min_requests(self) -> None:
        tracker = RetryBudgetTracker("api", config(error_budget=0.0, open_seconds=5, min_requests=2))
        tracker.record(bad(0))
        tracker.record(bad(1))
        self.assertEqual(tracker.snapshot(6).state, HALF_OPEN)
        tracker.record(ok(6))
        self.assertEqual(tracker.state, HALF_OPEN)

    def test_pre_open_outcomes_do_not_judge_probes(self) -> None:
        tracker = RetryBudgetTracker("api", config(error_budget=0.0, open_seconds=5, min_requests=1))
        tracker.record(bad(0))
        # failure at t=3 happened while OPEN and must not count as a probe
        tracker.record(bad(3))
        self.assertEqual(tracker.snapshot(5).state, HALF_OPEN)

    def test_long_gap_goes_straight_to_half_open(self) -> None:
        tracker = RetryBudgetTracker("api", config(error_budget=0.0, open_seconds=5, min_requests=1))
        tracker.record(bad(0))
        self.assertEqual(tracker.snapshot(1000).state, HALF_OPEN)

    def test_closed_window_forgets_old_failures(self) -> None:
        tracker = RetryBudgetTracker("api", config(window_seconds=10, error_budget=0.5, min_requests=2))
        tracker.record(bad(0))
        tracker.record(ok(20))
        self.assertEqual(tracker.state, CLOSED)
        self.assertEqual(tracker.snapshot(20).failures, 0)

    def test_snapshot_reports_state(self) -> None:
        tracker = RetryBudgetTracker("api", config(error_budget=0.0, min_requests=1))
        tracker.record(bad(1))
        snap = tracker.snapshot(2)
        self.assertEqual(snap.state, OPEN)
        self.assertEqual(snap.now, 2.0)

    def test_transitions_are_deterministic(self) -> None:
        script = [bad(0), ok(1), bad(2), ok(5), ok(6), bad(7), ok(12), ok(13)]

        def run():
            tracker = RetryBudgetTracker("api", config(error_budget=0.4, open_seconds=3, min_requests=2))
            return [tracker.record(o) for o in script]

        self.assertEqual(run(), run())


class TestSummarize(unittest.TestCase):
    def test_orders_by_service_name(self) -> None:
        trackers = [RetryBudgetTracker(name, config()) for name in ("zeta", "alpha", "mid")]
        names = [s.service for s in summarize(trackers, 0)]
        self.assertEqual(names, ["alpha", "mid", "zeta"])

    def test_empty_input(self) -> None:
        self.assertEqual(summarize([], 0), ())

    def test_accepts_generator(self) -> None:
        result = summarize((RetryBudgetTracker(n, config()) for n in ("b", "a")), 0)
        self.assertEqual([s.service for s in result], ["a", "b"])

    def test_rejects_duplicate_names(self) -> None:
        trackers = [RetryBudgetTracker("api", config()), RetryBudgetTracker("api", config())]
        with self.assertRaises(ValueError):
            summarize(trackers, 0)

    def test_rejects_non_tracker_items(self) -> None:
        for item in ("api", None, {"service": "api"}):
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    summarize([item], 0)

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            summarize(None, 0)

    def test_validates_now(self) -> None:
        with self.assertRaises(TypeError):
            summarize([], "0")


if __name__ == "__main__":
    unittest.main()
