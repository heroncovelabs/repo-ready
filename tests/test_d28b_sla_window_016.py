import unittest

from repo_ready.d28b_sla_window_016 import (
    BreachWindow,
    SlaReport,
    SlaWindowError,
    StatusEvent,
    breach_windows,
    downtime_budget,
    evaluate_window,
    normalize_events,
    rolling_windows,
)

EVENTS = [
    StatusEvent(0, True),
    StatusEvent(100, False),
    StatusEvent(130, True),
    StatusEvent(500, False),
    StatusEvent(510, False),
    StatusEvent(540, True),
]


class TestStatusEvent(unittest.TestCase):
    def test_rejects_malformed_fields(self) -> None:
        for timestamp, up in ((-1, True), (1.5, True), (True, True), ("1", True), (1, 1), (1, None)):
            with self.subTest(timestamp=timestamp, up=up), self.assertRaises(SlaWindowError):
                StatusEvent(timestamp, up)

    def test_breach_window_duration_and_validation(self) -> None:
        self.assertEqual(BreachWindow(5, 12).duration, 7)
        for start, end in ((5, 5), (6, 5), (-1, 3), (0, 2.0)):
            with self.subTest(start=start, end=end), self.assertRaises(SlaWindowError):
                BreachWindow(start, end)


class TestNormalizeEvents(unittest.TestCase):
    def test_sorts_and_deduplicates(self) -> None:
        shuffled = [EVENTS[3], EVENTS[0], EVENTS[5], EVENTS[1], EVENTS[0], EVENTS[4], EVENTS[2]]
        self.assertEqual(normalize_events(shuffled), tuple(EVENTS))
        self.assertEqual(normalize_events(iter(shuffled)), tuple(EVENTS))

    def test_empty(self) -> None:
        self.assertEqual(normalize_events([]), ())

    def test_rejects_conflicts_and_bad_items(self) -> None:
        bad = [
            [StatusEvent(5, True), StatusEvent(5, False)],
            [(5, True)],
            [None],
            "events",
            None,
            42,
        ]
        for events in bad:
            with self.subTest(events=events), self.assertRaises(SlaWindowError):
                normalize_events(events)


class TestDowntimeBudget(unittest.TestCase):
    def test_common_targets(self) -> None:
        self.assertEqual(downtime_budget(99.9, 86400), 86.4)
        self.assertEqual(downtime_budget(99.99, 30 * 86400), 259.2)
        self.assertEqual(downtime_budget(99, 1000), 10.0)

    def test_boundaries(self) -> None:
        self.assertEqual(downtime_budget(100, 3600), 0.0)
        self.assertEqual(downtime_budget(0, 3600), 3600.0)
        self.assertEqual(downtime_budget(50, 1), 0.5)

    def test_rejects_bad_inputs(self) -> None:
        cases = [
            (-0.1, 10),
            (100.1, 10),
            (float("nan"), 10),
            (float("inf"), 10),
            ("99.9", 10),
            (True, 10),
            (99.9, 0),
            (99.9, -5),
            (99.9, 1.0),
            (99.9, False),
        ]
        for target, window in cases:
            with self.subTest(target=target, window=window), self.assertRaises(SlaWindowError):
                downtime_budget(target, window)


class TestBreachWindows(unittest.TestCase):
    def test_merges_and_orders_outages(self) -> None:
        self.assertEqual(
            breach_windows(reversed(EVENTS), 0, 1000),
            (BreachWindow(100, 130), BreachWindow(500, 540)),
        )

    def test_clips_to_window(self) -> None:
        self.assertEqual(breach_windows(EVENTS, 110, 520), (BreachWindow(110, 130), BreachWindow(500, 520)))
        self.assertEqual(breach_windows(EVENTS, 130, 500), ())

    def test_event_at_boundaries(self) -> None:
        self.assertEqual(breach_windows(EVENTS, 100, 130), (BreachWindow(100, 130),))
        self.assertEqual(breach_windows([StatusEvent(10, False)], 0, 10), ())

    def test_initial_state_and_empty_events(self) -> None:
        self.assertEqual(breach_windows([], 0, 60), ())
        self.assertEqual(breach_windows([], 0, 60, initial_up=False), (BreachWindow(0, 60),))
        self.assertEqual(
            breach_windows([StatusEvent(20, True)], 0, 60, initial_up=False),
            (BreachWindow(0, 20),),
        )

    def test_min_duration_filters_blips(self) -> None:
        self.assertEqual(breach_windows(EVENTS, 0, 1000, min_duration=31), (BreachWindow(500, 540),))
        self.assertEqual(breach_windows(EVENTS, 0, 1000, min_duration=30), breach_windows(EVENTS, 0, 1000))

    def test_rejects_bad_arguments(self) -> None:
        cases = [
            {"start": 10, "end": 10},
            {"start": 10, "end": 5},
            {"start": -1, "end": 5},
            {"start": 0.0, "end": 5},
            {"start": 0, "end": 5, "initial_up": "yes"},
            {"start": 0, "end": 5, "min_duration": -1},
            {"start": 0, "end": 5, "min_duration": True},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(SlaWindowError):
                breach_windows(EVENTS, **kwargs)


class TestEvaluateWindow(unittest.TestCase):
    def test_report_within_budget(self) -> None:
        report = evaluate_window(EVENTS, 0, 10000, 99)
        self.assertEqual(
            report,
            SlaReport(
                start=0,
                end=10000,
                target_percent=99,
                uptime_seconds=9930,
                downtime_seconds=70,
                uptime_percent=99.3,
                budget_seconds=100.0,
                budget_remaining_seconds=30.0,
                breached=False,
                breaches=(BreachWindow(100, 130), BreachWindow(500, 540)),
            ),
        )

    def test_report_breached(self) -> None:
        report = evaluate_window(EVENTS, 0, 1000, 99.9)
        self.assertEqual(report.downtime_seconds, 70)
        self.assertEqual(report.uptime_percent, 93.0)
        self.assertEqual(report.budget_seconds, 1.0)
        self.assertEqual(report.budget_remaining_seconds, -69.0)
        self.assertTrue(report.breached)

    def test_downtime_equal_to_budget_is_not_breach(self) -> None:
        report = evaluate_window([StatusEvent(0, False), StatusEvent(1, True)], 0, 100, 99)
        self.assertEqual((report.downtime_seconds, report.budget_seconds), (1, 1.0))
        self.assertFalse(report.breached)

    def test_boundary_targets_and_empty_events(self) -> None:
        perfect = evaluate_window([], 0, 60, 100)
        self.assertEqual((perfect.uptime_percent, perfect.breached, perfect.breaches), (100.0, False, ()))
        down = evaluate_window([], 0, 60, 0, initial_up=False)
        self.assertEqual((down.uptime_percent, down.downtime_seconds, down.breached), (0.0, 60, False))
        self.assertTrue(evaluate_window([], 0, 60, 100, initial_up=False).breached)

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(evaluate_window(EVENTS, 0, 1000, 99), evaluate_window(EVENTS[::-1], 0, 1000, 99))

    def test_rejects_bad_arguments(self) -> None:
        cases = [
            (EVENTS, 5, 5, 99),
            (EVENTS, 0, 5, 101),
            (EVENTS, 0, 5, None),
            ([StatusEvent(1, True), StatusEvent(1, False)], 0, 5, 99),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(SlaWindowError):
                evaluate_window(*args)
        with self.assertRaises(SlaWindowError):
            evaluate_window(EVENTS, 0, 5, 99, initial_up=0)


class TestRollingWindows(unittest.TestCase):
    def test_tumbling_windows(self) -> None:
        reports = rolling_windows(EVENTS, 0, 1000, 250, 250, 90)
        self.assertEqual([(r.start, r.end) for r in reports], [(0, 250), (250, 500), (500, 750), (750, 1000)])
        self.assertEqual([r.downtime_seconds for r in reports], [30, 0, 40, 0])
        self.assertEqual([r.uptime_percent for r in reports], [88.0, 100.0, 84.0, 100.0])
        self.assertEqual([r.breached for r in reports], [True, False, True, False])

    def test_sliding_windows_drop_partial_tail(self) -> None:
        reports = rolling_windows(EVENTS, 0, 1000, 400, 300, 99)
        self.assertEqual([(r.start, r.end) for r in reports], [(0, 400), (300, 700), (600, 1000)])
        self.assertEqual([r.breaches for r in reports], [(BreachWindow(100, 130),), (BreachWindow(500, 540),), ()])

    def test_matches_evaluate_window(self) -> None:
        for report in rolling_windows(EVENTS, 0, 600, 100, 50, 95):
            with self.subTest(start=report.start):
                self.assertEqual(report, evaluate_window(EVENTS, report.start, report.end, 95))

    def test_span_shorter_than_window_is_empty(self) -> None:
        self.assertEqual(rolling_windows(EVENTS, 0, 99, 100, 10, 99), ())
        self.assertEqual(len(rolling_windows([], 0, 100, 100, 10, 99)), 1)

    def test_rejects_bad_arguments(self) -> None:
        cases = [
            (EVENTS, 0, 100, 0, 10, 99),
            (EVENTS, 0, 100, 10, 0, 99),
            (EVENTS, 0, 100, 10, -1, 99),
            (EVENTS, 0, 100, 10.0, 10, 99),
            (EVENTS, 0, 100, 10, 10, -1),
            (EVENTS, 100, 0, 10, 10, 99),
            ([1, 2], 0, 100, 10, 10, 99),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(SlaWindowError):
                rolling_windows(*args)


if __name__ == "__main__":
    unittest.main()
