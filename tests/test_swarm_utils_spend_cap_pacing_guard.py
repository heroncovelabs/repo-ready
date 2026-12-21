import unittest
from datetime import UTC, datetime, time, timedelta, timezone

from repo_ready.swarm_utils_spend_cap_pacing_guard import (
    STATUS_AHEAD,
    STATUS_EXHAUSTED,
    STATUS_ON_PACE,
    DailyCap,
    SpendEvent,
    SpendPacingError,
    can_spend,
    day_window,
    evaluate_pacing,
    render_summary,
)

try:
    from zoneinfo import ZoneInfo

    NEW_YORK = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - tzdata unavailable
    NEW_YORK = None

UTC_MINUS_5 = timezone(timedelta(hours=-5))


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class DayWindowTests(unittest.TestCase):
    def test_utc_midnight_window(self) -> None:
        cap = DailyCap(limit=1000, tz=UTC)
        start, end = day_window(cap, utc(2026, 3, 4, 15, 30))
        self.assertEqual(start, utc(2026, 3, 4))
        self.assertEqual(end, utc(2026, 3, 5))

    def test_fixed_offset_anchor(self) -> None:
        cap = DailyCap(limit=1000, tz=UTC_MINUS_5)
        # 03:00 UTC is 22:00 the previous local day.
        start, end = day_window(cap, utc(2026, 3, 4, 3, 0))
        self.assertEqual(start, utc(2026, 3, 3, 5, 0))
        self.assertEqual(end, utc(2026, 3, 4, 5, 0))

    def test_custom_day_start_before_and_after_anchor(self) -> None:
        cap = DailyCap(limit=1000, tz=UTC, day_start=time(6, 0))
        self.assertEqual(
            day_window(cap, utc(2026, 3, 4, 5, 59)),
            (utc(2026, 3, 3, 6), utc(2026, 3, 4, 6)),
        )
        self.assertEqual(
            day_window(cap, utc(2026, 3, 4, 6, 0)),
            (utc(2026, 3, 4, 6), utc(2026, 3, 5, 6)),
        )

    def test_input_timezone_does_not_matter(self) -> None:
        cap = DailyCap(limit=1000, tz=UTC)
        instant = utc(2026, 3, 4, 12)
        self.assertEqual(
            day_window(cap, instant), day_window(cap, instant.astimezone(UTC_MINUS_5))
        )

    @unittest.skipIf(NEW_YORK is None, "tzdata unavailable")
    def test_spring_forward_day_is_23_hours(self) -> None:
        cap = DailyCap(limit=2300, tz=NEW_YORK)
        start, end = day_window(cap, utc(2026, 3, 8, 12))
        self.assertEqual(start, utc(2026, 3, 8, 5))
        self.assertEqual(end - start, timedelta(hours=23))

    @unittest.skipIf(NEW_YORK is None, "tzdata unavailable")
    def test_fall_back_day_is_25_hours(self) -> None:
        cap = DailyCap(limit=2500, tz=NEW_YORK)
        start, end = day_window(cap, utc(2026, 11, 1, 12))
        self.assertEqual(start, utc(2026, 11, 1, 4))
        self.assertEqual(end - start, timedelta(hours=25))

    @unittest.skipIf(NEW_YORK is None, "tzdata unavailable")
    def test_day_start_inside_dst_gap(self) -> None:
        cap = DailyCap(limit=1000, tz=NEW_YORK, day_start=time(2, 30))
        # 02:30 does not exist on 2026-03-08; it resolves to 07:30 UTC.
        start, end = day_window(cap, utc(2026, 3, 8, 8))
        self.assertEqual(start, utc(2026, 3, 8, 7, 30))
        self.assertEqual(end, utc(2026, 3, 9, 6, 30))


class EvaluatePacingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cap = DailyCap(limit=2400, tz=UTC)
        self.now = utc(2026, 3, 4, 12)

    def test_no_events_is_on_pace(self) -> None:
        report = evaluate_pacing(self.cap, [], self.now)
        self.assertEqual(report.spent, 0)
        self.assertEqual(report.expected, 1200)
        self.assertEqual(report.remaining, 2400)
        self.assertEqual(report.pace_allowance, 1320)
        self.assertEqual(report.overspend, 0)
        self.assertEqual(report.status, STATUS_ON_PACE)
        self.assertEqual(report.elapsed_bps, 5000)

    def test_spend_within_tolerance_is_on_pace(self) -> None:
        events = [SpendEvent(utc(2026, 3, 4, 9), 1320)]
        report = evaluate_pacing(self.cap, events, self.now)
        self.assertEqual(report.status, STATUS_ON_PACE)
        self.assertEqual(report.pace_allowance, 0)
        self.assertEqual(report.remaining, 1080)

    def test_spend_past_tolerance_is_ahead(self) -> None:
        events = [SpendEvent(utc(2026, 3, 4, 9), 1321)]
        report = evaluate_pacing(self.cap, events, self.now)
        self.assertEqual(report.status, STATUS_AHEAD)
        self.assertEqual(report.pace_allowance, 0)
        self.assertEqual(report.remaining, 1079)

    def test_zero_tolerance(self) -> None:
        cap = DailyCap(limit=2400, tz=UTC, tolerance_bps=0)
        events = [SpendEvent(utc(2026, 3, 4, 9), 1201)]
        self.assertEqual(evaluate_pacing(cap, events, self.now).status, STATUS_AHEAD)

    def test_pace_ceiling_never_exceeds_limit(self) -> None:
        cap = DailyCap(limit=2400, tz=UTC, tolerance_bps=50_000)
        report = evaluate_pacing(cap, [], self.now)
        self.assertEqual(report.pace_allowance, 2400)

    def test_exhausted_and_overspend(self) -> None:
        events = [
            SpendEvent(utc(2026, 3, 4, 1), 2000),
            SpendEvent(utc(2026, 3, 4, 2), 500),
        ]
        report = evaluate_pacing(self.cap, events, self.now)
        self.assertEqual(report.status, STATUS_EXHAUSTED)
        self.assertEqual(report.spent, 2500)
        self.assertEqual(report.remaining, 0)
        self.assertEqual(report.overspend, 100)

    def test_exactly_at_limit_is_exhausted(self) -> None:
        events = [SpendEvent(utc(2026, 3, 4, 1), 2400)]
        report = evaluate_pacing(self.cap, events, self.now)
        self.assertEqual(report.status, STATUS_EXHAUSTED)
        self.assertEqual(report.overspend, 0)

    def test_events_outside_window_are_ignored(self) -> None:
        events = [
            SpendEvent(utc(2026, 3, 3, 23, 59), 999),
            SpendEvent(utc(2026, 3, 4, 0, 0), 10),
            SpendEvent(utc(2026, 3, 4, 12, 0), 20),
            SpendEvent(utc(2026, 3, 4, 12, 0, 1), 999),
        ]
        report = evaluate_pacing(self.cap, events, self.now)
        self.assertEqual(report.spent, 30)

    def test_events_in_other_timezones_are_compared_as_instants(self) -> None:
        cap = DailyCap(limit=2400, tz=UTC_MINUS_5)
        now = utc(2026, 3, 4, 17)  # 12:00 local
        events = [
            SpendEvent(datetime(2026, 3, 4, 0, 30, tzinfo=UTC_MINUS_5), 100),
            SpendEvent(utc(2026, 3, 4, 4, 59), 999),  # 23:59 previous local day
        ]
        report = evaluate_pacing(cap, events, now)
        self.assertEqual(report.spent, 100)
        self.assertEqual(report.expected, 1200)

    def test_start_of_window_expects_nothing(self) -> None:
        report = evaluate_pacing(self.cap, [], utc(2026, 3, 4))
        self.assertEqual(report.expected, 0)
        self.assertEqual(report.pace_allowance, 0)
        self.assertEqual(report.status, STATUS_ON_PACE)

    def test_accepts_generator_of_events(self) -> None:
        events = (SpendEvent(utc(2026, 3, 4, h), 1) for h in range(5))
        self.assertEqual(evaluate_pacing(self.cap, events, self.now).spent, 5)

    def test_report_times_are_utc(self) -> None:
        report = evaluate_pacing(self.cap, [], self.now.astimezone(UTC_MINUS_5))
        self.assertEqual(report.now, self.now)
        self.assertIs(report.now.tzinfo, UTC)

    @unittest.skipIf(NEW_YORK is None, "tzdata unavailable")
    def test_pace_uses_real_length_of_dst_day(self) -> None:
        cap = DailyCap(limit=2300, tz=NEW_YORK)
        report = evaluate_pacing(cap, [], utc(2026, 3, 8, 6))  # one hour in
        self.assertEqual(report.expected, 100)

    def test_deterministic(self) -> None:
        events = [SpendEvent(utc(2026, 3, 4, 7), 333)]
        self.assertEqual(
            evaluate_pacing(self.cap, events, self.now),
            evaluate_pacing(self.cap, list(events), self.now),
        )


class CanSpendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cap = DailyCap(limit=2400, tz=UTC)
        self.now = utc(2026, 3, 4, 12)
        self.events = [SpendEvent(utc(2026, 3, 4, 8), 1000)]

    def test_respects_pace_by_default(self) -> None:
        self.assertTrue(can_spend(self.cap, self.events, self.now, 320))
        self.assertFalse(can_spend(self.cap, self.events, self.now, 321))

    def test_remaining_only_when_pace_ignored(self) -> None:
        self.assertTrue(
            can_spend(self.cap, self.events, self.now, 1400, respect_pace=False)
        )
        self.assertFalse(
            can_spend(self.cap, self.events, self.now, 1401, respect_pace=False)
        )

    def test_zero_amount_always_allowed(self) -> None:
        events = [SpendEvent(utc(2026, 3, 4, 8), 5000)]
        self.assertTrue(can_spend(self.cap, events, self.now, 0))

    def test_rejects_invalid_amount(self) -> None:
        for amount in (-1, 1.5, True, "10"):
            with self.subTest(amount=amount):
                with self.assertRaises(SpendPacingError):
                    can_spend(self.cap, [], self.now, amount)  # type: ignore[arg-type]


class ValidationTests(unittest.TestCase):
    def test_cap_rejects_bad_limit(self) -> None:
        for limit in (0, -5, 10.0, True, "100"):
            with self.subTest(limit=limit):
                with self.assertRaises(SpendPacingError):
                    DailyCap(limit=limit, tz=UTC)  # type: ignore[arg-type]

    def test_cap_rejects_bad_tolerance(self) -> None:
        for tolerance in (-1, 0.5, False):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(SpendPacingError):
                    DailyCap(limit=1, tz=UTC, tolerance_bps=tolerance)  # type: ignore[arg-type]

    def test_cap_rejects_bad_tz(self) -> None:
        with self.assertRaises(SpendPacingError):
            DailyCap(limit=1, tz="UTC")  # type: ignore[arg-type]

    def test_cap_rejects_bad_day_start(self) -> None:
        with self.assertRaises(SpendPacingError):
            DailyCap(limit=1, tz=UTC, day_start="06:00")  # type: ignore[arg-type]
        with self.assertRaises(SpendPacingError):
            DailyCap(limit=1, tz=UTC, day_start=time(6, tzinfo=UTC))

    def test_event_rejects_naive_or_non_datetime(self) -> None:
        with self.assertRaises(SpendPacingError):
            SpendEvent(datetime(2026, 3, 4, 12), 1)
        with self.assertRaises(SpendPacingError):
            SpendEvent("2026-03-04T12:00:00Z", 1)  # type: ignore[arg-type]

    def test_event_rejects_bad_amount(self) -> None:
        for amount in (-1, 2.5, None, False):
            with self.subTest(amount=amount):
                with self.assertRaises(SpendPacingError):
                    SpendEvent(utc(2026, 3, 4), amount)  # type: ignore[arg-type]

    def test_evaluate_rejects_naive_now(self) -> None:
        with self.assertRaises(SpendPacingError):
            evaluate_pacing(DailyCap(limit=1, tz=UTC), [], datetime(2026, 3, 4))

    def test_evaluate_rejects_non_event_items(self) -> None:
        with self.assertRaises(SpendPacingError):
            evaluate_pacing(
                DailyCap(limit=1, tz=UTC), [(utc(2026, 3, 4), 1)], utc(2026, 3, 4, 1)  # type: ignore[list-item]
            )

    def test_evaluate_rejects_non_cap(self) -> None:
        with self.assertRaises(SpendPacingError):
            evaluate_pacing(1000, [], utc(2026, 3, 4))  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpendPacingError, ValueError))


class RenderSummaryTests(unittest.TestCase):
    def test_summary_lines_and_signature(self) -> None:
        cap = DailyCap(limit=2400, tz=UTC)
        events = [SpendEvent(utc(2026, 3, 4, 8), 1000)]
        report = evaluate_pacing(cap, events, utc(2026, 3, 4, 12))
        self.assertEqual(
            render_summary(report, "Graded private repo jobs"),
            "\n".join(
                [
                    "Spend pacing for Graded private repo jobs: on_pace",
                    "Window: 2026-03-04T00:00:00+00:00 to 2026-03-05T00:00:00+00:00"
                    " (50.00% elapsed)",
                    "Spent 1000 of 2400 (expected 1200 by now)",
                    "Remaining today: 1400; spendable now at pace: 320",
                    "-- The Ormas team",
                ]
            ),
        )

    def test_summary_reports_overspend(self) -> None:
        cap = DailyCap(limit=100, tz=UTC)
        events = [SpendEvent(utc(2026, 3, 4, 1), 150)]
        report = evaluate_pacing(cap, events, utc(2026, 3, 4, 6))
        text = render_summary(report, "public repo jobs")
        self.assertIn("public repo jobs: exhausted", text)
        self.assertIn("Over cap by 50", text)
        self.assertTrue(text.endswith("-- The Ormas team"))

    def test_summary_rejects_blank_label(self) -> None:
        report = evaluate_pacing(DailyCap(limit=1, tz=UTC), [], utc(2026, 3, 4))
        for label in ("", "   ", None):
            with self.subTest(label=label):
                with self.assertRaises(SpendPacingError):
                    render_summary(report, label)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
