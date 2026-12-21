import unittest
from datetime import datetime, timezone

from repo_ready.bot_bridge_disposition_window_tracker import (
    APPROACHING,
    DISPOSED,
    ON_TRACK,
    TIMED_OUT,
    classify,
    parse_time,
    render_markdown,
    track_windows,
)

NOW = "2026-01-10T12:00:00Z"


def rec(task_id="t1", delivered="2026-01-08T12:00:00Z", **extra):
    base = {"task_id": task_id, "repo_visibility": "public repo", "delivered_at": delivered}
    base.update(extra)
    return base


class ParseTimeTests(unittest.TestCase):
    def test_z_suffix_and_naive(self):
        a = parse_time("2026-01-01T00:00:00Z")
        b = parse_time("2026-01-01T00:00:00")
        self.assertEqual(a, b)
        self.assertEqual(a.tzinfo, timezone.utc)

    def test_offset_converted(self):
        self.assertEqual(parse_time("2026-01-01T02:00:00+02:00"), parse_time("2026-01-01T00:00:00Z"))

    def test_datetime_passthrough(self):
        self.assertEqual(parse_time(datetime(2026, 1, 1)).hour, 0)

    def test_invalid(self):
        for bad in ("nope", 5, None):
            with self.assertRaises(ValueError):
                parse_time(bad)


class ClassifyTests(unittest.TestCase):
    def test_on_track(self):
        s = classify(rec(delivered="2026-01-10T00:00:00Z"), NOW)
        self.assertEqual(s.status, ON_TRACK)
        self.assertEqual(s.hours_remaining, 60.0)

    def test_approaching(self):
        s = classify(rec(), NOW)
        self.assertEqual(s.status, APPROACHING)
        self.assertEqual(s.hours_remaining, 24.0)

    def test_threshold_edges(self):
        self.assertEqual(classify(rec(delivered="2026-01-08T11:00:00Z"), NOW).status, APPROACHING)
        self.assertEqual(classify(rec(delivered="2026-01-08T13:00:00Z"), NOW).status, ON_TRACK)

    def test_timed_out_boundary(self):
        s = classify(rec(delivered="2026-01-07T12:00:00Z"), NOW)
        self.assertEqual(s.status, TIMED_OUT)
        self.assertEqual(s.hours_remaining, 0.0)

    def test_custom_window_and_warning(self):
        s = classify(rec(window_hours=10, delivered="2026-01-10T05:00:00Z"), NOW, warning_hours=5)
        self.assertEqual(s.status, APPROACHING)

    def test_disposed(self):
        s = classify(rec(disposition="accepted"), NOW)
        self.assertEqual(s.status, DISPOSED)
        self.assertEqual(s.disposition, "accepted")

    def test_disposed_in_time_and_late(self):
        ok = classify(rec(disposition="rejected", disposed_at="2026-01-09T00:00:00Z"), NOW)
        self.assertEqual(ok.status, DISPOSED)
        late = classify(rec(disposition="accepted", disposed_at="2026-01-12T00:00:00Z"), NOW)
        self.assertEqual(late.status, TIMED_OUT)
        self.assertIsNone(late.disposition)

    def test_private_repo(self):
        r = rec()
        r["repo_visibility"] = "private repo"
        self.assertEqual(classify(r, NOW).repo_visibility, "private repo")

    def test_invalid_records(self):
        missing = rec()
        del missing["delivered_at"]
        bad_vis = rec()
        bad_vis["repo_visibility"] = "internal"
        bad = [
            "x",
            rec(task_id=""),
            bad_vis,
            missing,
            rec(window_hours=0),
            rec(window_hours=True),
            rec(window_hours="5"),
            rec(disposition="maybe"),
            rec(delivered="garbage"),
        ]
        for record in bad:
            with self.assertRaises(ValueError, msg=repr(record)):
                classify(record, NOW)


class TrackTests(unittest.TestCase):
    def test_ordering_and_errors(self):
        records = [
            rec("d", disposition="accepted"),
            rec("c", delivered="2026-01-01T00:00:00Z"),
            rec("b", delivered="2026-01-10T00:00:00Z"),
            rec("a"),
            {"task_id": "bad"},
        ]
        result = track_windows(records, NOW)
        self.assertEqual([s.task_id for s in result.states], ["a", "b", "c", "d"])
        self.assertEqual(
            [s.status for s in result.states], [APPROACHING, ON_TRACK, TIMED_OUT, DISPOSED]
        )
        self.assertEqual(len(result.errors), 1)
        self.assertTrue(result.errors[0].startswith("record 4:"))
        self.assertEqual([s.task_id for s in result.approaching], ["a"])
        self.assertEqual([s.task_id for s in result.timed_out], ["c"])

    def test_tie_break_by_task_id(self):
        result = track_windows([rec("z"), rec("m")], NOW)
        self.assertEqual([s.task_id for s in result.states], ["m", "z"])

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            track_windows([], NOW, warning_hours=0)
        with self.assertRaises(ValueError):
            track_windows([], NOW, default_window_hours=-1)

    def test_empty(self):
        result = track_windows([], NOW)
        self.assertEqual(result.states, ())
        self.assertIn("No tasks are approaching", render_markdown(result))


class RenderTests(unittest.TestCase):
    def test_render_deterministic(self):
        records = [rec("a"), rec("c", delivered="2026-01-01T00:00:00Z"), {"task_id": 1}]
        text = render_markdown(track_windows(records, NOW))
        self.assertEqual(text, render_markdown(track_windows(records, NOW)))
        self.assertIn("approaching: 1", text)
        self.assertIn("- a (public repo): 24.0h left", text)
        self.assertIn("## Timed out", text)
        self.assertIn("## Errors", text)
        self.assertTrue(text.rstrip().endswith("Signed, The Ormas team"))


if __name__ == "__main__":
    unittest.main()
