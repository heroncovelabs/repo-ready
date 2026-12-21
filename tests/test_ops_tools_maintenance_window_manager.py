import json
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.ops_tools_maintenance_window_manager import (
    DEFAULT_MAX_DURATION,
    MaintenanceWindowError,
    MaintenanceWindowManager,
)

T0 = datetime(2030, 1, 1, tzinfo=timezone.utc)
SECOND = timedelta(seconds=1)


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def manager(hours: float = 4, gap_hours: float = 0) -> MaintenanceWindowManager:
    return MaintenanceWindowManager(timedelta(hours=hours), timedelta(hours=gap_hours))


def add(m, window_id, start, end, repo="org/app", **kwargs):
    return m.schedule(window_id, repo, at(start), at(end), "upgrade", **kwargs)


class DurationCapTests(unittest.TestCase):
    def test_exact_maximum_is_accepted(self):
        self.assertEqual(add(manager(), "a", 0, 4).duration, timedelta(hours=4))

    def test_default_maximum(self):
        m = MaintenanceWindowManager()
        with self.assertRaises(MaintenanceWindowError):
            m.schedule("a", "r", T0, T0 + DEFAULT_MAX_DURATION + SECOND, "x")

    def test_over_maximum_is_rejected_and_not_stored(self):
        m = manager()
        with self.assertRaisesRegex(MaintenanceWindowError, "exceeds"):
            m.schedule("a", "r", T0, at(4) + SECOND, "x")
        self.assertEqual(m.windows(), [])

    def test_touching_and_overlapping_windows_are_summed(self):
        for start in (3, 2):
            m = manager()
            add(m, "a", 0, 3)
            with self.assertRaises(MaintenanceWindowError):
                add(m, "b", start, 5)

    def test_window_before_existing_one_is_summed(self):
        m = manager()
        add(m, "b", 3, 6)
        with self.assertRaises(MaintenanceWindowError):
            add(m, "a", 0, 3)

    def test_bridging_window_is_rejected(self):
        m = manager()
        add(m, "a", 0, 2)
        add(m, "b", 3, 5)
        with self.assertRaises(MaintenanceWindowError):
            add(m, "c", 2, 3)

    def test_separate_pauses_and_other_repos_are_independent(self):
        m = manager()
        add(m, "a", 0, 4)
        add(m, "b", 5, 9)
        add(m, "c", -5, -1)
        add(m, "d", 4, 8, repo="org/other")
        self.assertEqual(len(m.windows()), 4)

    def test_min_gap_joins_nearby_windows(self):
        m = manager(gap_hours=1)
        add(m, "a", 0, 3)
        with self.assertRaises(MaintenanceWindowError):
            add(m, "b", 4, 5)
        add(m, "c", 5, 8)

    def test_extend_respects_cap(self):
        m = manager()
        add(m, "a", 0, 2)
        self.assertEqual(m.extend("a", at(4), at(1)).end, at(4))
        with self.assertRaises(MaintenanceWindowError):
            m.extend("a", at(4) + SECOND, at(1))
        self.assertEqual(m.get("a").end, at(4))

    def test_invalid_policy(self):
        for args in ((timedelta(0),), (-SECOND,), (4,), (SECOND, -SECOND)):
            with self.assertRaises(MaintenanceWindowError):
                MaintenanceWindowManager(*args)


class LifecycleTests(unittest.TestCase):
    def test_state_boundaries(self):
        m = manager()
        window = add(m, "a", 1, 2)
        self.assertEqual(window.state(at(1) - SECOND), "scheduled")
        self.assertEqual(window.state(at(1)), "active")
        self.assertEqual(window.state(at(2)), "completed")
        self.assertTrue(m.is_paused("org/app", at(1)))
        self.assertFalse(m.is_paused("org/app", at(2)))
        self.assertFalse(m.is_paused("org/other", at(1)))

    def test_active_and_scheduled_are_ordered(self):
        m = manager()
        add(m, "late", 3, 4, repo="z")
        add(m, "b", 0, 2, repo="b")
        add(m, "a", 0, 2, repo="a")
        self.assertEqual([w.window_id for w in m.active(at(1))], ["a", "b"])
        self.assertEqual([w.window_id for w in m.scheduled(at(1))], ["late"])

    def test_cancel_only_before_start_and_frees_the_cap(self):
        m = manager()
        add(m, "a", 1, 5)
        with self.assertRaises(MaintenanceWindowError):
            m.cancel("a", at(1))
        self.assertEqual(m.cancel("a", at(0)).state(at(2)), "cancelled")
        add(m, "b", 1, 5)
        with self.assertRaises(MaintenanceWindowError):
            m.extend("a", at(6), at(0))

    def test_complete_ends_active_window_early(self):
        m = manager()
        add(m, "a", 0, 4)
        with self.assertRaises(MaintenanceWindowError):
            m.complete("a", at(0))
        self.assertEqual(m.complete("a", at(1)).end, at(1))
        self.assertFalse(m.is_paused("org/app", at(1)))
        with self.assertRaises(MaintenanceWindowError):
            m.complete("a", at(2))
        with self.assertRaises(MaintenanceWindowError):
            m.extend("a", at(3), at(2))

    def test_invalid_input(self):
        good = {"window_id": "a", "repo": "r", "start": at(0), "end": at(1), "reason": "x"}
        bad = (
            {"window_id": ""},
            {"repo": "bad name"},
            {"repo": "r\n"},
            {"end": at(0)},
            {"start": datetime(2030, 1, 1)},
            {"reason": " "},
            {"reason": "two\nlines"},
            {"visibility": "internal"},
            {"graded": "yes"},
        )
        for change in bad:
            with self.subTest(change=change), self.assertRaises(MaintenanceWindowError):
                manager().schedule(**{**good, **change})

    def test_duplicate_and_unknown_ids(self):
        m = manager()
        add(m, "a", 0, 1)
        with self.assertRaises(MaintenanceWindowError):
            add(m, "a", 2, 3)
        with self.assertRaises(MaintenanceWindowError):
            m.get("missing")

    def test_offsets_are_normalized_to_utc(self):
        zone = timezone(timedelta(hours=2))
        window = manager().schedule("a", "r", at(0).astimezone(zone), at(1), "x")
        self.assertEqual(window.start.isoformat(), "2030-01-01T00:00:00+00:00")


class SerializationAndRenderTests(unittest.TestCase):
    def test_round_trip(self):
        m = manager()
        add(m, "a", 0, 4, visibility="public", graded=True)
        add(m, "b", 6, 7)
        m.cancel("b", at(0))
        data = json.loads(json.dumps(m.to_dict()))
        loaded = MaintenanceWindowManager.from_dict(data, timedelta(hours=4))
        self.assertEqual(loaded.windows(), m.windows())

    def test_load_enforces_current_policy(self):
        m = manager()
        add(m, "a", 0, 4)
        with self.assertRaises(MaintenanceWindowError):
            MaintenanceWindowManager.from_dict(m.to_dict(), timedelta(hours=3))

    def test_load_rejects_malformed_snapshots(self):
        m = manager()
        add(m, "a", 0, 1)
        item = m.to_dict()["windows"][0]
        for data in (
            [],
            {},
            {"windows": [{}]},
            {"windows": [{**item, "start": 5}]},
            {"windows": [{**item, "visibility": []}]},
            {"windows": [item, item]},
        ):
            with self.subTest(data=data), self.assertRaises(MaintenanceWindowError):
                MaintenanceWindowManager.from_dict(data)

    def test_render_status(self):
        m = manager()
        add(m, "a", 0, 2, visibility="public", graded=True)
        add(m, "b", 3, 4, repo="org/internal")
        self.assertEqual(
            m.render_status(at(1)),
            "# Maintenance status\n\nAs of 2030-01-01T01:00:00+00:00.\n\n"
            "## Active pauses\n\n"
            "- `org/app` (public repo, Graded): 2030-01-01T00:00:00+00:00 to "
            "2030-01-01T02:00:00+00:00. upgrade\n\n"
            "## Scheduled pauses\n\n"
            "- `org/internal` (private repo): 2030-01-01T03:00:00+00:00 to "
            "2030-01-01T04:00:00+00:00. upgrade\n\n"
            "The Ormas team\n",
        )

    def test_render_empty(self):
        self.assertEqual(manager().render_status(T0).count("None."), 2)


if __name__ == "__main__":
    unittest.main()
