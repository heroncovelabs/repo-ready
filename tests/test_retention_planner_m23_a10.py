import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_a10 import (
    Artifact,
    RetentionConfig,
    RetentionError,
    RetentionPlan,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, dt, size=10, pinned=False):
    return Artifact(name, dt, size, pinned)


class TestRetention(unittest.TestCase):
    def test_zero_counts_floor_and_pins(self):
        base = datetime(2024, 5, 1, 12, tzinfo=UTC)
        items = [art(f"a{i}", base - timedelta(days=i), 5) for i in range(4)]
        items[3] = art("a3", items[3].created_at, 5, True)
        plan = plan_retention(items, RetentionConfig(min_keep_latest=1))
        self.assertEqual({a.name for a in plan.keep}, {"a0", "a3"})
        self.assertEqual(plan.reclaimed_bytes, 10)

    def test_floor_zero_and_counts_zero_prunes_all_unpinned(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        plan = plan_retention([art("x", base), art("y", base, 7)], RetentionConfig(min_keep_latest=0))
        self.assertEqual(len(plan.prune), 2)
        self.assertEqual(plan.reclaimed_bytes, 17)

    def test_hour_boundary(self):
        items = [
            art("a", datetime(2024, 1, 1, 10, 59, 59, tzinfo=UTC)),
            art("b", datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC)),
            art("c", datetime(2024, 1, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionConfig(hourly=2, min_keep_latest=0))
        self.assertEqual({a.name for a in plan.keep}, {"a", "c"})

    def test_timezone_converted_to_utc(self):
        est = timezone(timedelta(hours=-5))
        items = [
            art("late", datetime(2024, 1, 1, 20, 0, tzinfo=est)),  # Jan 2 01:00 UTC
            art("early", datetime(2024, 1, 1, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionConfig(daily=2, min_keep_latest=0))
        self.assertEqual(len(plan.keep), 2)

    def test_naive_rejected(self):
        with self.assertRaises(RetentionError):
            plan_retention([art("n", datetime(2024, 1, 1))], RetentionConfig())

    def test_week_and_month_boundaries(self):
        items = [
            art("sun", datetime(2024, 3, 31, 23, tzinfo=UTC)),  # ISO week 13
            art("mon", datetime(2024, 4, 1, 0, tzinfo=UTC)),  # ISO week 14, April
            art("mon2", datetime(2024, 4, 1, 5, tzinfo=UTC)),
        ]
        w = plan_retention(items, RetentionConfig(weekly=2, min_keep_latest=0))
        self.assertEqual({a.name for a in w.keep}, {"sun", "mon2"})
        m = plan_retention(items, RetentionConfig(monthly=1, min_keep_latest=0))
        self.assertEqual({a.name for a in m.keep}, {"mon2"})
        m2 = plan_retention(items, RetentionConfig(monthly=2, min_keep_latest=0))
        self.assertEqual({a.name for a in m2.keep}, {"mon2", "sun"})

    def test_daily_keeps_newest_per_day(self):
        items = [
            art("d1a", datetime(2024, 1, 1, 1, tzinfo=UTC), 3),
            art("d1b", datetime(2024, 1, 1, 22, tzinfo=UTC), 4),
            art("d2", datetime(2024, 1, 2, 3, tzinfo=UTC), 5),
        ]
        plan = plan_retention(items, RetentionConfig(daily=2, min_keep_latest=0))
        self.assertEqual({a.name for a in plan.prune}, {"d1a"})
        self.assertEqual(plan.reclaimed_bytes, 3)

    def test_invalid_config(self):
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionConfig(hourly=-1))
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionConfig(daily=True))

    def test_duplicates_and_bad_size(self):
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([art("a", t), art("a", t)], RetentionConfig())
        with self.assertRaises(RetentionError):
            plan_retention([art("a", t, -1)], RetentionConfig())

    def test_verify_plan_detects_violation(self):
        t = datetime(2024, 1, 1, tzinfo=UTC)
        bad = RetentionPlan(keep=(), prune=(art("p", t, 1, True),), reclaimed_bytes=1)
        with self.assertRaises(RetentionError):
            verify_plan(bad)
        bad2 = RetentionPlan(keep=(), prune=(art("q", t, 1),), reclaimed_bytes=1)
        with self.assertRaises(RetentionError):
            verify_plan(bad2, ["q"])


if __name__ == "__main__":
    unittest.main()
