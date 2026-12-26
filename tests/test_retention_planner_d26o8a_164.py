import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_164 import (
    Artifact,
    RetentionConfig,
    RetentionError,
    RetentionPlan,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, ts, size=10, pinned=False):
    return Artifact(name, ts, size, pinned)


def names(items):
    return sorted(a.name for a in items)


class TestRetention(unittest.TestCase):
    def test_zero_counts_keeps_latest_floor(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionConfig(min_latest=2))
        self.assertEqual(names(plan.keep), ["a3", "a4"])
        self.assertEqual(plan.reclaimed_bytes, 30)

    def test_zero_everything_prunes_unpinned(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art("a", base), art("b", base + timedelta(hours=1))]
        plan = plan_retention(arts, RetentionConfig(min_latest=0))
        self.assertEqual(plan.keep, [])
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_pinned_override(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art("old", base, 100, pinned=True), art("new", base + timedelta(days=9))]
        plan = plan_retention(arts, RetentionConfig(min_latest=1))
        self.assertEqual(names(plan.keep), ["new", "old"])
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertIn("pinned", plan.reasons["old"])

    def test_protected_names(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art("x", base, 5), art("y", base + timedelta(days=1), 7)]
        plan = plan_retention(arts, RetentionConfig(min_latest=0), protected=["x"])
        self.assertEqual(names(plan.keep), ["x"])
        self.assertEqual(plan.reclaimed_bytes, 7)

    def test_hourly_bucket_boundary(self):
        t = datetime(2024, 5, 1, 10, 59, 59, tzinfo=UTC)
        arts = [
            art("h10a", t - timedelta(minutes=30)),
            art("h10b", t),
            art("h11", t + timedelta(seconds=1)),
        ]
        plan = plan_retention(arts, RetentionConfig(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["h10b", "h11"])

    def test_daily_boundary_with_timezone(self):
        tz = timezone(timedelta(hours=-5))
        # 2024-05-01 20:00 -05:00 == 2024-05-02 01:00 UTC
        a = art("a", datetime(2024, 5, 1, 20, 0, tzinfo=tz))
        b = art("b", datetime(2024, 5, 2, 3, 0, tzinfo=UTC))
        c = art("c", datetime(2024, 5, 1, 23, 59, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionConfig(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        plan = plan_retention([a, b, c], RetentionConfig(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["b", "c"])

    def test_weekly_and_monthly(self):
        # 2024-04-28 is Sunday (ISO week 17), 2024-04-29 Monday (week 18)
        sun = art("sun", datetime(2024, 4, 28, 23, 59, tzinfo=UTC))
        mon = art("mon", datetime(2024, 4, 29, 0, 0, tzinfo=UTC))
        may = art("may", datetime(2024, 5, 1, 0, 0, tzinfo=UTC))
        # may (Wed 2024-05-01) shares ISO week 18 with mon; sun is week 17
        plan = plan_retention([sun, mon, may], RetentionConfig(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["may"])
        plan = plan_retention([sun, mon, may], RetentionConfig(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["may", "sun"])
        plan = plan_retention([sun, mon, may], RetentionConfig(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["may", "mon"])

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(RetentionError):
            plan_retention([art("a", datetime(2024, 1, 1))], RetentionConfig())

    def test_invalid_config_and_duplicates(self):
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionConfig(daily=-1))
        with self.assertRaises(RetentionError):
            plan_retention([art("a", t), art("a", t)], RetentionConfig())
        with self.assertRaises(RetentionError):
            plan_retention([art("a", t, -1)], RetentionConfig())

    def test_verify_plan_detects_violation(self):
        t = datetime(2024, 1, 1, tzinfo=UTC)
        bad = RetentionPlan(prune=[art("p", t, 3, pinned=True)], reclaimed_bytes=3)
        with self.assertRaises(RetentionError):
            verify_plan(bad)
        bad2 = RetentionPlan(prune=[art("q", t, 3)], reclaimed_bytes=3)
        with self.assertRaises(RetentionError):
            verify_plan(bad2, protected=["q"])

    def test_byte_reclamation(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i), size=100 * (i + 1)) for i in range(4)]
        plan = plan_retention(arts, RetentionConfig(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["a3"])
        self.assertEqual(plan.reclaimed_bytes, 100 + 200 + 300)


if __name__ == "__main__":
    unittest.main()
