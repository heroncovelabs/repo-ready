import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, dt, size=10, pinned=False):
    return Artifact(name, dt, size, pinned)


def names(items):
    return {a.name for a in items}


class TestRetention(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a3"})
        self.assertEqual(plan.reclaimed_bytes, 30)

    def test_zero_floor_prunes_all_unpinned(self):
        arts = [art("a", datetime(2024, 5, 1, tzinfo=UTC), 5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.prune), {"a"})
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_pinned_override(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art("old", base, 100, pinned=True), art("new", base + timedelta(days=9), 1)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), {"old", "new"})
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertIn("pinned", plan.reasons["old"])

    def test_hourly_boundary(self):
        arts = [
            art("a", datetime(2024, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("b", datetime(2024, 5, 1, 11, 0, 0, tzinfo=UTC)),
            art("c", datetime(2024, 5, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_timezone_converted_to_utc(self):
        tz = timezone(timedelta(hours=-5))
        # 2024-05-01 20:00 -05:00 == 2024-05-02 01:00 UTC
        a = art("a", datetime(2024, 5, 1, 20, tzinfo=tz))
        b = art("b", datetime(2024, 5, 2, 3, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"b"})
        self.assertEqual(names(plan.prune), {"a"})

    def test_daily_boundary_midnight(self):
        a = art("a", datetime(2024, 5, 1, 23, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 5, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})

    def test_weekly_iso_boundary(self):
        # Sunday 2024-05-05 and Monday 2024-05-06 are in different ISO weeks
        a = art("a", datetime(2024, 5, 5, 23, tzinfo=UTC))
        b = art("b", datetime(2024, 5, 6, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        plan = plan_retention([a, b], RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"b"})

    def test_monthly_boundary_and_year(self):
        a = art("a", datetime(2023, 12, 31, 23, tzinfo=UTC), 7)
        b = art("b", datetime(2024, 1, 1, 0, tzinfo=UTC), 3)
        plan = plan_retention([a, b], RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        plan = plan_retention([a, b], RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 7)

    def test_naive_rejected(self):
        with self.assertRaises(RetentionError):
            plan_retention([art("a", datetime(2024, 1, 1))])

    def test_invalid_policy_and_duplicates(self):
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionPolicy(daily=-1))
        with self.assertRaises(RetentionError):
            plan_retention([art("a", t), art("a", t)])
        with self.assertRaises(RetentionError):
            plan_retention([art("a", t, -1)])

    def test_verify_plan_detects_pinned_prune(self):
        t = datetime(2024, 1, 1, tzinfo=UTC)
        p = art("p", t, 4, pinned=True)
        bad = RetentionPlan(keep=(), prune=(p,), reclaimed_bytes=4)
        with self.assertRaises(RetentionError):
            verify_plan(bad)
        bad2 = RetentionPlan(keep=(), prune=(replace(p, pinned=False),), reclaimed_bytes=1)
        with self.assertRaises(RetentionError):
            verify_plan(bad2)

    def test_empty(self):
        plan = plan_retention([])
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
