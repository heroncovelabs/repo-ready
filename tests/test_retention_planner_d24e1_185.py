import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_185 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    bucket_key,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, dt, size=10, pinned=False):
    return Artifact(name, dt, size, pinned)


def names(items):
    return {a.name for a in items}


class RetentionPlannerTest(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
        arts = [
            art("a", base + timedelta(minutes=5)),
            art("b", base + timedelta(minutes=50)),
            art("c", base - timedelta(hours=1)),
            art("d", base - timedelta(hours=2)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b", "c"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_hour_boundary(self):
        a = datetime(2024, 5, 1, 9, 59, 59, tzinfo=UTC)
        b = datetime(2024, 5, 1, 10, 0, 0, tzinfo=UTC)
        self.assertNotEqual(bucket_key(a, "hourly"), bucket_key(b, "hourly"))
        self.assertEqual(bucket_key(a, "daily"), bucket_key(b, "daily"))

    def test_timezone_normalised_to_utc(self):
        plus5 = timezone(timedelta(hours=5))
        local = datetime(2024, 5, 2, 3, 0, tzinfo=plus5)  # 2024-05-01 22:00 UTC
        self.assertEqual(bucket_key(local, "daily"), (2024, 5, 1))
        self.assertEqual(bucket_key(local, "hourly"), (2024, 5, 1, 22))

    def test_naive_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))], RetentionPolicy())

    def test_daily_weekly_monthly_boundaries(self):
        sun = datetime(2024, 5, 5, 23, 59, tzinfo=UTC)
        mon = datetime(2024, 5, 6, 0, 0, tzinfo=UTC)
        self.assertNotEqual(bucket_key(sun, "weekly"), bucket_key(mon, "weekly"))
        self.assertEqual(bucket_key(sun, "monthly"), bucket_key(mon, "monthly"))
        end = datetime(2024, 5, 31, 23, 59, tzinfo=UTC)
        self.assertNotEqual(
            bucket_key(end, "monthly"), bucket_key(end + timedelta(minutes=1), "monthly")
        )
        self.assertEqual(bucket_key(datetime(2024, 12, 30, tzinfo=UTC), "weekly"), (2025, 1))

    def test_gfs_combined(self):
        now = datetime(2024, 6, 15, 12, 0, tzinfo=UTC)
        arts = [art(f"n{i}", now - timedelta(days=i)) for i in range(90)]
        plan = plan_retention(
            arts, RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        kept = names(plan.keep)
        self.assertTrue({"n0", "n1", "n2"} <= kept)
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)
        self.assertLessEqual(len(kept), 7)
        self.assertIn("monthly", plan.reasons["n0"])

    def test_zero_counts_prune_all_but_floor(self):
        now = datetime(2024, 6, 15, tzinfo=UTC)
        arts = [art(f"n{i}", now - timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=0))
        self.assertEqual(len(plan.keep), 0)
        plan = plan_retention(arts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"n0", "n1"})

    def test_pinned_override(self):
        now = datetime(2024, 6, 15, tzinfo=UTC)
        arts = [art("old", now - timedelta(days=400), 99, pinned=True), art("new", now, 1)]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertEqual(plan.reclaimed_bytes, 1)

    def test_reclaimed_bytes(self):
        now = datetime(2024, 6, 15, tzinfo=UTC)
        arts = [
            art("a", now, 100),
            art("b", now - timedelta(days=1), 200),
            art("c", now - timedelta(days=2), 300, pinned=True),
            art("d", now - timedelta(days=3), 400),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(names(plan.prune), {"b", "d"})
        self.assertEqual(plan.reclaimed_bytes, 600)
        self.assertEqual(plan.kept_bytes, 400)

    def test_verify_plan_detects_violation(self):
        now = datetime(2024, 6, 15, tzinfo=UTC)
        bad = RetentionPlan(keep=(), prune=(art("p", now, pinned=True),))
        with self.assertRaises(AssertionError):
            verify_plan(bad)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        now = datetime(2024, 6, 15, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", now), art("a", now)], RetentionPolicy())

    def test_empty(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
