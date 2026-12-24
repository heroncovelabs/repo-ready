import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_022 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, ts, size=10, pinned=False):
    return Artifact(name, ts, size, pinned)


def names(items):
    return {a.name for a in items}


class RetentionPlannerTests(unittest.TestCase):
    def test_zero_policy_keeps_latest_floor(self):
        t = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art(f"a{i}", t + timedelta(hours=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_keep_latest=2))
        self.assertEqual(names(plan.keep), {"a3", "a2"})
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_zero_everything_prunes_all_unpinned(self):
        t = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art("a", t), art("b", t + timedelta(hours=1), pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"b"})
        self.assertEqual(names(plan.prune), {"a"})

    def test_hourly_bucket_boundaries(self):
        base = datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
        arts = [
            art("h09_59", base - timedelta(seconds=1)),
            art("h10_00", base),
            art("h10_59", base + timedelta(minutes=59)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"h10_59", "h09_59"})
        self.assertEqual(names(plan.prune), {"h10_00"})

    def test_daily_boundary_uses_utc_for_aware_offsets(self):
        tz = timezone(timedelta(hours=-5))
        a = art("a", datetime(2024, 5, 1, 20, 0, tzinfo=tz))  # May 2 01:00 UTC
        b = art("b", datetime(2024, 5, 2, 12, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=5, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"b"})
        self.assertEqual(names(plan.prune), {"a"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])

    def test_weekly_iso_boundary(self):
        # 2024-05-05 is Sunday (week 18), 2024-05-06 Monday (week 19)
        sun = art("sun", datetime(2024, 5, 5, 23, 59, tzinfo=UTC))
        mon = art("mon", datetime(2024, 5, 6, 0, 0, tzinfo=UTC))
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=1, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon"})

    def test_monthly_boundary_and_newest_per_bucket(self):
        arts = [
            art("jan_end", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb_a", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb_b", datetime(2024, 2, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan_end", "feb_b"})
        self.assertEqual(names(plan.prune), {"feb_a"})

    def test_pinned_override_with_zero_counts(self):
        t = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art("old", t - timedelta(days=900), 100, pinned=True), art("new", t, 5)]
        plan = plan_retention(arts, RetentionPolicy(min_keep_latest=0))
        self.assertIn("old", names(plan.keep))
        self.assertIn("pinned", plan.reasons["old"])
        self.assertEqual(names(plan.prune), {"new"})
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_reclaimed_bytes(self):
        t = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art(f"a{i}", t + timedelta(days=i), size=100 * (i + 1)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 100 + 200 + 300)
        self.assertEqual(plan.kept_bytes, 400)

    def test_verify_plan_detects_violation(self):
        t = datetime(2024, 5, 1, tzinfo=UTC)
        bad = RetentionPlan(keep=(), prune=(art("p", t, pinned=True),))
        with self.assertRaises(AssertionError):
            verify_plan(bad)

    def test_validation(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        t = datetime(2024, 5, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", t), art("a", t)])


if __name__ == "__main__":
    unittest.main()
