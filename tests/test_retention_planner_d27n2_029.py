import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_029 import Artifact, RetentionPlan, plan_retention

UTC = timezone.utc
BASE = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return [a.name for a in items]


class RetentionPlannerTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        items = [
            art("a", BASE),
            art("b", BASE - timedelta(minutes=10)),
            art("c", BASE - timedelta(minutes=90)),
        ]
        plan = plan_retention(items, hourly=2, latest=0)
        self.assertEqual(names(plan.keep), ["a", "b"])
        self.assertEqual(names(plan.prune), ["c"])

    def test_daily_weekly_monthly_buckets(self):
        items = [
            art("d0", datetime(2026, 3, 15, 8, tzinfo=UTC)),
            art("d1", datetime(2026, 3, 14, 8, tzinfo=UTC)),
            art("d2", datetime(2026, 3, 13, 8, tzinfo=UTC)),
            art("m", datetime(2026, 2, 20, 8, tzinfo=UTC)),
        ]
        plan = plan_retention(items, daily=2, latest=0)
        self.assertEqual(names(plan.keep), ["d0", "d1"])
        plan = plan_retention(items, monthly=2, latest=0)
        self.assertEqual(names(plan.keep), ["d0", "m"])
        plan = plan_retention(items, weekly=1, latest=0)
        self.assertEqual(names(plan.keep), ["d0"])

    def test_bucket_boundary_month_and_iso_week(self):
        # 2026-03-01 is a Sunday (ISO week 9); 2026-03-02 starts week 10.
        items = [
            art("sun", datetime(2026, 3, 1, 23, 59, tzinfo=UTC)),
            art("mon", datetime(2026, 3, 2, 0, 1, tzinfo=UTC)),
            art("feb", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(items, weekly=2, latest=0)
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        plan = plan_retention(items, monthly=2, latest=0)
        self.assertEqual(names(plan.keep), ["mon", "feb"])

    def test_timezone_aware_non_utc_is_normalised(self):
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at UTC+2 is 23:30 UTC on 2026-03-14, so "other" (23:45 UTC)
        # is the newest artifact of that UTC day.
        late = art("late", datetime(2026, 3, 15, 1, 30, tzinfo=plus_two))
        other = art("other", datetime(2026, 3, 14, 23, 45, tzinfo=UTC))
        plan = plan_retention([other, late], daily=1, latest=0)
        self.assertEqual(names(plan.keep), ["other"])
        self.assertEqual(names(plan.prune), ["late"])

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2026, 1, 1))], latest=1)

    def test_latest_floor_kept_with_zero_counts(self):
        items = [art(f"x{i}", BASE - timedelta(days=i)) for i in range(4)]
        plan = plan_retention(items, latest=2)
        self.assertEqual(names(plan.keep), ["x0", "x1"])
        self.assertEqual(names(plan.prune), ["x2", "x3"])

    def test_default_latest_floor_is_one(self):
        items = [art("new", BASE), art("old", BASE - timedelta(days=30))]
        plan = plan_retention(items)
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_always_kept(self):
        items = [
            art("new", BASE),
            art("pin", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
        ]
        plan = plan_retention(items, latest=0)
        self.assertEqual(names(plan.keep), ["pin"])
        self.assertEqual(names(plan.prune), ["new", "old"])

    def test_pinned_never_pruned_even_with_zero_counts(self):
        items = [art("p", BASE - timedelta(days=9), pinned=True), art("q", BASE)]
        plan = plan_retention(items, latest=0)
        self.assertIn("p", names(plan.keep))
        self.assertNotIn("p", names(plan.prune))

    def test_reclaimed_bytes_sums_pruned_only(self):
        items = [
            art("keep", BASE, size=100),
            art("pin", BASE - timedelta(days=60), size=7, pinned=True),
            art("gone1", BASE - timedelta(days=61), size=40),
            art("gone2", BASE - timedelta(days=62), size=2),
        ]
        plan = plan_retention(items, latest=1)
        self.assertIsInstance(plan, RetentionPlan)
        self.assertEqual(plan.reclaimed_bytes, 42)
        self.assertEqual(names(plan.prune), ["gone1", "gone2"])

    def test_no_protected_artifact_in_prune(self):
        items = [art(f"a{i}", BASE - timedelta(hours=i * 7), pinned=(i % 3 == 0)) for i in range(30)]
        plan = plan_retention(items, hourly=2, daily=3, weekly=2, monthly=1, latest=2)
        pruned = set(names(plan.prune))
        for a in items:
            if a.pinned:
                self.assertNotIn(a.name, pruned)
        self.assertTrue({"a0", "a1"}.issubset(set(names(plan.keep))))
        self.assertEqual(len(plan.keep) + len(plan.prune), len(items))

    def test_empty_input(self):
        plan = plan_retention([], daily=3)
        self.assertEqual(plan, RetentionPlan(keep=(), prune=(), reclaimed_bytes=0))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([], daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([], latest=-1)
        with self.assertRaises(ValueError):
            plan_retention([], hourly=True)
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)])


if __name__ == "__main__":
    unittest.main()
