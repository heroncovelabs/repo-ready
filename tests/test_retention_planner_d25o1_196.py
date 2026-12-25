import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_196 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=10, pinned=False):
    return Artifact(name, ts, size, pinned)


def names(items):
    return {a.name for a in items}


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_keeps_newest_per_bucket(self):
        base = datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
        arts = [
            art("a", base + timedelta(minutes=5)),
            art("b", base + timedelta(minutes=50)),
            art("c", base - timedelta(minutes=1)),
            art("d", base - timedelta(hours=3)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"b", "c"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_hour_boundary(self):
        arts = [
            art("x", datetime(2024, 5, 1, 9, 59, 59, tzinfo=UTC)),
            art("y", datetime(2024, 5, 1, 10, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"x", "y"})

    def test_timezone_aware_converted_to_utc(self):
        est = timezone(timedelta(hours=-5))
        # 2024-05-01 23:00 EST == 2024-05-02 04:00 UTC -> same UTC day as "early".
        arts = [
            art("late", datetime(2024, 5, 1, 23, 0, tzinfo=est)),
            art("early", datetime(2024, 5, 2, 3, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_keep=0))
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2024, 1, 1))], RetentionPolicy())

    def test_daily_boundary(self):
        arts = [
            art("d1", datetime(2024, 5, 1, 23, 59, tzinfo=UTC)),
            art("d2", datetime(2024, 5, 2, 0, 0, tzinfo=UTC)),
            art("d3", datetime(2024, 5, 2, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"d1", "d3"})

    def test_weekly_iso_boundary(self):
        arts = [
            art("sun", datetime(2024, 4, 28, 12, tzinfo=UTC)),  # ISO week 17
            art("mon", datetime(2024, 4, 29, 0, 0, tzinfo=UTC)),  # ISO week 18
            art("wed", datetime(2024, 5, 1, 12, tzinfo=UTC)),  # ISO week 18
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"wed", "sun"})

    def test_monthly_boundary_and_year_rollover(self):
        arts = [
            art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
            art("jan1", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
            art("jan2", datetime(2024, 1, 20, tzinfo=UTC)),
            art("nov", datetime(2023, 11, 5, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"jan2", "dec"})

    def test_zero_counts_keep_latest_floor(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art("a" + str(i), base + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_keep=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(len(plan.prune), 3)

    def test_all_zero_prunes_everything(self):
        arts = [art("a", datetime(2024, 5, 1, tzinfo=UTC))]
        plan = plan_retention(arts, RetentionPolicy(min_keep=0))
        self.assertEqual(names(plan.prune), {"a"})

    def test_pinned_overrides(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [
            art("old", base - timedelta(days=400), pinned=True),
            art("new", base),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_keep=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertIn("pinned", plan.reasons["old"])
        self.assertEqual(names(plan.prune), {"new"})

    def test_reclaimed_bytes(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [
            art("a", base, 100),
            art("b", base - timedelta(days=1), 200),
            art("c", base - timedelta(days=2), 300, pinned=True),
            art("d", base - timedelta(days=3), 400),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_keep=1))
        self.assertEqual(plan.reclaimed_bytes, 600)
        self.assertEqual(plan.kept_bytes, 400)
        self.assertEqual(names(plan.keep), {"a", "c"})

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", t), art("a", t)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", t, -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
