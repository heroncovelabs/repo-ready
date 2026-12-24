import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_d10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, ts, size=10, pinned=False):
    return Artifact(name, ts, size, pinned)


def names(arts):
    return {a.name for a in arts}


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
        arts = [
            art("a", base + timedelta(minutes=5)),
            art("b", base + timedelta(minutes=50)),
            art("c", base - timedelta(hours=1) + timedelta(minutes=30)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"b", "c"})
        self.assertEqual(names(plan.prune), {"a"})

    def test_hour_boundary(self):
        arts = [
            art("x", datetime(2024, 5, 1, 10, 0, 0, tzinfo=UTC)),
            art("y", datetime(2024, 5, 1, 9, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"x", "y"})

    def test_timezone_aware_converted_to_utc(self):
        est = timezone(timedelta(hours=-5))
        # 2024-05-01 23:30 EST == 2024-05-02 04:30 UTC; same UTC day as b.
        a = art("a", datetime(2024, 5, 1, 23, 30, tzinfo=est))
        b = art("b", datetime(2024, 5, 2, 1, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"a"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2024, 1, 1))], RetentionPolicy())

    def test_daily_boundary_midnight(self):
        arts = [
            art("d1", datetime(2024, 5, 2, 0, 0, tzinfo=UTC)),
            art("d0", datetime(2024, 5, 1, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d0", "d1"})

    def test_weekly_iso_boundary(self):
        # 2024-05-05 is Sunday, 2024-05-06 Monday (new ISO week).
        arts = [
            art("mon", datetime(2024, 5, 6, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2024, 5, 5, 23, 0, tzinfo=UTC)),
            art("sat", datetime(2024, 5, 4, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary_and_year_rollover(self):
        arts = [
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
            art("dec2", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
            art("dec1", datetime(2023, 12, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan", "dec2"})
        self.assertEqual(names(plan.prune), {"dec1"})

    def test_pinned_override_with_zero_counts(self):
        old = datetime(2020, 1, 1, tzinfo=UTC)
        arts = [art("p", old, 100, pinned=True), art("q", old + timedelta(days=1), 50)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"p"})
        self.assertEqual(names(plan.prune), {"q"})
        self.assertIn("pinned", plan.reasons["p"])

    def test_min_latest_floor_with_zero_counts(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(len(plan.prune), 3)

    def test_byte_reclamation(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art("new", base + timedelta(days=3), 1),
            art("pin", base + timedelta(days=2), 20, pinned=True),
            art("o1", base + timedelta(days=1), 300),
            art("o2", base, 4000),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 4300)
        self.assertEqual(plan.kept_bytes, 21)

    def test_verify_plan_detects_pinned_deletion(self):
        p = art("p", datetime(2024, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(p,)))

    def test_empty_and_validation(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", t), art("a", t)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
