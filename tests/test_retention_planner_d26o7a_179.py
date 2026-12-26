import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_179 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, when, size=10, pinned=False):
    return Artifact(name, when, size, pinned)


def names(items):
    return sorted(a.name for a in items)


class TestRetentionPlanner(unittest.TestCase):
    def test_zero_counts_keep_only_latest_floor(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["a4"])
        self.assertEqual(len(plan.prune), 4)

    def test_zero_floor_zero_counts_prunes_all_unpinned(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [art("a", base), art("b", base + timedelta(hours=1), pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_hourly_keeps_newest_per_hour(self):
        t = datetime(2024, 3, 1, 10, 0, tzinfo=UTC)
        arts = [
            art("h10a", t + timedelta(minutes=5)),
            art("h10b", t + timedelta(minutes=50)),
            art("h09", t - timedelta(minutes=1)),
            art("h08", t - timedelta(hours=2)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h09", "h10b"])

    def test_daily_boundary_at_midnight_utc(self):
        arts = [
            art("late", datetime(2024, 3, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2024, 3, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])
        plan = plan_retention(arts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early"])

    def test_timezone_aware_converted_to_utc(self):
        est = timezone(timedelta(hours=-5))
        # 2024-03-01 20:00 -05:00 == 2024-03-02 01:00 UTC
        a = art("a", datetime(2024, 3, 1, 20, 0, tzinfo=est))
        b = art("b", datetime(2024, 3, 2, 2, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_naive_treated_as_utc(self):
        a = art("a", datetime(2024, 3, 1, 12))
        b = art("b", datetime(2024, 3, 1, 13, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])

    def test_weekly_boundary_monday(self):
        sunday = art("sun", datetime(2024, 3, 3, 23, 0, tzinfo=UTC))
        monday = art("mon", datetime(2024, 3, 4, 0, 0, tzinfo=UTC))
        plan = plan_retention([sunday, monday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        plan = plan_retention([sunday, monday], RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon"])

    def test_monthly_boundary_and_year_rollover(self):
        dec = art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC))
        jan = art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC))
        jan2 = art("jan2", datetime(2024, 1, 15, tzinfo=UTC))
        plan = plan_retention([dec, jan, jan2], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["dec", "jan2"])

    def test_pinned_overrides_zero_counts(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [
            art("old-pinned", base - timedelta(days=400), 500, pinned=True),
            art("new", base, 100),
            art("old", base - timedelta(days=300), 200),
        ]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=1))
        self.assertIn("old-pinned", names(plan.keep))
        self.assertEqual(names(plan.prune), ["old"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_reclaimed_bytes(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [
            art("a", base, 100),
            art("b", base - timedelta(days=1), 250),
            art("c", base - timedelta(days=2), 400, pinned=True),
            art("d", base - timedelta(days=3), 1000),
        ]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1250)
        self.assertEqual(plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune))

    def test_no_protected_in_prune_property(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [
            art(f"a{i}", base - timedelta(hours=7 * i), 1, pinned=i % 4 == 0)
            for i in range(40)
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=2, keep_latest=3))
        for a in plan.prune:
            self.assertFalse(a.pinned)
            self.assertNotIn(a.name, plan.protected)
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(TypeError):
            RetentionPolicy(daily="1")
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", t), art("a", t)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", t, -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
