import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_191 import (
    Artifact,
    RetentionError,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=10, pinned=False):
    return Artifact(name, ts, size, pinned)


class TestRetention(unittest.TestCase):
    def test_zero_counts_keep_latest_floor_and_pins(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(hours=i), 5) for i in range(4)]
        arts[0] = art("a0", base, 5, True)
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual({a.name for a in plan.keep}, {"a0", "a3"})
        self.assertEqual(plan.reclaimed_bytes, 10)

    def test_zero_floor_zero_counts_prunes_all_unpinned(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        plan = plan_retention([art("x", base), art("y", base, pinned=True)],
                              RetentionPolicy(min_latest=0))
        self.assertEqual([a.name for a in plan.prune], ["x"])

    def test_hour_boundary_and_timezone(self):
        tz = timezone(timedelta(hours=2))
        a = art("a", datetime(2024, 1, 1, 1, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 1, 1, 4, 0, 0, tzinfo=tz))  # 02:00 UTC
        c = art("c", datetime(2024, 1, 1, 2, 30, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual({x.name for x in plan.keep}, {"c", "a"})
        self.assertEqual([x.name for x in plan.prune], ["b"])

    def test_daily_boundary(self):
        a = art("a", datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(len(plan.keep), 2)

    def test_weekly_and_monthly(self):
        # 2024-01-07 is Sunday (week 1), 2024-01-08 Monday (week 2)
        a = art("a", datetime(2024, 1, 7, 12, tzinfo=UTC))
        b = art("b", datetime(2024, 1, 8, 12, tzinfo=UTC))
        c = art("c", datetime(2024, 1, 9, 12, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual({x.name for x in plan.keep}, {"a", "c"})
        d = art("d", datetime(2023, 12, 31, 23, tzinfo=UTC))
        plan = plan_retention([a, d], RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual([x.name for x in plan.keep], ["a"])
        plan = plan_retention([a, d], RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(len(plan.keep), 2)

    def test_never_prunes_pinned(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i), 3, i % 2 == 0) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertFalse(any(a.pinned for a in plan.prune))
        self.assertEqual(plan.reclaimed_bytes, 15)

    def test_errors(self):
        with self.assertRaises(RetentionError):
            plan_retention([art("n", datetime(2024, 1, 1))], RetentionPolicy())
        ts = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionPolicy(daily=-1))
        with self.assertRaises(RetentionError):
            plan_retention([art("a", ts), art("a", ts)], RetentionPolicy())
        with self.assertRaises(RetentionError):
            plan_retention([art("a", ts, -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
