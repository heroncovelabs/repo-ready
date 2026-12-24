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


class TestRetention(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual([a.name for a in plan.keep], ["a3", "a2"])
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_floor_zero_prunes_all(self):
        plan = plan_retention([art("x", datetime(2024, 1, 1, tzinfo=UTC), 7)], RetentionPolicy(min_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 7)

    def test_pinned_override(self):
        old = art("old", datetime(2020, 1, 1, tzinfo=UTC), 100, True)
        new = art("new", datetime(2024, 1, 1, tzinfo=UTC), 5)
        plan = plan_retention([old, new], RetentionPolicy(min_latest=1))
        self.assertIn(old, plan.keep)
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_hourly_boundary_and_timezone(self):
        est = timezone(timedelta(hours=-5))
        a = art("a", datetime(2024, 1, 1, 10, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC))
        c = art("c", datetime(2024, 1, 1, 6, 30, tzinfo=est))  # 11:30 UTC, same hour as b
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual({x.name for x in plan.keep}, {"c", "a"})
        self.assertEqual([x.name for x in plan.prune], ["b"])

    def test_daily_boundary(self):
        a = art("a", datetime(2024, 1, 1, 23, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 1, 2, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(len(plan.keep), 2)

    def test_weekly_iso_boundary(self):
        sun = art("sun", datetime(2024, 1, 7, 23, tzinfo=UTC))
        mon = art("mon", datetime(2024, 1, 8, 0, tzinfo=UTC))
        sat = art("sat", datetime(2024, 1, 6, 1, tzinfo=UTC))
        plan = plan_retention([sun, mon, sat], RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual({x.name for x in plan.keep}, {"mon", "sun"})
        self.assertEqual(plan.reclaimed_bytes, 10)

    def test_monthly_boundary(self):
        a = art("a", datetime(2024, 1, 31, 23, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 2, 1, 0, 0, tzinfo=UTC))
        c = art("c", datetime(2024, 2, 15, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual({x.name for x in plan.keep}, {"c", "a"})

    def test_invalid_input(self):
        with self.assertRaises(RetentionError):
            plan_retention([art("n", datetime(2024, 1, 1))], RetentionPolicy())
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionPolicy(daily=-1))
        with self.assertRaises(RetentionError):
            plan_retention([art("n", datetime(2024, 1, 1, tzinfo=UTC), -1)], RetentionPolicy())
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([art("n", t), art("n", t)], RetentionPolicy())

    def test_verify_rejects_pinned_prune(self):
        p = art("p", datetime(2024, 1, 1, tzinfo=UTC), 3, True)
        bad = RetentionPlan(keep=(), prune=(p,), reclaimed_bytes=3)
        with self.assertRaises(RetentionError):
            verify_plan(bad, RetentionPolicy(min_latest=0))
        q = replace(p, pinned=False)
        bad2 = RetentionPlan(keep=(), prune=(q,), reclaimed_bytes=3)
        with self.assertRaises(RetentionError):
            verify_plan(bad2, RetentionPolicy(min_latest=1))


if __name__ == "__main__":
    unittest.main()
