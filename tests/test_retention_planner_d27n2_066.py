import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_066 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, *args, size=10, pinned=False):
    return Artifact(name, datetime(*args, tzinfo=UTC), size, pinned)


def names(items):
    return sorted(a.name for a in items)


class TestRetention(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self):
        arts = [art("a", 2026, 1, 1), art("b", 2026, 1, 2), art("c", 2026, 1, 3)]
        plan = plan_retention(arts, RetentionPolicy(min_keep_latest=1))
        self.assertEqual(names(plan.keep), ["c"])
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_zero_floor_zero_counts_prunes_all_but_pinned(self):
        arts = [art("a", 2026, 1, 1), art("b", 2026, 1, 2, pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(min_keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])
        self.assertEqual(plan.reasons["b"], ("pinned",))

    def test_hourly_bucket_boundaries(self):
        arts = [
            art("h1a", 2026, 1, 1, 10, 59),
            art("h1b", 2026, 1, 1, 10, 0),
            art("h0", 2026, 1, 1, 9, 59),
            art("h_1", 2026, 1, 1, 8, 0),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), ["h0", "h1a"])

    def test_daily_midnight_boundary(self):
        arts = [art("d2", 2026, 1, 2, 0, 0), art("d1", 2026, 1, 1, 23, 59), art("d0", 2025, 12, 31)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), ["d1", "d2"])

    def test_weekly_monday_boundary(self):
        # 2026-01-05 is Monday
        arts = [art("mon", 2026, 1, 5), art("sun", 2026, 1, 4, 23, 59), art("old", 2025, 12, 29)]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])

    def test_monthly_boundary(self):
        arts = [art("feb", 2026, 2, 1), art("jan", 2026, 1, 31, 23, 59), art("dec", 2025, 12, 1)]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb", "jan"])

    def test_timezone_conversion_to_utc(self):
        plus5 = timezone(timedelta(hours=5))
        # 2026-01-02 02:00+05:00 == 2026-01-01 21:00 UTC
        a = Artifact("a", datetime(2026, 1, 2, 2, tzinfo=plus5), 5)
        b = art("b", 2026, 1, 1, 22)
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(RetentionError):
            plan_retention([Artifact("a", datetime(2026, 1, 1), 1)], RetentionPolicy())

    def test_invalid_inputs(self):
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionPolicy(hourly=-1))
        with self.assertRaises(RetentionError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())
        with self.assertRaises(RetentionError):
            plan_retention([Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), -1)], RetentionPolicy())

    def test_byte_reclamation_and_partition(self):
        arts = [art(f"a{i}", 2026, 1, 1, i, size=100 * (i + 1)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_keep_latest=0))
        self.assertEqual(names(plan.keep), ["a4"])
        self.assertEqual(plan.reclaimed_bytes, 100 + 200 + 300 + 400)
        self.assertEqual(len(plan.keep) + len(plan.prune), 5)

    def test_verify_plan_detects_unsafe(self):
        p = art("p", 2026, 1, 1, pinned=True)
        bad = RetentionPlan((), (p,), 10, {})
        with self.assertRaises(RetentionError):
            verify_plan(bad, RetentionPolicy(min_keep_latest=0))
        q = art("q", 2026, 1, 1)
        with self.assertRaises(RetentionError):
            verify_plan(RetentionPlan((), (q,), 10, {}), RetentionPolicy(min_keep_latest=1))

    def test_empty(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
