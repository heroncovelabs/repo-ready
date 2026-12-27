import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_014 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=10, pinned=False):
    return Artifact(name, ts, size, pinned)


def names(items):
    return {a.name for a in items}


class TestRetention(unittest.TestCase):
    def test_zero_policy_prunes_all_and_reclaims(self):
        t = datetime(2026, 1, 1, tzinfo=UTC)
        plan = plan_retention([art("a", t, 5), art("b", t + timedelta(hours=1), 7)], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 12)

    def test_pinned_and_latest_floor_with_zero_counts(self):
        t = datetime(2026, 1, 1, tzinfo=UTC)
        items = [art(f"a{i}", t + timedelta(days=i), 3, pinned=(i == 0)) for i in range(5)]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a0", "a3", "a4"})
        self.assertEqual(plan.reclaimed_bytes, 6)
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_hourly_buckets_keep_newest_per_hour(self):
        base = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
        items = [
            art("h10a", base + timedelta(minutes=5)),
            art("h10b", base + timedelta(minutes=50)),
            art("h11", base + timedelta(minutes=65)),
            art("h12", base + timedelta(minutes=130)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), {"h12", "h11"})

    def test_hour_boundary(self):
        a = art("a", datetime(2026, 3, 1, 10, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2026, 3, 1, 11, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), {"a", "b"})
        plan = plan_retention([a, b], RetentionPolicy(hourly=1))
        self.assertEqual(names(plan.keep), {"b"})

    def test_timezone_converted_to_utc(self):
        plus5 = timezone(timedelta(hours=5))
        a = art("a", datetime(2026, 3, 2, 2, 0, tzinfo=plus5))  # 2026-03-01 21:00 UTC
        b = art("b", datetime(2026, 3, 1, 23, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), {"b"})
        self.assertEqual(plan.reasons["b"], ("daily",))

    def test_weekly_and_monthly_boundaries(self):
        sun = art("sun", datetime(2026, 3, 1, 12, tzinfo=UTC))
        mon = art("mon", datetime(2026, 3, 2, 12, tzinfo=UTC))
        feb = art("feb", datetime(2026, 2, 28, 23, 59, 59, tzinfo=UTC))
        plan = plan_retention([sun, mon, feb], RetentionPolicy(weekly=1))
        self.assertEqual(names(plan.keep), {"mon"})
        plan = plan_retention([sun, mon, feb], RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), {"mon", "feb"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1))], RetentionPolicy())

    def test_invalid_policy_and_inputs(self):
        t = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([], RetentionPolicy(hourly=-1))
        with self.assertRaises(ValueError):
            plan_retention([art("a", t, -1)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", t), art("a", t)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
