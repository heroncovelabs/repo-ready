import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    RetentionError,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, dt, size=10, pinned=False):
    return Artifact(name, dt, size, pinned)


def names(items):
    return {a.name for a in items}


class TestRetention(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.reclaimed_bytes, 30)

    def test_zero_floor_zero_counts_prunes_unpinned(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art("a", base), art("p", base, pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"p"})
        self.assertEqual(names(plan.prune), {"a"})

    def test_pinned_override_and_bytes(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art("old-pin", base, 100, True),
            art("old", base + timedelta(minutes=1), 7),
            art("new", base + timedelta(days=40), 5),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), {"old-pin", "new"})
        self.assertEqual(plan.reclaimed_bytes, 7)
        self.assertNotIn("old-pin", names(plan.prune))

    def test_hourly_bucket_boundary(self):
        t = datetime(2024, 1, 1, 10, 59, 59, tzinfo=UTC)
        arts = [
            art("a", t),
            art("b", t + timedelta(seconds=1)),  # 11:00:00 new bucket
            art("c", t - timedelta(minutes=10)),  # same hour as a
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(names(plan.prune), {"c"})

    def test_daily_uses_utc_for_offsets(self):
        tz = timezone(timedelta(hours=5))
        a = art("a", datetime(2024, 1, 2, 3, 0, tzinfo=tz))  # Jan 1 22:00 UTC
        b = art("b", datetime(2024, 1, 1, 20, 0, tzinfo=UTC))  # same UTC day
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"a"})

    def test_weekly_iso_boundary(self):
        sun = art("sun", datetime(2024, 1, 7, 23, 59, tzinfo=UTC))
        mon = art("mon", datetime(2024, 1, 8, 0, 0, tzinfo=UTC))
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon"})
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})

    def test_monthly_boundary(self):
        a = art("a", datetime(2024, 1, 31, 23, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 2, 1, 0, 0, tzinfo=UTC))
        c = art("c", datetime(2024, 2, 15, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})

    def test_invalid_inputs(self):
        now = datetime(2024, 1, 1)
        with self.assertRaises(RetentionError):
            plan_retention([art("a", now)])
        aware = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([art("a", aware)], RetentionPolicy(daily=-1))
        with self.assertRaises(RetentionError):
            plan_retention([art("a", aware), art("a", aware)])
        with self.assertRaises(RetentionError):
            plan_retention([art("a", aware, size=-1)])


if __name__ == "__main__":
    unittest.main()
