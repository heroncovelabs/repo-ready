import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_046 import (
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
    def test_hourly_boundary(self):
        base = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
        arts = [
            art("a", base + timedelta(minutes=59)),
            art("b", base + timedelta(minutes=1)),
            art("c", base - timedelta(minutes=1)),
        ]
        p = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(p.keep), {"a", "c"})
        self.assertEqual(names(p.prune), {"b"})
        self.assertEqual(p.reclaimed_bytes, 10)

    def test_timezone_converted_to_utc(self):
        tz = timezone(timedelta(hours=5))
        x = art("x", datetime(2024, 1, 2, 2, 0, tzinfo=tz))  # 2024-01-01 21:00 UTC
        y = art("y", datetime(2024, 1, 1, 22, 0, tzinfo=UTC))
        p = plan_retention([x, y], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(p.keep), {"y"})

    def test_daily_weekly_monthly(self):
        arts = [
            art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan15", datetime(2024, 1, 15, tzinfo=UTC)),
            art("dec", datetime(2023, 12, 31, tzinfo=UTC)),
        ]
        p = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(p.keep), {"feb1", "jan31"})
        p = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(p.keep), {"feb1"})
        p = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
        self.assertEqual(names(p.keep), {"feb1", "jan31", "jan15"})

    def test_pinned_and_floor_with_zero_counts(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art(f"n{i}", base + timedelta(days=i), 5) for i in range(5)]
        arts[0] = art("n0", base, 5, pinned=True)
        p = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(p.keep), {"n0", "n4", "n3"})
        self.assertEqual(p.reclaimed_bytes, 10)
        self.assertFalse(any(a.pinned for a in p.prune))
        self.assertIn("pinned", p.reasons["n0"])

    def test_all_zero_prunes_unprotected(self):
        a = art("a", datetime(2024, 1, 1, tzinfo=UTC), 7)
        p = plan_retention([a], RetentionPolicy(min_latest=0))
        self.assertEqual(p.reclaimed_bytes, 7)
        self.assertEqual(p.keep, ())

    def test_invalid(self):
        naive = art("n", datetime(2024, 1, 1))
        with self.assertRaises(RetentionError):
            plan_retention([naive], RetentionPolicy())
        ok = art("o", datetime(2024, 1, 1, tzinfo=UTC))
        with self.assertRaises(RetentionError):
            plan_retention([ok], RetentionPolicy(hourly=-1))
        with self.assertRaises(RetentionError):
            plan_retention([ok, ok], RetentionPolicy())
        with self.assertRaises(RetentionError):
            plan_retention([art("s", ok.created_at, -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
