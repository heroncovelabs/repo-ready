import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_116 import (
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
    def test_hourly_keeps_newest_per_hour(self):
        a = [
            art("a", datetime(2024, 5, 1, 10, 5, tzinfo=UTC)),
            art("b", datetime(2024, 5, 1, 10, 50, tzinfo=UTC)),
            art("c", datetime(2024, 5, 1, 9, 59, tzinfo=UTC)),
            art("d", datetime(2024, 5, 1, 8, 0, tzinfo=UTC)),
        ]
        p = plan_retention(a, RetentionPolicy(hourly=2, min_keep_latest=0))
        self.assertEqual(names(p.keep), {"b", "c"})
        self.assertEqual(names(p.prune), {"a", "d"})

    def test_timezone_aware_converted_to_utc(self):
        plus5 = timezone(timedelta(hours=5))
        # 2024-05-02 02:00+05:00 == 2024-05-01 21:00 UTC -> same UTC day as b
        a = [
            art("a", datetime(2024, 5, 2, 2, 0, tzinfo=plus5)),
            art("b", datetime(2024, 5, 1, 23, 0, tzinfo=UTC)),
        ]
        p = plan_retention(a, RetentionPolicy(daily=1, min_keep_latest=0))
        self.assertEqual(names(p.keep), {"b"})

    def test_naive_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))], RetentionPolicy())

    def test_daily_boundary(self):
        a = [
            art("late", datetime(2024, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2024, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        p = plan_retention(a, RetentionPolicy(daily=2, min_keep_latest=0))
        self.assertEqual(names(p.keep), {"late", "early"})

    def test_weekly_iso_boundary(self):
        # Sunday 2024-05-05 and Monday 2024-05-06 are different ISO weeks.
        a = [
            art("sun", datetime(2024, 5, 5, 12, tzinfo=UTC)),
            art("mon", datetime(2024, 5, 6, 12, tzinfo=UTC)),
            art("tue", datetime(2024, 5, 7, 12, tzinfo=UTC)),
        ]
        p = plan_retention(a, RetentionPolicy(weekly=2, min_keep_latest=0))
        self.assertEqual(names(p.keep), {"tue", "sun"})

    def test_monthly_year_boundary(self):
        a = [
            art("dec", datetime(2023, 12, 31, 23, tzinfo=UTC)),
            art("jan1", datetime(2024, 1, 1, 1, tzinfo=UTC)),
            art("jan2", datetime(2024, 1, 20, tzinfo=UTC)),
        ]
        p = plan_retention(a, RetentionPolicy(monthly=2, min_keep_latest=0))
        self.assertEqual(names(p.keep), {"jan2", "dec"})

    def test_zero_counts_keep_latest_floor(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        a = [art(f"a{i}", base + timedelta(days=i)) for i in range(5)]
        p = plan_retention(a, RetentionPolicy(min_keep_latest=2))
        self.assertEqual(names(p.keep), {"a4", "a3"})
        self.assertEqual(len(p.prune), 3)

    def test_all_zero_prunes_everything_unprotected(self):
        a = [art("a", datetime(2024, 1, 1, tzinfo=UTC))]
        p = plan_retention(a, RetentionPolicy(min_keep_latest=0))
        self.assertEqual(names(p.prune), {"a"})

    def test_pinned_override(self):
        a = [
            art("old", datetime(2020, 1, 1, tzinfo=UTC), 100, pinned=True),
            art("new", datetime(2024, 1, 1, tzinfo=UTC), 5),
            art("mid", datetime(2022, 1, 1, tzinfo=UTC), 7),
        ]
        p = plan_retention(a, RetentionPolicy(min_keep_latest=1))
        self.assertEqual(names(p.keep), {"old", "new"})
        self.assertEqual(names(p.prune), {"mid"})
        self.assertIn("pinned", p.reasons["old"])

    def test_reclaimed_bytes(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        a = [
            art("a", base, 100),
            art("b", base + timedelta(days=1), 200),
            art("c", base + timedelta(days=2), 400, pinned=True),
            art("d", base + timedelta(days=3), 800),
        ]
        p = plan_retention(a, RetentionPolicy(min_keep_latest=1))
        self.assertEqual(p.reclaimed_bytes, 300)
        self.assertFalse(any(x.pinned for x in p.prune))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", t), art("a", t)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", t, -1)], RetentionPolicy())

    def test_combined_tiers_reasons(self):
        t = datetime(2024, 5, 1, 10, tzinfo=UTC)
        p = plan_retention([art("a", t)], RetentionPolicy(hourly=1, daily=1, min_keep_latest=0))
        self.assertEqual(p.reasons["a"], ("hourly", "daily"))


if __name__ == "__main__":
    unittest.main()
