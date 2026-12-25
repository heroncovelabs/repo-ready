import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_091 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, dt, size=10, pinned=False):
    return Artifact(name, dt, size, pinned)


class TestRetentionPlanner(unittest.TestCase):
    def test_naive_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2024, 1, 1))

    def test_hourly_keeps_newest_per_bucket(self):
        a = art("a", datetime(2024, 1, 1, 10, 5, tzinfo=UTC))
        b = art("b", datetime(2024, 1, 1, 10, 50, tzinfo=UTC))
        c = art("c", datetime(2024, 1, 1, 9, 59, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual({x.name for x in plan.keep}, {"b", "c"})
        self.assertEqual([x.name for x in plan.prune], ["a"])

    def test_timezone_converted_to_utc(self):
        tz = timezone(timedelta(hours=5))
        a = art("a", datetime(2024, 1, 2, 3, 0, tzinfo=tz))  # 2024-01-01 22:00 UTC
        b = art("b", datetime(2024, 1, 1, 23, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual([x.name for x in plan.keep], ["b"])

    def test_day_boundary(self):
        a = art("a", datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(len(plan.keep), 2)

    def test_weekly_and_monthly(self):
        arts = [
            art("w1", datetime(2024, 1, 1, tzinfo=UTC)),  # Monday
            art("w1b", datetime(2024, 1, 7, tzinfo=UTC)),  # Sunday, same ISO week
            art("w2", datetime(2024, 1, 8, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 20, tzinfo=UTC)),
        ]
        wk = plan_retention(arts, RetentionPolicy(weekly=3, keep_latest=0))
        self.assertEqual({x.name for x in wk.keep}, {"feb", "w2", "w1b"})
        mo = plan_retention(arts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual({x.name for x in mo.keep}, {"feb", "w2"})

    def test_zero_counts_keep_latest_floor(self):
        arts = [art(str(i), datetime(2024, 1, 1, i, tzinfo=UTC)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=2))
        self.assertEqual([x.name for x in plan.keep], ["4", "3"])
        self.assertEqual(len(plan.prune), 3)

    def test_pinned_override(self):
        arts = [
            art("old", datetime(2020, 1, 1, tzinfo=UTC), size=100, pinned=True),
            art("mid", datetime(2021, 1, 1, tzinfo=UTC), size=50),
            art("new", datetime(2024, 1, 1, tzinfo=UTC), size=1),
        ]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=1))
        self.assertEqual({x.name for x in plan.keep}, {"old", "new"})
        self.assertIn("pinned", plan.reasons["old"])
        self.assertFalse(any(x.pinned for x in plan.prune))

    def test_reclaimed_bytes(self):
        arts = [
            art("a", datetime(2024, 1, 1, tzinfo=UTC), size=100),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), size=200),
            art("c", datetime(2024, 1, 3, tzinfo=UTC), size=400),
        ]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 300)
        self.assertEqual(plan.kept_bytes, 400)

    def test_empty_and_duplicates(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))
        d = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", d), art("a", d)], RetentionPolicy())

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)


if __name__ == "__main__":
    unittest.main()
