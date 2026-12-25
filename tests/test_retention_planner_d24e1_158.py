import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_158 import Artifact, RetentionPolicy, plan_retention

UTC = timezone.utc


def art(name, ts, size=10, pinned=False):
    return Artifact(name, ts, size, pinned)


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        a = art("a", datetime(2024, 1, 1, 10, 5, tzinfo=UTC))
        b = art("b", datetime(2024, 1, 1, 10, 50, tzinfo=UTC))
        c = art("c", datetime(2024, 1, 1, 9, 59, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual([x.name for x in plan.keep], ["b", "c"])
        self.assertEqual([x.name for x in plan.prune], ["a"])

    def test_timezone_aware_bucketing_in_utc(self) -> None:
        plus5 = timezone(timedelta(hours=5))
        a = art("a", datetime(2024, 1, 2, 3, 0, tzinfo=plus5))  # 22:00 UTC Jan 1
        b = art("b", datetime(2024, 1, 1, 23, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual([x.name for x in plan.keep], ["b"])
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2024, 1, 1))])

    def test_day_boundary(self) -> None:
        a = art("a", datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(len(plan.keep), 2)

    def test_week_and_month_boundaries(self) -> None:
        sun = art("sun", datetime(2024, 1, 7, 12, tzinfo=UTC))
        mon = art("mon", datetime(2024, 1, 8, 12, tzinfo=UTC))
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual([x.name for x in plan.keep], ["mon"])
        jan = art("jan", datetime(2024, 1, 31, 23, 59, tzinfo=UTC))
        feb = art("feb", datetime(2024, 2, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([jan, feb], RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(len(plan.keep), 2)
        plan = plan_retention([jan, feb], RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual([x.name for x in plan.keep], ["feb"])

    def test_pinned_and_latest_floor_with_zero_counts(self) -> None:
        arts = [art("a" + str(i), datetime(2024, 1, 1, i, tzinfo=UTC)) for i in range(5)]
        arts[0] = art("a0", arts[0].created_at, 10, pinned=True)
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual({x.name for x in plan.keep}, {"a0", "a4", "a3"})
        self.assertEqual(plan.reasons["a0"], ("pinned",))
        self.assertFalse(any(x.pinned for x in plan.prune))
        empty = plan_retention(arts[1:], RetentionPolicy(min_latest=0))
        self.assertEqual(len(empty.keep), 0)

    def test_reclaimed_bytes(self) -> None:
        arts = [
            art("old", datetime(2024, 1, 1, tzinfo=UTC), 100),
            art("pin", datetime(2024, 1, 2, tzinfo=UTC), 50, pinned=True),
            art("mid", datetime(2024, 1, 3, tzinfo=UTC), 7),
            art("new", datetime(2024, 1, 4, tzinfo=UTC), 5),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 107)
        self.assertEqual(plan.kept_bytes, 55)

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", t), art("x", t)])
        with self.assertRaises(ValueError):
            plan_retention([art("x", t, -1)])


if __name__ == "__main__":
    unittest.main()
