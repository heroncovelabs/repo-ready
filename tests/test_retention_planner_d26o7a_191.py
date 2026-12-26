import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_191 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, when, size=10, pinned=False):
    return Artifact(name, when, size, pinned)


def names(arts):
    return {a.name for a in arts}


class TestRetention(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
        arts = [
            art("a", base + timedelta(minutes=5)),
            art("b", base + timedelta(minutes=50)),
            art("c", base - timedelta(minutes=10)),
            art("d", base - timedelta(hours=5)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"b", "c"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_hour_boundary(self) -> None:
        arts = [
            art("x", datetime(2024, 1, 1, 10, 59, 59, tzinfo=UTC)),
            art("y", datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"x", "y"})

    def test_timezone_aware_converted_to_utc(self) -> None:
        plus5 = timezone(timedelta(hours=5))
        # 2024-01-02 01:00+05:00 == 2024-01-01 20:00 UTC
        a = art("a", datetime(2024, 1, 2, 1, 0, tzinfo=plus5))
        b = art("b", datetime(2024, 1, 1, 23, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_keep_latest=0))
        # Same UTC day -> only newest (b) kept
        self.assertEqual(names(plan.keep), {"b"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2024, 1, 1))], RetentionPolicy())

    def test_daily_boundary_midnight_utc(self) -> None:
        arts = [
            art("late", datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "early"})

    def test_weekly_iso_boundary(self) -> None:
        # 2024-01-07 is Sunday (week 1), 2024-01-08 is Monday (week 2)
        arts = [
            art("sun", datetime(2024, 1, 7, 12, tzinfo=UTC)),
            art("mon", datetime(2024, 1, 8, 12, tzinfo=UTC)),
            art("sat", datetime(2024, 1, 6, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary(self) -> None:
        arts = [
            art("jan", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb2", datetime(2024, 2, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan", "feb2"})
        self.assertEqual(names(plan.prune), {"feb"})

    def test_zero_counts_prune_all_without_floor(self) -> None:
        arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC), 5)]
        plan = plan_retention(arts, RetentionPolicy(min_keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_latest_floor_with_zero_counts(self) -> None:
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(len(plan.prune), 3)

    def test_pinned_override(self) -> None:
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art("old", base, 100, pinned=True)] + [
            art(f"n{i}", base + timedelta(days=i + 1), 10) for i in range(3)
        ]
        plan = plan_retention(arts, RetentionPolicy(min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertEqual(plan.reclaimed_bytes, 30)
        self.assertEqual(plan.kept_bytes, 100)

    def test_byte_reclamation(self) -> None:
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art("a", base, 1),
            art("b", base + timedelta(days=1), 20),
            art("c", base + timedelta(days=2), 300),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_keep_latest=0))
        self.assertEqual(names(plan.keep), {"c"})
        self.assertEqual(plan.reclaimed_bytes, 21)

    def test_verify_plan_detects_violation(self) -> None:
        a = art("p", datetime(2024, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(a,)))

    def test_duplicate_names_rejected(self) -> None:
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", t), art("a", t)], RetentionPolicy())

    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


if __name__ == "__main__":
    unittest.main()
