import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_141 import (
    Artifact,
    RetentionPlanError,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=10):
    return Artifact(name=name, created_at=when, size_bytes=size)


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
            art("b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC)),
            art("c", datetime(2024, 3, 15, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep, ("b", "c"))
        self.assertEqual(plan.prune, ("a",))

    def test_hour_boundary_is_utc_hour(self):
        # 10:59:59 and 11:00:00 fall in different hour buckets.
        arts = [
            art("early", datetime(2024, 3, 15, 10, 59, 59, tzinfo=UTC)),
            art("late", datetime(2024, 3, 15, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep, ("early", "late"))

    def test_daily_boundary_at_utc_midnight(self):
        arts = [
            art("day1_late", datetime(2024, 3, 15, 23, 59, 59, tzinfo=UTC)),
            art("day2_early", datetime(2024, 3, 16, 0, 0, 0, tzinfo=UTC)),
            art("day2_late", datetime(2024, 3, 16, 18, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep, ("day1_late", "day2_late"))
        self.assertEqual(plan.prune, ("day2_early",))

    def test_weekly_uses_iso_week_boundary(self):
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 is Monday (week 11).
        arts = [
            art("sun", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 11, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(plan.keep, ("mon", "sun"))
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(plan.keep, ("mon",))

    def test_monthly_boundary_and_year_rollover(self):
        arts = [
            art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
            art("jan_late", datetime(2024, 1, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.keep, ("dec", "jan_late"))
        self.assertEqual(plan.prune, ("jan",))

    def test_tiers_union(self):
        arts = [art(f"d{i}", BASE - timedelta(days=i)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, weekly=2, min_latest=0))
        # daily: d0,d1,d2; weekly: d0 (ISO week 11) and d5 (newest of week 10,
        # Sunday 2024-03-10)
        self.assertEqual(plan.keep, ("d0", "d1", "d2", "d5"))
        self.assertEqual(plan.reasons["d5"], frozenset({"weekly"}))
        self.assertEqual(plan.reasons["d0"], frozenset({"daily", "weekly"}))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(RetentionPlanError):
            Artifact("x", datetime(2024, 1, 1))

    def test_mixed_offset_compared_in_utc(self):
        # 2024-03-15 23:30 at UTC-5 is 2024-03-16 04:30 UTC, the same UTC day
        # as 2024-03-16 01:00 UTC, even though the local dates differ.
        est = timezone(timedelta(hours=-5))
        arts = [
            art("est", datetime(2024, 3, 15, 23, 30, tzinfo=est)),
            art("utc", datetime(2024, 3, 16, 1, 0, tzinfo=UTC)),
            art("prev", datetime(2024, 3, 15, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep, ("est", "prev"))
        self.assertEqual(plan.prune, ("utc",))


class TestSafetyAndPins(unittest.TestCase):
    def test_zero_counts_keep_only_latest_floor(self):
        arts = [art(f"a{i}", BASE + timedelta(hours=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep, ("a3",))
        self.assertEqual(plan.prune, ("a0", "a1", "a2"))

    def test_min_latest_floor_overrides_zero_counts(self):
        arts = [art(f"a{i}", BASE + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(plan.keep, ("a2", "a3", "a4"))
        self.assertEqual(plan.reasons["a4"], frozenset({"latest"}))

    def test_min_latest_zero_allows_empty_keep(self):
        arts = [art("only", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ("only",))

    def test_pin_overrides_zero_counts_and_floor(self):
        arts = [art(f"a{i}", BASE + timedelta(hours=i), size=5) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0), pins={"a0"})
        self.assertEqual(plan.keep, ("a0",))
        self.assertEqual(plan.reasons["a0"], frozenset({"pin"}))
        self.assertNotIn("a0", plan.prune)

    def test_pin_of_unknown_name_is_ignored(self):
        arts = [art("a", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0), pins={"ghost"})
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ("a",))

    def test_verify_rejects_pruned_pin(self):
        arts = [art("a", BASE), art("b", BASE + timedelta(hours=1))]
        policy = RetentionPolicy(min_latest=1)
        plan = plan_retention(arts, policy)
        tampered = plan.__class__(
            keep=("b",), prune=("a",), reclaimed_bytes=10, reasons={}
        )
        with self.assertRaises(RetentionPlanError):
            verify_plan(tampered, arts, policy, pins={"a"})

    def test_verify_rejects_pruned_latest_floor(self):
        arts = [art("a", BASE), art("b", BASE + timedelta(hours=1))]
        policy = RetentionPolicy(min_latest=1)
        tampered = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(tampered.prune, ("a", "b"))
        with self.assertRaises(RetentionPlanError):
            verify_plan(tampered, arts, policy)

    def test_verify_accepts_valid_plan(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i), size=7) for i in range(6)]
        policy = RetentionPolicy(daily=2, min_latest=1)
        plan = plan_retention(arts, policy, pins={"a5"})
        self.assertEqual(verify_plan(plan, arts, policy, pins={"a5"}), 7 * 3)

    def test_verify_rejects_incomplete_coverage(self):
        arts = [art("a", BASE), art("b", BASE + timedelta(hours=1))]
        policy = RetentionPolicy(min_latest=1)
        plan = plan_retention(arts, policy)
        partial = plan.__class__(keep=("b",), prune=(), reclaimed_bytes=0, reasons={})
        with self.assertRaises(RetentionPlanError):
            verify_plan(partial, arts, policy)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("a", BASE, size=100),
            art("b", BASE + timedelta(hours=1), size=250),
            art("c", BASE + timedelta(hours=2), size=1000),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.keep, ("c",))
        self.assertEqual(plan.reclaimed_bytes, 350)

    def test_nothing_pruned_reclaims_zero(self):
        arts = [art("a", BASE, size=100)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_negative_size_rejected(self):
        with self.assertRaises(RetentionPlanError):
            art("a", BASE, size=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(RetentionPlanError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())

    def test_negative_policy_count_rejected(self):
        with self.assertRaises(RetentionPlanError):
            RetentionPolicy(daily=-1)


if __name__ == "__main__":
    unittest.main()
