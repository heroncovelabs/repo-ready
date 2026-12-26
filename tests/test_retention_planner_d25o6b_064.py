import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_064 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    bucket_keys,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


class TestTimezoneHandling(unittest.TestCase):
    def test_aware_non_utc_timestamp_is_normalised_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        a = art("a", datetime(2024, 3, 10, 9, 30, tzinfo=plus_two))
        self.assertEqual(a.created_at, datetime(2024, 3, 10, 7, 30, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_offset_timestamp_buckets_by_utc_day(self):
        # 00:30 at UTC-5 on Mar 11 is 05:30 UTC on Mar 11; 22:30 UTC-5 on Mar 10 is Mar 11 03:30 UTC.
        minus_five = timezone(timedelta(hours=-5))
        keys = bucket_keys(datetime(2024, 3, 10, 22, 30, tzinfo=minus_five))
        self.assertEqual(keys["daily"], (2024, 3, 11))
        self.assertEqual(keys["hourly"], (2024, 3, 11, 3))

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            Artifact(name="naive", created_at=datetime(2024, 1, 1))
        with self.assertRaises(ValueError):
            bucket_keys(datetime(2024, 1, 1))

    def test_same_instant_in_different_zones_is_one_bucket(self):
        plus_nine = timezone(timedelta(hours=9))
        p = [
            art("utc", datetime(2024, 6, 1, 12, 0, tzinfo=UTC)),
            art("jst", datetime(2024, 6, 1, 21, 0, tzinfo=plus_nine)),
        ]
        plan = plan_retention(p, RetentionPolicy(hourly=1, min_latest=0))
        # Same UTC hour: one hourly representative is kept, one is pruned.
        self.assertEqual(len(plan.keep), 1)
        self.assertEqual(len(plan.prune), 1)


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self):
        self.assertNotEqual(
            bucket_keys(datetime(2024, 1, 1, 10, 59, 59, tzinfo=UTC))["hourly"],
            bucket_keys(datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC))["hourly"],
        )

    def test_day_boundary(self):
        self.assertNotEqual(
            bucket_keys(datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC))["daily"],
            bucket_keys(datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC))["daily"],
        )

    def test_iso_week_boundary_sunday_to_monday(self):
        # 2024-01-07 is a Sunday, 2024-01-08 a Monday (new ISO week 2).
        sun = bucket_keys(datetime(2024, 1, 7, 23, 0, tzinfo=UTC))["weekly"]
        mon = bucket_keys(datetime(2024, 1, 8, 0, 0, tzinfo=UTC))["weekly"]
        self.assertNotEqual(sun, mon)

    def test_iso_week_year_boundary(self):
        # 2025-12-29 belongs to ISO week 1 of 2026.
        self.assertEqual(bucket_keys(datetime(2025, 12, 29, tzinfo=UTC))["weekly"], (2026, 1))

    def test_month_boundary(self):
        self.assertNotEqual(
            bucket_keys(datetime(2024, 2, 29, 23, tzinfo=UTC))["monthly"],
            bucket_keys(datetime(2024, 3, 1, 0, tzinfo=UTC))["monthly"],
        )

    def test_daily_count_keeps_newest_per_day(self):
        arts = [
            art("d1-late", datetime(2024, 1, 1, 23, tzinfo=UTC)),
            art("d1-early", datetime(2024, 1, 1, 1, tzinfo=UTC)),
            art("d2", datetime(2024, 1, 2, 5, tzinfo=UTC)),
            art("d3", datetime(2024, 1, 3, 5, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"d3", "d2"})
        self.assertEqual(set(plan.prune), {"d1-late", "d1-early"})

    def test_daily_count_two_keeps_both_days_newest_artifact(self):
        arts = [
            art("a", datetime(2024, 1, 1, 1, tzinfo=UTC)),
            art("b", datetime(2024, 1, 1, 23, tzinfo=UTC)),
            art("c", datetime(2024, 1, 2, 5, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep, ("c", "b"))
        self.assertEqual(plan.prune, ("a",))

    def test_monthly_and_weekly_counts(self):
        arts = [
            art("jan", datetime(2024, 1, 15, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 15, tzinfo=UTC)),
            art("mar", datetime(2024, 3, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.keep, ("mar", "feb"))
        self.assertEqual(plan.prune, ("jan",))

    def test_weekly_count(self):
        arts = [
            art("w1", datetime(2024, 1, 3, tzinfo=UTC)),
            art("w2", datetime(2024, 1, 10, tzinfo=UTC)),
            art("w2b", datetime(2024, 1, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(plan.keep, ("w2",))
        self.assertEqual(set(plan.prune), {"w1", "w2b"})

    def test_hourly_count(self):
        arts = [
            art("h1", datetime(2024, 1, 1, 9, 0, tzinfo=UTC)),
            art("h2", datetime(2024, 1, 1, 10, 5, tzinfo=UTC)),
            art("h3", datetime(2024, 1, 1, 10, 50, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep, ("h3", "h1"))
        self.assertEqual(plan.prune, ("h2",))


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_old_artifact_survives_zero_counts(self):
        arts = [
            art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), size=100, pinned=True),
            art("new", datetime(2024, 1, 1, tzinfo=UTC), size=50),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertIn("old-pinned", plan.keep)
        self.assertEqual(plan.prune, ("new",))
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_latest_n_floor_survives_zero_counts(self):
        arts = [art(f"a{i}", datetime(2024, 1, i + 1, tzinfo=UTC), size=10) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(plan.keep, ("a4", "a3", "a2"))
        self.assertEqual(plan.prune, ("a1", "a0"))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_floor_keeps_newest_when_counts_zero(self):
        arts = [art("x", datetime(2020, 1, 1, tzinfo=UTC)), art("y", datetime(2021, 1, 1, tzinfo=UTC))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep, ("y",))

    def test_floor_larger_than_inventory(self):
        arts = [art("only", datetime(2024, 1, 1, tzinfo=UTC), size=7)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.keep, ("only",))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_pinned_plus_bucket_reasons_combined(self):
        arts = [
            art("p", datetime(2024, 1, 1, tzinfo=UTC), pinned=True),
            art("q", datetime(2024, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(plan.reasons["q"], ("daily",))
        self.assertEqual(plan.reasons["p"], ("pinned",))
        self.assertEqual(set(plan.keep), {"p", "q"})

    def test_pinned_never_in_prune_under_aggressive_policy(self):
        arts = [
            art(f"p{i}", datetime(2024, 1, 1 + i, tzinfo=UTC), size=1, pinned=(i % 2 == 0))
            for i in range(6)
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=0))
        for name in plan.prune:
            self.assertNotIn(name, {"p0", "p2", "p4"})
        self.assertEqual(set(plan.keep), {"p0", "p2", "p4"})


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("a", datetime(2024, 1, 1, tzinfo=UTC), size=1000),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), size=250),
            art("c", datetime(2024, 1, 3, tzinfo=UTC), size=5),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.keep, ("c",))
        self.assertEqual(plan.reclaimed_bytes, 1250)

    def test_nothing_pruned_reclaims_zero(self):
        arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC), size=999)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", datetime(2024, 1, 1, tzinfo=UTC), size=-1)

    def test_empty_inventory(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan, RetentionPlan(keep=(), prune=(), reclaimed_bytes=0, reasons={}))


class TestSafetyVerification(unittest.TestCase):
    def test_verify_rejects_pinned_in_prune(self):
        arts = [
            art("p", datetime(2024, 1, 1, tzinfo=UTC), size=3, pinned=True),
            art("n", datetime(2024, 1, 2, tzinfo=UTC), size=4),
        ]
        bad = RetentionPlan(keep=("n",), prune=("p",), reclaimed_bytes=3)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, arts)

    def test_verify_rejects_wrong_reclaimed_bytes(self):
        arts = [
            art("p", datetime(2024, 1, 1, tzinfo=UTC), size=3),
            art("n", datetime(2024, 1, 2, tzinfo=UTC), size=4),
        ]
        bad = RetentionPlan(keep=("n",), prune=("p",), reclaimed_bytes=0)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, arts)

    def test_verify_rejects_non_partition(self):
        arts = [art("p", datetime(2024, 1, 1, tzinfo=UTC)), art("n", datetime(2024, 1, 2, tzinfo=UTC))]
        bad = RetentionPlan(keep=("n",), prune=(), reclaimed_bytes=0)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, arts)

    def test_verify_accepts_planner_output(self):
        arts = [art(f"a{i}", datetime(2024, 1, 1 + i, tzinfo=UTC), size=i) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=1))
        verify_plan(plan, arts)

    def test_duplicate_names_rejected(self):
        arts = [art("dup", datetime(2024, 1, 1, tzinfo=UTC)), art("dup", datetime(2024, 1, 2, tzinfo=UTC))]
        with self.assertRaises(ValueError):
            plan_retention(arts, RetentionPolicy())

    def test_negative_policy_count_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


if __name__ == "__main__":
    unittest.main()
