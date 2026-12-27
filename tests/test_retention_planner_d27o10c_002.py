import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_002 import (
    Artifact,
    RetentionError,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


class TestTimezoneHandling(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(RetentionError):
            art("a", datetime(2024, 1, 1, 12, 0))

    def test_utc_aware_timestamp_accepted(self):
        a = art("a", datetime(2024, 1, 1, 12, 0, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_non_utc_offset_bucketed_by_utc_day(self):
        # 01:30 on Jan 2 at +02:00 is 23:30 UTC on Jan 1.
        plus2 = timezone(timedelta(hours=2))
        late_jan1 = art("late", datetime(2024, 1, 1, 23, 0, tzinfo=UTC))
        shifted = art("shifted", datetime(2024, 1, 2, 1, 30, tzinfo=plus2))
        plan = plan_retention([late_jan1, shifted], RetentionPolicy(daily=1, min_latest=0))
        # Same UTC day: only the newest (shifted, 23:30 UTC) survives the daily bucket.
        self.assertEqual(plan.keep, ("shifted",))
        self.assertEqual(plan.prune, ("late",))

    def test_ordering_uses_absolute_time_not_wall_clock(self):
        # 12:00 at -05:00 is 17:00 UTC, which is later than 16:00 UTC.
        minus5 = timezone(timedelta(hours=-5))
        earlier_utc = art("earlier", datetime(2024, 3, 1, 16, 0, tzinfo=UTC))
        later_local = art("later", datetime(2024, 3, 1, 12, 0, tzinfo=minus5))
        plan = plan_retention([earlier_utc, later_local], RetentionPolicy(min_latest=1))
        self.assertEqual(plan.keep, ("later",))


class TestBucketClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2024, 5, 10, 8, 0, tzinfo=UTC)
        arts = [
            art("h8a", base),
            art("h8b", base + timedelta(minutes=30)),
            art("h7", base - timedelta(hours=1)),
            art("h6", base - timedelta(hours=2)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep, ("h7", "h8b"))
        self.assertEqual(plan.prune, ("h6", "h8a"))

    def test_hour_boundary_splits_buckets(self):
        arts = [
            art("h9:00", datetime(2024, 5, 10, 9, 0, tzinfo=UTC)),
            art("h9:59", datetime(2024, 5, 10, 9, 59, 59, tzinfo=UTC)),
            art("h10:00", datetime(2024, 5, 10, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep, ("h10:00", "h9:59"))
        self.assertEqual(plan.prune, ("h9:00",))

    def test_daily_boundary_at_utc_midnight(self):
        arts = [
            art("d1-2359", datetime(2024, 5, 10, 23, 59, 59, tzinfo=UTC)),
            art("d2-0000", datetime(2024, 5, 11, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep, ("d1-2359", "d2-0000"))
        self.assertEqual(plan.prune, ())

    def test_weekly_uses_iso_weeks(self):
        # 2024-12-29 (Sunday) and 2024-12-30 (Monday) are in different ISO weeks.
        arts = [
            art("sun", datetime(2024, 12, 29, 12, tzinfo=UTC)),
            art("mon", datetime(2024, 12, 30, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(plan.keep, ("mon", "sun"))

    def test_weekly_keeps_one_per_week(self):
        arts = [
            art("w1-mon", datetime(2024, 6, 3, 1, tzinfo=UTC)),
            art("w1-fri", datetime(2024, 6, 7, 1, tzinfo=UTC)),
            art("w2-mon", datetime(2024, 6, 10, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(plan.keep, ("w2-mon",))
        self.assertEqual(plan.prune, ("w1-fri", "w1-mon"))

    def test_monthly_boundary_and_year_rollover(self):
        arts = [
            art("dec", datetime(2023, 12, 31, 23, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, tzinfo=UTC)),
            art("jan-late", datetime(2024, 1, 31, 23, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.keep, ("dec", "jan-late"))
        self.assertEqual(plan.prune, ("jan",))

    def test_combined_gfs_union(self):
        now = datetime(2024, 6, 30, 12, tzinfo=UTC)
        arts = [art(f"a{i}", now - timedelta(days=i)) for i in range(0, 120, 1)]
        policy = RetentionPolicy(hourly=0, daily=3, weekly=2, monthly=2, min_latest=1)
        plan = plan_retention(arts, policy)
        self.assertIn("a0", plan.keep)
        self.assertIn("a1", plan.keep)
        self.assertIn("a2", plan.keep)
        self.assertNotIn("a3", plan.keep)
        verify_plan(arts, plan)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_invalid_policy_rejected(self):
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(RetentionError):
            RetentionPolicy(min_latest=True)

    def test_duplicate_names_rejected(self):
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([art("x", t), art("x", t)])


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        t = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art("old-pinned", t - timedelta(days=400), pinned=True),
            art("new", t, size=5),
            art("mid", t - timedelta(days=10), size=7),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertIn("old-pinned", plan.keep)
        self.assertNotIn("old-pinned", plan.prune)
        self.assertIn("old-pinned", plan.protected)
        self.assertEqual(plan.prune, ("mid", "new"))

    def test_latest_n_floor_with_zero_counts(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"v{i}", base + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(plan.keep, ("v3", "v4"))
        self.assertEqual(plan.protected, ("v3", "v4"))
        self.assertEqual(plan.prune, ("v0", "v1", "v2"))

    def test_default_floor_keeps_latest_even_with_zero_counts(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art("old", base), art("latest", base + timedelta(days=1))]
        plan = plan_retention(arts)
        self.assertEqual(plan.keep, ("latest",))
        self.assertEqual(plan.prune, ("old",))

    def test_floor_larger_than_input(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art("only", base)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.keep, ("only",))
        self.assertEqual(plan.prune, ())

    def test_pinned_not_pruned_even_when_bucket_counts_would_drop_it(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art("pin", base, pinned=True),
            art("newer", base + timedelta(hours=1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertIn("pin", plan.keep)
        self.assertEqual(plan.prune, ())

    def test_verify_plan_detects_pinned_pruned(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art("pin", base, pinned=True), art("other", base + timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        tampered = dataclasses.replace(
            plan,
            keep=("other",),
            prune=("pin",),
            reclaimed_bytes=10,
        )
        with self.assertRaises(RetentionError):
            verify_plan(arts, tampered)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art("a", base, size=100),
            art("b", base + timedelta(days=1), size=250),
            art("c", base + timedelta(days=2), size=1000),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.prune, ("a", "b"))
        self.assertEqual(plan.reclaimed_bytes, 350)
        verify_plan(arts, plan)

    def test_pinned_bytes_not_reclaimed(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art("pinned", base, size=5000, pinned=True),
            art("old", base + timedelta(days=1), size=40),
            art("new", base + timedelta(days=2), size=1),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 40)

    def test_zero_size_artifacts(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art("z", base, size=0), art("n", base + timedelta(days=1), size=9)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.prune, ("z",))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(RetentionError):
            art("bad", datetime(2024, 1, 1, tzinfo=UTC), size=-1)

    def test_verify_plan_detects_wrong_byte_count(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art("a", base, size=100), art("b", base + timedelta(days=1), size=1)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        wrong = dataclasses.replace(plan, reclaimed_bytes=1)
        with self.assertRaises(RetentionError):
            verify_plan(arts, wrong)


if __name__ == "__main__":
    unittest.main()
