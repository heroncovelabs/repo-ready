import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_028 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 13, 12, 0, tzinfo=UTC)


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


class ClassificationTests(unittest.TestCase):
    def test_daily_keeps_newest_per_day(self):
        arts = [
            art("d1-a", datetime(2024, 3, 10, 1, tzinfo=UTC)),
            art("d1-b", datetime(2024, 3, 10, 22, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 11, 9, tzinfo=UTC)),
            art("d3", datetime(2024, 3, 12, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"d2", "d3"})
        self.assertEqual(set(plan.prune), {"d1-a", "d1-b"})

    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("h1", datetime(2024, 3, 13, 10, 5, tzinfo=UTC)),
            art("h2", datetime(2024, 3, 13, 10, 55, tzinfo=UTC)),
            art("h3", datetime(2024, 3, 13, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=5, min_latest=0))
        self.assertEqual(set(plan.keep), {"h2", "h3"})
        self.assertEqual(plan.prune, ("h1",))
        self.assertEqual(plan.reasons["h2"], "hourly")

    def test_weekly_uses_iso_weeks_monday_start(self):
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 is Monday (week 11).
        arts = [
            art("sun", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(plan.keep, ("mon",))
        self.assertEqual(plan.prune, ("sun",))

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("jan", datetime(2024, 1, 31, 23, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 1, 0, tzinfo=UTC)),
            art("feb-late", datetime(2024, 2, 29, 23, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"jan", "feb-late"})
        self.assertEqual(plan.prune, ("feb",))

    def test_count_limits_number_of_buckets(self):
        arts = [art(f"d{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
        self.assertEqual(set(plan.keep), {"d0", "d1", "d2"})
        self.assertEqual(set(plan.prune), {"d3", "d4"})

    def test_union_of_granularities(self):
        arts = [art(f"d{i}", BASE - timedelta(days=i)) for i in range(40)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, monthly=2, min_latest=0))
        self.assertIn("d0", plan.keep)
        self.assertIn("d1", plan.keep)
        # Newest February artifact is kept as the monthly representative.
        feb_newest = max(a.created_at for a in arts if a.created_at.month == 2)
        feb_name = next(a.name for a in arts if a.created_at == feb_newest)
        self.assertIn(feb_name, plan.keep)
        self.assertEqual(plan.reasons[feb_name], "monthly")

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan, RetentionPlan(keep=(), prune=(), reclaimed_bytes=0))


class TimezoneTests(unittest.TestCase):
    def test_offset_timestamp_bucketed_by_utc_date(self):
        # 2024-01-01 00:30 at +01:00 is 2023-12-31 23:30 UTC.
        plus_one = timezone(timedelta(hours=1))
        arts = [
            art("local-jan1", datetime(2024, 1, 1, 0, 30, tzinfo=plus_one)),
            art("utc-dec31", datetime(2023, 12, 31, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        # Both fall on UTC 2023-12-31; the newer (23:30 UTC) wins.
        self.assertEqual(plan.keep, ("local-jan1",))
        self.assertEqual(plan.prune, ("utc-dec31",))

    def test_negative_offset_bucket(self):
        minus_five = timezone(timedelta(hours=-5))
        # 2024-03-10 22:00 at -05:00 is 2024-03-11 03:00 UTC.
        arts = [
            art("a", datetime(2024, 3, 10, 22, tzinfo=minus_five)),
            art("b", datetime(2024, 3, 11, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(plan.keep, ("a",))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 3, 13, 12))

    def test_same_instant_different_offsets_are_equal_time(self):
        plus_two = timezone(timedelta(hours=2))
        a = datetime(2024, 3, 13, 14, tzinfo=plus_two)  # 12:00 UTC
        self.assertEqual(a.astimezone(UTC), BASE)


class BucketBoundaryTests(unittest.TestCase):
    def test_midnight_utc_starts_new_day(self):
        arts = [
            art("before", datetime(2024, 3, 12, 23, 59, 59, tzinfo=UTC)),
            art("at", datetime(2024, 3, 13, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"before", "at"})

    def test_hour_boundary(self):
        arts = [
            art("h9:59", datetime(2024, 3, 13, 9, 59, 59, tzinfo=UTC)),
            art("h10:00", datetime(2024, 3, 13, 10, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"h9:59", "h10:00"})
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan.keep, ("h10:00",))

    def test_year_boundary_weekly(self):
        # 2024-12-30 (Monday) starts ISO week 2025-W01 while 2024-12-29 is in 2024-W52.
        arts = [
            art("w52", datetime(2024, 12, 29, 12, tzinfo=UTC)),
            art("w01", datetime(2024, 12, 30, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"w52", "w01"})

    def test_month_boundary_monthly(self):
        arts = [
            art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"dec", "jan"})


class PinAndFloorTests(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("old-pinned", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertIn("old-pinned", plan.keep)
        self.assertEqual(plan.reasons["old-pinned"], "pinned")
        self.assertEqual(plan.prune, ("old",))

    def test_pinned_not_counted_against_bucket_limit_to_be_pruned(self):
        arts = [
            art("p", BASE - timedelta(days=5), pinned=True),
            art("d0", BASE),
            art("d1", BASE - timedelta(days=1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertIn("p", plan.keep)
        self.assertEqual(set(plan.prune), {"d1"})

    def test_latest_floor_kept_with_zero_counts(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(set(plan.keep), {"a0", "a1", "a2"})
        self.assertEqual(set(plan.prune), {"a3", "a4"})
        self.assertEqual(plan.reasons["a0"], "latest-floor")

    def test_floor_larger_than_population(self):
        arts = [art("only", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.keep, ("only",))
        self.assertEqual(plan.prune, ())

    def test_default_policy_keeps_newest_only(self):
        arts = [art("n", BASE), art("o", BASE - timedelta(days=1))]
        plan = plan_retention(arts)
        self.assertEqual(plan.keep, ("n",))
        self.assertEqual(plan.prune, ("o",))

    def test_zero_floor_with_zero_counts_prunes_everything_unpinned(self):
        arts = [art("x", BASE), art("y", BASE - timedelta(days=1), pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ("y",))
        self.assertEqual(plan.prune, ("x",))

    def test_pinned_never_in_prune_even_with_many_artifacts(self):
        arts = [
            art(f"a{i}", BASE - timedelta(hours=i), pinned=(i % 3 == 0)) for i in range(50)
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        pinned_names = {a.name for a in arts if a.pinned}
        self.assertTrue(pinned_names.isdisjoint(plan.prune))
        self.assertTrue(pinned_names.issubset(plan.keep))


class ReclaimTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self):
        arts = [
            art("keep", BASE, size=1000),
            art("p1", BASE - timedelta(days=1), size=250),
            art("p2", BASE - timedelta(days=2), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_pinned_bytes_not_reclaimed(self):
        arts = [
            art("keep", BASE, size=10),
            art("pinned", BASE - timedelta(days=9), size=5000, pinned=True),
            art("prune", BASE - timedelta(days=8), size=7),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 7)

    def test_zero_reclaim_when_nothing_pruned(self):
        arts = [art("a", BASE, size=99)]
        self.assertEqual(plan_retention(arts).reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", BASE, size=-1)


class ValidationTests(unittest.TestCase):
    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", BASE), art("x", BASE - timedelta(days=1))])

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_keep_and_prune_partition_inputs(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i * 3), size=i + 1) for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, weekly=2, monthly=1, min_latest=2))
        self.assertEqual(set(plan.keep) | set(plan.prune), {a.name for a in arts})
        self.assertTrue(set(plan.keep).isdisjoint(plan.prune))
        self.assertEqual(
            plan.reclaimed_bytes,
            sum(a.size_bytes for a in arts if a.name in plan.prune),
        )


if __name__ == "__main__":
    unittest.main()
