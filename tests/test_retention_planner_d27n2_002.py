import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_002 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, ts, size=0, pinned=False):
    return Artifact(name=name, timestamp=ts, size_bytes=size, pinned=pinned)


def names(arts):
    return {a.name for a in arts}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour_bucket(self):
        arts = [
            art("h12a", datetime(2024, 3, 15, 12, 5, tzinfo=UTC)),
            art("h12b", datetime(2024, 3, 15, 12, 40, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 15, 11, 10, tzinfo=UTC)),
            art("h10", datetime(2024, 3, 15, 10, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h12b", "h11"})
        self.assertEqual(names(plan.prune), {"h12a", "h10"})

    def test_daily_keeps_newest_per_utc_day(self):
        arts = [
            art("d15", datetime(2024, 3, 15, 1, tzinfo=UTC)),
            art("d15late", datetime(2024, 3, 15, 23, tzinfo=UTC)),
            art("d14", datetime(2024, 3, 14, 9, tzinfo=UTC)),
            art("d13", datetime(2024, 3, 13, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d15late", "d14"})
        self.assertEqual(names(plan.prune), {"d15", "d13"})

    def test_weekly_uses_iso_weeks(self):
        # 2024-03-10 (Sunday) belongs to ISO week 10 of 2024; 2024-03-11 starts week 11.
        arts = [
            art("w11", datetime(2024, 3, 11, 0, 30, tzinfo=UTC)),
            art("w10late", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
            art("w10early", datetime(2024, 3, 4, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"w11", "w10late"})
        self.assertEqual(names(plan.prune), {"w10early"})

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("mar", datetime(2024, 3, 2, tzinfo=UTC)),
            art("feb-late", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("feb-early", datetime(2024, 2, 1, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 31, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb-late"})
        self.assertEqual(names(plan.prune), {"feb-early", "jan"})

    def test_gfs_buckets_union(self):
        # Hourly, daily, weekly and monthly sets are unioned.
        arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(0, 48)]
        plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=2, min_latest=0))
        # Hourly keeps a0,a1,a2; daily keeps a0 (Mar 15) and a13 (Mar 14).
        self.assertIn("a0", names(plan.keep))
        self.assertIn("a1", names(plan.keep))
        self.assertIn("a2", names(plan.keep))
        self.assertIn("a13", names(plan.keep))
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2", "a13"})

    def test_zero_counts_with_default_floor_keep_only_latest(self):
        arts = [art("old", BASE - timedelta(days=3)), art("new", BASE)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})
        self.assertEqual(names(plan.prune), {"old"})

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_counts_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", BASE), art("x", BASE)], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_non_utc_offset_is_bucketed_in_utc(self):
        plus2 = timezone(timedelta(hours=2))
        # 2024-03-15 01:30 at +02:00 is 2024-03-14 23:30 UTC -> belongs to UTC day 14.
        local = art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus2))
        utc_day15 = art("utc15", datetime(2024, 3, 15, 0, 10, tzinfo=UTC))
        plan = plan_retention([local, utc_day15], RetentionPolicy(daily=2, min_latest=0))
        # Newest first is utc15 (00:10 UTC on 15th) then local (23:30 UTC on 14th).
        self.assertEqual(names(plan.keep), {"utc15", "local"})

    def test_offset_bucket_boundary_uses_utc_day(self):
        minus5 = timezone(timedelta(hours=-5))
        # 2024-03-15 20:00 at -05:00 is 2024-03-16 01:00 UTC -> UTC day 16.
        a = art("a", datetime(2024, 3, 15, 20, 0, tzinfo=minus5))
        b = art("b", datetime(2024, 3, 15, 22, 0, tzinfo=UTC))  # UTC day 15
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        plan1 = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan1.keep), {"a"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            Artifact(name="naive", timestamp=datetime(2024, 3, 15, 12, 0))


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_separates_buckets(self):
        arts = [
            art("end", datetime(2024, 3, 15, 12, 59, 59, 999999, tzinfo=UTC)),
            art("start", datetime(2024, 3, 15, 13, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"end", "start"})

    def test_day_boundary_separates_buckets(self):
        arts = [
            art("before", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2024, 3, 15, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"after"})

    def test_iso_week_boundary_year_crossing(self):
        # 2025-01-01 is a Wednesday, ISO week 1 of 2025.
        # 2024-12-31 is a Tuesday, ISO week 1 of 2025 as well.
        # 2024-12-29 (Sunday) is ISO week 52 of 2024.
        arts = [
            art("jan1", datetime(2025, 1, 1, tzinfo=UTC)),
            art("dec31", datetime(2024, 12, 31, tzinfo=UTC)),
            art("dec29", datetime(2024, 12, 29, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan1"})
        plan2 = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan2.keep), {"jan1", "dec29"})

    def test_month_boundary_year_crossing(self):
        arts = [
            art("jan", datetime(2025, 1, 1, tzinfo=UTC)),
            art("dec", datetime(2024, 12, 31, 23, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan", "dec"})


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_artifact_kept_with_zero_counts(self):
        arts = [
            art("pinned-old", BASE - timedelta(days=400), pinned=True),
            art("new", BASE),
            art("old", BASE - timedelta(days=400)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertIn("pinned-old", names(plan.keep))
        self.assertNotIn("pinned-old", names(plan.prune))
        self.assertEqual(names(plan.keep), {"pinned-old"})
        self.assertEqual(names(plan.prune), {"old", "new"})

    def test_pinned_does_not_consume_bucket_slots(self):
        # p is pinned and older in the same hour bucket as q; q still takes the
        # bucket's newest slot, and p is kept by its pin.
        arts = [
            art("p", datetime(2024, 3, 15, 12, 0, tzinfo=UTC), pinned=True),
            art("q", datetime(2024, 3, 15, 12, 30, tzinfo=UTC)),
            art("r", datetime(2024, 3, 15, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"p", "q"})
        self.assertEqual(names(plan.prune), {"r"})

    def test_min_latest_floor_with_zero_counts(self):
        arts = [art(f"n{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), {"n0", "n1", "n2"})
        self.assertEqual(names(plan.prune), {"n3", "n4"})

    def test_min_latest_floor_with_hourly_items(self):
        arts = [art(f"n{i}", BASE - timedelta(hours=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2, hourly=0, daily=0))
        self.assertEqual(names(plan.keep), {"n0", "n1"})

    def test_protected_names_reported(self):
        arts = [
            art("p", BASE - timedelta(days=9), pinned=True),
            art("latest", BASE),
            art("gone", BASE - timedelta(days=8)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.protected_names, frozenset({"p", "latest"}))

    def test_protected_never_pruned_under_any_policy(self):
        arts = [
            art(f"a{i}", BASE - timedelta(hours=7 * i), pinned=(i % 3 == 0))
            for i in range(30)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=5, daily=5, weekly=2, monthly=1, min_latest=2),
            RetentionPolicy(min_latest=0),
        ):
            plan = plan_retention(arts, policy)
            pruned = names(plan.prune)
            for a in arts:
                if a.pinned:
                    self.assertNotIn(a.name, pruned)
            self.assertFalse(pruned & plan.protected_names)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("keep", BASE, size=1000),
            art("prune1", BASE - timedelta(days=2), size=250),
            art("prune2", BASE - timedelta(days=3), size=750),
            art("pinned", BASE - timedelta(days=9), size=5000, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 250 + 750)
        self.assertEqual(sum(a.size_bytes for a in plan.keep), 1000 + 5000)

    def test_reclaimed_zero_when_nothing_pruned(self):
        arts = [art("only", BASE, size=42)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", BASE, size=-1)

    def test_keep_and_prune_partition_inputs(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i), size=i + 1) for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(hourly=4, daily=2, min_latest=1))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(arts))
        self.assertFalse(names(plan.keep) & names(plan.prune))
        self.assertEqual(plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune))


if __name__ == "__main__":
    unittest.main()
