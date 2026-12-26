from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_079 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=0, pinned=False):
    return Artifact(name=name, timestamp=ts, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


class TimezoneTests(unittest.TestCase):
    def test_aware_non_utc_timestamp_normalised_to_utc(self):
        tz = timezone(timedelta(hours=5, minutes=30))
        a = art("a", datetime(2024, 1, 1, 5, 30, tzinfo=tz))
        self.assertEqual(a.timestamp, datetime(2024, 1, 1, 0, 0, tzinfo=UTC))
        self.assertEqual(a.timestamp.utcoffset(), timedelta(0))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 1, 1))

    def test_bucket_uses_utc_day_not_local_day(self):
        # 22:30 UTC on Jan 1 is Jan 2 00:30 in UTC+2; buckets must use UTC dates.
        plus2 = timezone(timedelta(hours=2))
        early = art("early", datetime(2024, 1, 1, 1, 0, tzinfo=UTC))
        late = art("late", datetime(2024, 1, 1, 23, 30, tzinfo=UTC))
        local_next_day = art("local", datetime(2024, 1, 2, 0, 30, tzinfo=plus2))
        plan = plan_retention(
            [early, late, local_next_day], RetentionPolicy(daily=1, min_latest=0)
        )
        # All three share UTC date Jan 1, so only the newest (23:30 UTC) is kept.
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early", "local"})


class BucketBoundaryTests(unittest.TestCase):
    def test_hourly_boundary_keeps_newest_per_hour(self):
        base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
        items = [
            art("h12-00", base),
            art("h12-59", base + timedelta(minutes=59)),
            art("h13-00", base + timedelta(hours=1)),
            art("h11-30", base - timedelta(minutes=30)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        # Two most recent hours: 13 and 12. Newest of 12 is 12:59.
        self.assertEqual(names(plan.keep), {"h13-00", "h12-59"})
        self.assertEqual(names(plan.prune), {"h12-00", "h11-30"})

    def test_daily_boundary_at_midnight_utc(self):
        items = [
            art("d1-2359", datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2-0000", datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC)),
            art("d2-2300", datetime(2024, 1, 2, 23, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"d2-2300"})
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d2-2300", "d1-2359"})

    def test_weekly_uses_iso_week_monday_start(self):
        # 2024-01-07 is a Sunday (ISO week 1 of 2024 ends); 2024-01-08 Monday starts week 2.
        items = [
            art("sun", datetime(2024, 1, 7, 12, tzinfo=UTC)),
            art("mon", datetime(2024, 1, 8, 0, 0, tzinfo=UTC)),
            art("mon-late", datetime(2024, 1, 14, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon-late"})
        plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon-late", "sun"})

    def test_weekly_across_year_boundary(self):
        # 2024-12-31 is a Tuesday in ISO week 2025-W01; 2024-12-29 is in 2024-W52.
        items = [
            art("w52", datetime(2024, 12, 29, 10, tzinfo=UTC)),
            art("w01", datetime(2024, 12, 31, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"w01", "w52"})

    def test_monthly_boundary_and_year_rollover(self):
        items = [
            art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
            art("jan-late", datetime(2024, 1, 31, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan-late", "dec"})
        self.assertEqual(names(plan.prune), {"jan"})

    def test_counts_select_most_recent_buckets_only(self):
        items = [art(f"day{i:02d}", datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i)) for i in range(10)]
        plan = plan_retention(items, RetentionPolicy(daily=3, min_latest=0))
        self.assertEqual(names(plan.keep), {"day09", "day08", "day07"})
        self.assertEqual(len(plan.prune), 7)

    def test_gfs_union_of_granularities(self):
        items = [art(f"a{i}", datetime(2024, 1, 1, tzinfo=UTC) - timedelta(days=i * 40)) for i in range(4)]
        plan = plan_retention(items, RetentionPolicy(monthly=4, min_latest=0))
        self.assertEqual(names(plan.keep), names(items))
        self.assertEqual(plan.prune, ())

    def test_classification_partitions_all_artifacts(self):
        items = [art(f"x{i}", datetime(2024, 2, 1, tzinfo=UTC) + timedelta(hours=i * 7), size=i) for i in range(30)]
        plan = plan_retention(items, RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(items))
        self.assertEqual(names(plan.keep) & names(plan.prune), set())


class SafetyFloorAndPinTests(unittest.TestCase):
    def test_zero_policy_keeps_latest_n_floor(self):
        items = [art(f"a{i}", datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i), size=10) for i in range(5)]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.reasons["a4"], ("min_latest",))

    def test_default_policy_still_keeps_newest(self):
        items = [art("old", datetime(2020, 1, 1, tzinfo=UTC)), art("new", datetime(2024, 1, 1, tzinfo=UTC))]
        plan = plan_retention(items)
        self.assertEqual(names(plan.keep), {"new"})

    def test_zero_floor_and_zero_counts_prunes_everything_unpinned(self):
        items = [art("a", datetime(2024, 1, 1, tzinfo=UTC), size=5), art("b", datetime(2024, 1, 2, tzinfo=UTC), size=7)]
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_pinned_kept_even_with_zero_counts_and_floor(self):
        items = [
            art("old-pinned", datetime(2019, 1, 1, tzinfo=UTC), size=100, pinned=True),
            art("old", datetime(2019, 1, 2, tzinfo=UTC), size=40),
            art("new", datetime(2024, 1, 2, tzinfo=UTC), size=3),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(names(plan.prune), {"old", "new"})

    def test_pinned_never_in_prune_across_policies(self):
        items = [
            art(f"p{i}", datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i * 5), size=1, pinned=(i % 3 == 0))
            for i in range(20)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=0),
            RetentionPolicy(hourly=100, min_latest=50),
        ):
            plan = plan_retention(items, policy)
            pinned = names(a for a in items if a.pinned)
            self.assertTrue(pinned.isdisjoint(names(plan.prune)), policy)
            self.assertTrue(pinned <= names(plan.keep), policy)

    def test_floor_protects_even_when_buckets_would_drop_it(self):
        items = [art(f"m{i}", datetime(2024, 1, 1, tzinfo=UTC) + timedelta(minutes=i)) for i in range(3)]
        plan = plan_retention(items, RetentionPolicy(hourly=1, min_latest=3))
        self.assertEqual(names(plan.prune), set())

    def test_invalid_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=True)

    def test_duplicate_names_rejected(self):
        ts = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts)])


class ByteReclamationTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        items = [
            art("keep-new", datetime(2024, 1, 3, tzinfo=UTC), size=1000),
            art("prune-1", datetime(2024, 1, 2, tzinfo=UTC), size=250),
            art("prune-2", datetime(2024, 1, 1, tzinfo=UTC), size=750),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.kept_bytes, 1000)

    def test_zero_reclaim_when_nothing_pruned(self):
        items = [art("a", datetime(2024, 1, 1, tzinfo=UTC), size=500)]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_pinned_bytes_not_reclaimed(self):
        items = [
            art("pinned", datetime(2020, 1, 1, tzinfo=UTC), size=9999, pinned=True),
            art("junk", datetime(2020, 1, 2, tzinfo=UTC), size=11),
            art("new", datetime(2024, 1, 1, tzinfo=UTC), size=1),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 11)

    def test_invalid_size_rejected(self):
        ts = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            art("neg", ts, size=-1)
        with self.assertRaises(ValueError):
            art("float", ts, size=1.5)


if __name__ == "__main__":
    unittest.main()
