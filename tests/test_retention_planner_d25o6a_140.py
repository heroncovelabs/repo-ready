from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_140 import (
    Artifact,
    RetentionPolicy,
    bucket_key,
    plan_retention,
)

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


class ClassificationTests(unittest.TestCase):
    """C1: GFS hourly/daily/weekly/monthly classification."""

    def test_hourly_keeps_newest_per_recent_hour(self):
        base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
        arts = [
            art("h0", base),
            art("h0b", base + timedelta(minutes=30)),
            art("h1", base + timedelta(hours=1)),
            art("h2", base + timedelta(hours=2)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ("h1", "h2"))
        self.assertEqual(plan.prune_names, ("h0", "h0b"))

    def test_daily_keeps_newest_per_recent_day(self):
        base = datetime(2024, 3, 10, 9, 0, tzinfo=UTC)
        arts = [
            art("d1a", base),
            art("d1b", base + timedelta(hours=10)),
            art("d2", base + timedelta(days=1)),
            art("d3", base + timedelta(days=2)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep_names, ("d2", "d3"))
        self.assertEqual(plan.prune_names, ("d1a", "d1b"))

    def test_weekly_uses_iso_weeks_starting_monday(self):
        # 2024-03-10 is a Sunday (ISO week 10), 2024-03-11 is Monday (week 11).
        sunday = datetime(2024, 3, 10, 23, 0, tzinfo=UTC)
        monday = datetime(2024, 3, 11, 1, 0, tzinfo=UTC)
        arts = [art("sun", sunday), art("mon", monday)]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ("sun", "mon"))
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(plan.keep_names, ("mon",))

    def test_monthly_keeps_newest_per_recent_month(self):
        arts = [
            art("jan", datetime(2024, 1, 5, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 5, tzinfo=UTC)),
            art("mar", datetime(2024, 3, 5, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ("feb", "mar"))
        self.assertEqual(plan.prune_names, ("jan",))

    def test_granularities_combine_as_union(self):
        arts = [
            art("a", datetime(2024, 1, 5, tzinfo=UTC)),
            art("b", datetime(2024, 2, 5, tzinfo=UTC)),
            art("c", datetime(2024, 2, 6, tzinfo=UTC)),
        ]
        plan = plan_retention(
            arts, RetentionPolicy(daily=1, monthly=2, min_latest=0)
        )
        self.assertEqual(plan.keep_names, ("a", "c"))
        self.assertEqual(plan.prune_names, ("b",))

    def test_no_artifacts_yields_empty_plan(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_duplicate_names_rejected(self):
        when = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", when), art("x", when)], RetentionPolicy())

    def test_negative_counts_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TimezoneTests(unittest.TestCase):
    """C4: timezone-aware UTC timestamps."""

    def test_naive_datetime_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 1, 1, 0, 0))

    def test_naive_datetime_rejected_by_bucket_key(self):
        with self.assertRaises(ValueError):
            bucket_key("daily", datetime(2024, 1, 1))

    def test_non_utc_offset_is_normalised_to_utc_buckets(self):
        # 2024-03-10 01:30 at +02:00 is 2024-03-09 23:30 UTC -> day 9, not 10.
        local = datetime(2024, 3, 10, 1, 30, tzinfo=PLUS_TWO)
        self.assertEqual(bucket_key("daily", local), (2024, 3, 9))
        self.assertEqual(bucket_key("hourly", local), (2024, 3, 9, 23))

    def test_offset_timestamps_order_by_absolute_instant(self):
        # Same instant expressed in two zones must be treated as one hour.
        a = art("utc", datetime(2024, 3, 10, 0, 0, tzinfo=UTC))
        b = art("plus2", datetime(2024, 3, 10, 2, 0, tzinfo=PLUS_TWO))
        c = art("later", datetime(2024, 3, 10, 1, 0, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, min_latest=0))
        # a and b share the 00:00 UTC hour; they tie on instant, so the name
        # breaks the tie ("utc" > "plus2") and "utc" is the one kept.
        self.assertEqual(plan.keep_names, ("utc", "later"))
        self.assertEqual(plan.prune_names, ("plus2",))


class BucketBoundaryTests(unittest.TestCase):
    """C4: bucket boundaries."""

    def test_hour_boundary_splits_buckets(self):
        self.assertNotEqual(
            bucket_key("hourly", datetime(2024, 1, 1, 0, 59, 59, tzinfo=UTC)),
            bucket_key("hourly", datetime(2024, 1, 1, 1, 0, 0, tzinfo=UTC)),
        )

    def test_day_boundary_splits_buckets(self):
        self.assertNotEqual(
            bucket_key("daily", datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC)),
            bucket_key("daily", datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC)),
        )

    def test_iso_week_across_year_end(self):
        # 2025-12-29 (Mon) .. 2026-01-04 (Sun) is ISO week 2026-W01.
        self.assertEqual(
            bucket_key("weekly", datetime(2025, 12, 29, tzinfo=UTC)),
            (2026, 1),
        )
        self.assertEqual(
            bucket_key("weekly", datetime(2026, 1, 4, 23, tzinfo=UTC)),
            (2026, 1),
        )
        self.assertEqual(
            bucket_key("weekly", datetime(2026, 1, 5, tzinfo=UTC)),
            (2026, 2),
        )

    def test_month_boundary_splits_buckets(self):
        self.assertNotEqual(
            bucket_key("monthly", datetime(2024, 1, 31, 23, tzinfo=UTC)),
            bucket_key("monthly", datetime(2024, 2, 1, tzinfo=UTC)),
        )

    def test_leap_day_is_its_own_daily_bucket(self):
        arts = [
            art("feb28", datetime(2024, 2, 28, 12, tzinfo=UTC)),
            art("feb29", datetime(2024, 2, 29, 12, tzinfo=UTC)),
            art("mar1", datetime(2024, 3, 1, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
        self.assertEqual(plan.prune_names, ())

    def test_unknown_granularity_rejected(self):
        with self.assertRaises(ValueError):
            bucket_key("yearly", datetime(2024, 1, 1, tzinfo=UTC))


class PinAndFloorTests(unittest.TestCase):
    """C2: pins and latest-N floor survive zero retention counts."""

    def test_pinned_artifact_kept_with_zero_counts(self):
        old = art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)
        new = art("new", datetime(2024, 1, 1, tzinfo=UTC))
        plan = plan_retention(
            [old, new], RetentionPolicy(min_latest=0)
        )
        self.assertIn("old-pinned", plan.keep_names)
        self.assertEqual(plan.prune_names, ("new",))
        self.assertIn("old-pinned", [a.name for a in plan.protected])

    def test_pinned_overrides_all_gfs_rules(self):
        arts = [
            art("p", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("q", datetime(2020, 1, 1, 0, 30, tzinfo=UTC)),
            art("r", datetime(2020, 1, 1, 5, 0, tzinfo=UTC)),
        ]
        # GFS alone would keep only "r" (newest hour); the pin on "p" (same
        # hour as "q") must still protect it.
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan.keep_names, ("p", "r"))
        self.assertEqual(plan.prune_names, ("q",))

    def test_latest_n_floor_with_zero_counts(self):
        arts = [
            art(f"a{i}", datetime(2024, 1, i + 1, tzinfo=UTC)) for i in range(5)
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(plan.keep_names, ("a3", "a4"))
        self.assertEqual(plan.prune_names, ("a0", "a1", "a2"))
        self.assertEqual(tuple(a.name for a in plan.protected), ("a3", "a4"))

    def test_default_floor_keeps_single_latest(self):
        arts = [
            art("old", datetime(2024, 1, 1, tzinfo=UTC)),
            art("new", datetime(2024, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep_names, ("new",))

    def test_zero_floor_and_zero_counts_prunes_everything_unpinned(self):
        arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC), size=5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.prune_names, ("a",))

    def test_pinned_never_in_prune_even_when_all_pinned_and_other_rules(self):
        arts = [
            art(f"p{i}", datetime(2024, 1, i + 1, tzinfo=UTC), pinned=True)
            for i in range(4)
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.prune, ())
        self.assertEqual(len(plan.keep), 4)


class ReclamationTests(unittest.TestCase):
    """C3: byte reclamation and protection invariant."""

    def test_reclaimed_bytes_sums_pruned_sizes_only(self):
        arts = [
            art("a", datetime(2024, 1, 1, tzinfo=UTC), size=100),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), size=250),
            art("c", datetime(2024, 1, 3, tzinfo=UTC), size=1000),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.prune_names, ("a", "b"))
        self.assertEqual(plan.reclaimed_bytes, 350)

    def test_pinned_bytes_are_not_reclaimed(self):
        arts = [
            art("pin", datetime(2020, 1, 1, tzinfo=UTC), size=999, pinned=True),
            art("gone", datetime(2020, 1, 2, tzinfo=UTC), size=7),
            art("new", datetime(2024, 1, 2, tzinfo=UTC), size=3),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 7)
        self.assertNotIn("pin", plan.prune_names)

    def test_zero_bytes_when_nothing_pruned(self):
        arts = [art("only", datetime(2024, 1, 1, tzinfo=UTC), size=42)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", datetime(2024, 1, 1, tzinfo=UTC), size=-1)

    def test_protected_artifacts_never_marked_for_deletion(self):
        arts = [
            art(f"x{i}", datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i),
                size=i + 1, pinned=(i % 4 == 0))
            for i in range(24)
        ]
        plan = plan_retention(
            arts, RetentionPolicy(hourly=3, daily=2, min_latest=2)
        )
        prune_names = set(plan.prune_names)
        for a in arts:
            if a.pinned:
                self.assertNotIn(a.name, prune_names)
        for a in plan.protected:
            self.assertNotIn(a.name, prune_names)
        self.assertEqual(
            plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune)
        )
        self.assertEqual(
            set(plan.keep_names) | prune_names, {a.name for a in arts}
        )


if __name__ == "__main__":
    sys.exit(unittest.main())
