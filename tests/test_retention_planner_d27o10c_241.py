import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_241 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, when, size=100, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


class ClassifyTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("h12a", base),
            art("h12b", base + timedelta(minutes=30)),
            art("h11", base - timedelta(hours=1)),
            art("h10", base - timedelta(hours=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"h12b", "h11"})
        self.assertEqual(names(plan.prune), {"h12a", "h10"})

    def test_daily_weekly_monthly_counts_apply_independently(self):
        # Three artifacts on three consecutive days in different ISO weeks and months.
        a = art("jan31", datetime(2024, 1, 31, 12, tzinfo=UTC))
        b = art("feb1", datetime(2024, 2, 1, 12, tzinfo=UTC))
        c = art("feb20", datetime(2024, 2, 20, 12, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(daily=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"feb20", "feb1"})
        plan = plan_retention([a, b, c], RetentionPolicy(monthly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"feb20", "jan31"})
        # jan31 and feb1 share ISO week 2024-W05, so weekly=2 keeps feb20 and feb1 only.
        plan = plan_retention([a, b, c], RetentionPolicy(weekly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"feb20", "feb1"})
        self.assertEqual(names(plan.prune), {"jan31"})

    def test_keep_and_prune_partition_all_artifacts(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(hours=i * 7)) for i in range(40)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=1))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(artifacts))
        self.assertEqual(names(plan.keep) & names(plan.prune), set())

    def test_zero_counts_with_default_floor_keeps_only_newest(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        artifacts = [art("old", base - timedelta(days=3)), art("new", base)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})
        self.assertEqual(names(plan.prune), {"old"})

    def test_duplicate_names_rejected(self):
        t = datetime(2024, 5, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", t), art("x", t + timedelta(hours=1))])

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TimezoneTests(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 1, 1, 12))

    def test_non_utc_offset_buckets_by_utc_instant(self):
        # 2024-03-10 23:30 at -05:00 is 2024-03-11 04:30 UTC: a different UTC day
        # from 2024-03-10 12:00 UTC, so daily=2 keeps both.
        tz_minus5 = timezone(timedelta(hours=-5))
        late_local = art("late_local", datetime(2024, 3, 10, 23, 30, tzinfo=tz_minus5))
        noon_utc = art("noon_utc", datetime(2024, 3, 10, 12, 0, tzinfo=UTC))
        plan = plan_retention([late_local, noon_utc], RetentionPolicy(daily=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"late_local", "noon_utc"})

    def test_same_utc_day_across_offsets_collapses(self):
        tz_plus2 = timezone(timedelta(hours=2))
        early = art("early", datetime(2024, 3, 10, 1, 0, tzinfo=tz_plus2))  # 2024-03-09 23:00 UTC
        late = art("late", datetime(2024, 3, 9, 22, 0, tzinfo=UTC))  # same UTC day as early
        plan = plan_retention([early, late], RetentionPolicy(daily=1, min_keep=0))
        self.assertEqual(names(plan.keep), {"early"})
        self.assertEqual(names(plan.prune), {"late"})


class BucketBoundaryTests(unittest.TestCase):
    def test_hour_boundary(self):
        a = art("hh59", datetime(2024, 6, 1, 10, 59, 59, tzinfo=UTC))
        b = art("hh00", datetime(2024, 6, 1, 11, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"hh00", "hh59"})
        plan = plan_retention([a, b], RetentionPolicy(hourly=1, min_keep=0))
        self.assertEqual(names(plan.keep), {"hh00"})

    def test_day_boundary_at_utc_midnight(self):
        a = art("d23", datetime(2024, 6, 1, 23, 59, 59, tzinfo=UTC))
        b = art("d00", datetime(2024, 6, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_keep=0))
        self.assertEqual(names(plan.keep), {"d00"})
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"d00", "d23"})

    def test_iso_week_boundary_sunday_to_monday(self):
        # 2024-06-02 is a Sunday (ISO week 22); 2024-06-03 is Monday (ISO week 23).
        sun = art("sun", datetime(2024, 6, 2, 12, tzinfo=UTC))
        mon = art("mon", datetime(2024, 6, 3, 12, tzinfo=UTC))
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=1, min_keep=0))
        self.assertEqual(names(plan.keep), {"mon"})

    def test_iso_week_across_year_end(self):
        # 2024-12-30 and 2025-01-01 are both ISO week 2025-W01.
        a = art("dec30", datetime(2024, 12, 30, tzinfo=UTC))
        b = art("jan01", datetime(2025, 1, 1, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(weekly=1, min_keep=0))
        self.assertEqual(names(plan.keep), {"jan01"})

    def test_month_boundary(self):
        a = art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC))
        b = art("feb01", datetime(2024, 2, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(monthly=1, min_keep=0))
        self.assertEqual(names(plan.keep), {"feb01"})
        plan = plan_retention([a, b], RetentionPolicy(monthly=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"feb01", "jan31"})


class PinnedAndFloorTests(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        pinned_old = art("pinned_old", base - timedelta(days=400), pinned=True)
        newest = art("newest", base)
        other = art("other", base - timedelta(days=1))
        plan = plan_retention([pinned_old, newest, other], RetentionPolicy(min_keep=1))
        self.assertIn("pinned_old", names(plan.keep))
        self.assertEqual(names(plan.prune), {"other"})

    def test_pinned_does_not_consume_bucket_slot_of_others(self):
        base = datetime(2024, 5, 1, 12, tzinfo=UTC)
        pinned = art("pinned", base, pinned=True)
        a = art("a", base - timedelta(days=1))
        b = art("b", base - timedelta(days=2))
        plan = plan_retention([pinned, a, b], RetentionPolicy(daily=2, min_keep=0))
        self.assertEqual(names(plan.keep), {"pinned", "a", "b"})

    def test_min_keep_floor_protects_latest_n_with_zero_counts(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        artifacts = [art(f"n{i}", base - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(min_keep=3))
        self.assertEqual(names(plan.keep), {"n0", "n1", "n2"})
        self.assertEqual(names(plan.prune), {"n3", "n4"})

    def test_pinned_never_in_prune_even_when_all_counts_zero(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        artifacts = [
            art("p1", base - timedelta(days=10), pinned=True),
            art("p2", base - timedelta(days=20), pinned=True),
            art("x", base - timedelta(days=30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(min_keep=0))
        self.assertEqual(names(plan.prune), {"x"})
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_min_keep_newest_never_pruned_even_if_bucket_not_selected(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        newest = art("newest", base)
        older = art("older", base - timedelta(days=1))
        plan = plan_retention([older, newest], RetentionPolicy(min_keep=1))
        self.assertIn("newest", names(plan.keep))
        self.assertNotIn("newest", names(plan.prune))


class ByteReclamationTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes_only(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1000),
            art("prune1", base - timedelta(days=5), size=250),
            art("prune2", base - timedelta(days=6), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(min_keep=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.kept_bytes, 1000)

    def test_pinned_bytes_not_reclaimed(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        artifacts = [
            art("new", base, size=10),
            art("pinned", base - timedelta(days=9), size=5000, pinned=True),
            art("old", base - timedelta(days=10), size=300),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(min_keep=1))
        self.assertEqual(plan.reclaimed_bytes, 300)

    def test_zero_reclaimed_when_nothing_pruned(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        artifacts = [art("a", base, size=42)]
        plan = plan_retention(artifacts, RetentionPolicy(min_keep=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", datetime(2024, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
