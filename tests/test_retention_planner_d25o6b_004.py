import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_004 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 13, 12, 0, tzinfo=UTC)  # a Wednesday


def art(name, ts, size=0, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("a", datetime(2024, 3, 13, 10, 5, tzinfo=UTC)),
            art("b", datetime(2024, 3, 13, 10, 50, tzinfo=UTC)),
            art("c", datetime(2024, 3, 13, 11, 10, tzinfo=UTC)),
            art("d", datetime(2024, 3, 13, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"b", "c"})
        self.assertEqual(set(plan.prune), {"a", "d"})

    def test_daily_keeps_newest_per_day(self):
        arts = [
            art("d1", datetime(2024, 3, 11, 8, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 11, 20, tzinfo=UTC)),
            art("d3", datetime(2024, 3, 12, 1, tzinfo=UTC)),
            art("d4", datetime(2024, 3, 13, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        # Newest per each of the 2 most recent dates: 03-13 -> d4, 03-12 -> d3.
        self.assertEqual(set(plan.keep), {"d3", "d4"})
        self.assertEqual(set(plan.prune), {"d1", "d2"})

    def test_weekly_uses_iso_weeks_starting_monday(self):
        # 2024-03-10 is Sunday (ISO week 10), 2024-03-11 is Monday (week 11).
        arts = [
            art("sun", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),
            art("fri", datetime(2024, 3, 15, 12, 0, tzinfo=UTC)),
        ]
        # Newest per each of the 2 most recent ISO weeks: week 11 -> fri, week 10 -> sun.
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"sun", "fri"})
        self.assertEqual(set(plan.prune), {"mon"})

    def test_weekly_year_boundary(self):
        # 2024-12-30 and 2025-01-01 are both in ISO week 2025-W01.
        arts = [
            art("dec30", datetime(2024, 12, 30, 9, tzinfo=UTC)),
            art("jan1", datetime(2025, 1, 1, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(set(plan.keep), {"jan1"})

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("jan", datetime(2024, 1, 31, 23, tzinfo=UTC)),
            art("feb1", datetime(2024, 2, 1, 0, 1, tzinfo=UTC)),
            art("feb2", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("mar", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"feb2", "mar"})
        self.assertEqual(set(plan.prune), {"jan", "feb1"})

    def test_counts_combine_as_union(self):
        arts = [art(f"h{i}", BASE - timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=1, min_latest=0))
        self.assertEqual(set(plan.keep), {"h0", "h1"})
        self.assertEqual(set(plan.prune), {"h2", "h3", "h4"})

    def test_plan_partitions_input(self):
        arts = [art(f"x{i}", BASE - timedelta(days=i), size=i) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, weekly=2, monthly=1))
        self.assertEqual(set(plan.keep) | set(plan.prune), {a.name for a in arts})
        self.assertEqual(set(plan.keep) & set(plan.prune), set())

    def test_input_order_does_not_matter(self):
        arts = [art(f"x{i}", BASE - timedelta(hours=i)) for i in range(6)]
        p1 = plan_retention(arts, RetentionPolicy(hourly=3))
        p2 = plan_retention(list(reversed(arts)), RetentionPolicy(hourly=3))
        self.assertEqual(p1, p2)


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("n", datetime(2024, 3, 13, 12, 0))

    def test_non_utc_offset_normalised_to_utc_buckets(self):
        # 2024-03-13 00:30 at UTC+02:00 is 2024-03-12 22:30 UTC.
        plus2 = timezone(timedelta(hours=2))
        arts = [
            art("local", datetime(2024, 3, 13, 0, 30, tzinfo=plus2)),
            art("utc_day13", datetime(2024, 3, 13, 1, 0, tzinfo=UTC)),
        ]
        # Daily buckets in UTC: 03-12 22:30 belongs to 03-12, 03-13 01:00 to 03-13.
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"local", "utc_day13"})
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(set(plan.keep), {"utc_day13"})

    def test_negative_offset_bucket_boundary_in_utc(self):
        # 2024-03-12 20:00 at UTC-05:00 is 2024-03-13 01:00 UTC (same UTC day as 03-13).
        minus5 = timezone(timedelta(hours=-5))
        arts = [
            art("west", datetime(2024, 3, 12, 20, 0, tzinfo=minus5)),
            art("early", datetime(2024, 3, 13, 0, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(set(plan.keep), {"west"})  # newer by UTC instant


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_is_exclusive_at_next_hour(self):
        arts = [
            art("h10_59", datetime(2024, 3, 13, 10, 59, 59, tzinfo=UTC)),
            art("h11_00", datetime(2024, 3, 13, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan.keep, ("h11_00",))

    def test_day_boundary_at_midnight_utc(self):
        arts = [
            art("23_59", datetime(2024, 3, 13, 23, 59, 59, tzinfo=UTC)),
            art("00_00", datetime(2024, 3, 14, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(plan.keep, ("00_00",))
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"23_59", "00_00"})

    def test_month_boundary_december_to_january(self):
        arts = [
            art("dec31", datetime(2024, 12, 31, 23, tzinfo=UTC)),
            art("jan1", datetime(2025, 1, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(set(plan.keep), {"dec31", "jan1"})
        plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(set(plan.keep), {"jan1"})

    def test_count_limits_number_of_buckets_not_artifacts(self):
        # Three artifacts in one hour: count=1 keeps only the newest of that hour.
        arts = [art(f"m{i}", datetime(2024, 3, 13, 10, i, tzinfo=UTC)) for i in range(3)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan.keep, ("m2",))

    def test_equal_timestamps_tie_broken_by_name(self):
        ts = datetime(2024, 3, 13, 10, 0, tzinfo=UTC)
        arts = [art("b", ts), art("a", ts)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan.keep, ("b",))
        self.assertEqual(plan.prune, ("a",))


class TestProtections(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("old_pin", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertIn("old_pin", plan.keep)
        self.assertIn("old_pin", plan.protected)
        self.assertEqual(set(plan.prune), {"old"})

    def test_pinned_artifact_never_in_prune_even_with_all_zero(self):
        arts = [art(f"p{i}", BASE - timedelta(hours=i), pinned=True) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.prune, ())
        self.assertEqual(set(plan.keep), {a.name for a in arts})

    def test_min_latest_floor_with_zero_counts(self):
        arts = [art(f"f{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(set(plan.keep), {"f0", "f1"})
        self.assertEqual(set(plan.prune), {"f2", "f3", "f4"})

    def test_min_latest_default_is_one(self):
        arts = [art(f"f{i}", BASE - timedelta(days=i)) for i in range(3)]
        plan = plan_retention(arts)  # all-zero policy
        self.assertEqual(plan.keep, ("f0",))

    def test_min_latest_zero_and_no_counts_prunes_everything_unpinned(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(set(plan.prune), {"a", "b"})

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(hourly=3, min_latest=2))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_pinned_protected_under_aggressive_policy(self):
        arts = [
            art("pinned", BASE - timedelta(days=90), size=7, pinned=True),
            art("other", BASE - timedelta(days=91), size=5),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=0))
        self.assertNotIn("pinned", plan.prune)
        self.assertEqual(plan.prune, ("other",))

    def test_protected_never_marked_for_deletion(self):
        arts = [art(f"z{i}", BASE - timedelta(hours=3 * i), size=i, pinned=(i % 4 == 0)) for i in range(20)]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(min_latest=3),
            RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, min_latest=2),
        ):
            plan = plan_retention(arts, policy)
            pinned = {a.name for a in arts if a.pinned}
            self.assertFalse(pinned & set(plan.prune), policy)
            self.assertFalse(set(plan.protected) & set(plan.prune), policy)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self):
        arts = [
            art("a", BASE, size=100),
            art("b", BASE - timedelta(days=1), size=250),
            art("c", BASE - timedelta(days=2), size=1000),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(set(plan.prune), {"b", "c"})
        self.assertEqual(plan.reclaimed_bytes, 1250)

    def test_pinned_size_not_counted_as_reclaimed(self):
        arts = [
            art("pin", BASE - timedelta(days=5), size=4096, pinned=True),
            art("new", BASE, size=10),
            art("old", BASE - timedelta(days=6), size=32),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 32)

    def test_no_prune_means_zero_reclaimed(self):
        arts = [art("a", BASE, size=500)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", BASE, size=-1)

    def test_non_int_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", BASE, size=1.5)


class TestValidation(unittest.TestCase):
    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("dup", BASE), art("dup", BASE - timedelta(days=1))])

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            art("", BASE)


if __name__ == "__main__":
    unittest.main()
