import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_040 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour_for_n_hours(self):
        arts = [
            art("h0a", datetime(2024, 3, 15, 12, 45, tzinfo=UTC)),
            art("h0b", datetime(2024, 3, 15, 12, 5, tzinfo=UTC)),  # same hour, older
            art("h1", datetime(2024, 3, 15, 11, 30, tzinfo=UTC)),
            art("h2", datetime(2024, 3, 15, 10, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h0a", "h1"})
        self.assertEqual(names(plan.prune), {"h0b", "h2"})

    def test_daily_keeps_newest_per_day(self):
        arts = [
            art("d0", BASE),
            art("d0-early", datetime(2024, 3, 15, 0, 5, tzinfo=UTC)),
            art("d1", datetime(2024, 3, 14, 9, 0, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 13, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d0", "d1"})

    def test_weekly_uses_iso_weeks(self):
        # 2024-03-11 (Mon) .. 2024-03-17 (Sun) is ISO week 11.
        arts = [
            art("w11-sun", datetime(2024, 3, 17, 23, 0, tzinfo=UTC)),
            art("w11-mon", datetime(2024, 3, 11, 1, 0, tzinfo=UTC)),
            art("w10-sun", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"w11-sun"})
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"w11-sun", "w10-sun"})

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("mar", datetime(2024, 3, 31, 23, 59, tzinfo=UTC)),
            art("mar-early", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 29, 12, 0, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb"})

    def test_combined_policy_is_union_of_buckets(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(48)]
        plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=2, min_latest=0))
        # 3 newest hours (a0,a1,a2) plus the newest artifact of the previous day bucket.
        self.assertIn("a0", names(plan.keep))
        self.assertIn("a1", names(plan.keep))
        self.assertIn("a2", names(plan.keep))
        self.assertNotIn("a3", names(plan.keep))
        self.assertEqual(len(plan.keep) + len(plan.prune), 48)

    def test_result_sorted_newest_first_and_partitions_input(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual([a.name for a in plan.keep], ["a0", "a1"])
        self.assertEqual(names(plan.keep) | names(plan.prune), names(arts))
        self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_rejects_duplicate_names(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", BASE), art("x", BASE)], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_non_utc_aware_timestamp_normalised_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        a = art("tz", datetime(2024, 3, 15, 14, 30, tzinfo=plus_two))
        self.assertEqual(a.created_at, datetime(2024, 3, 15, 12, 30, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 3, 15, 12, 0))

    def test_day_bucket_uses_utc_not_local_date(self):
        # 23:30 at UTC-5 on 3/14 is 04:30 UTC on 3/15, so it is the 3/15 UTC bucket.
        minus_five = timezone(timedelta(hours=-5))
        late_local = art("late", datetime(2024, 3, 14, 23, 30, tzinfo=minus_five))
        later_utc = art("later", datetime(2024, 3, 15, 10, 0, tzinfo=UTC))
        plan = plan_retention([late_local, later_utc], RetentionPolicy(daily=2, min_latest=0))
        # Same UTC day, so only the newest (later) survives under daily=2.
        self.assertEqual(names(plan.keep), {"later"})
        self.assertEqual(names(plan.prune), {"late"})

    def test_hour_bucket_boundary_is_utc(self):
        a = art("a", datetime(2024, 3, 15, 10, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 3, 15, 11, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        plan = plan_retention([a, b], RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"b"})


class TestBucketBoundaries(unittest.TestCase):
    def test_month_boundary_new_year(self):
        dec = art("dec", datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC))
        jan = art("jan", datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([dec, jan], RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"dec", "jan"})
        plan = plan_retention([dec, jan], RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})

    def test_iso_week_boundary_new_year(self):
        # 2024-12-30 (Mon) and 2025-01-05 (Sun) share ISO week 2025-W01.
        mon = art("mon", datetime(2024, 12, 30, 1, 0, tzinfo=UTC))
        sun = art("sun", datetime(2025, 1, 5, 23, 0, tzinfo=UTC))
        plan = plan_retention([mon, sun], RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun"})

    def test_zero_counts_prune_everything_outside_floor(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(3)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), set())
        self.assertEqual(names(plan.prune), names(arts))

    def test_tie_on_timestamp_is_deterministic(self):
        arts = [art("b", BASE), art("a", BASE)]
        plan1 = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        plan2 = plan_retention(list(reversed(arts)), RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan1, plan2)
        self.assertEqual([a.name for a in plan1.keep], ["b"])


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_artifact_kept_with_zero_counts(self):
        arts = [
            art("new", BASE),
            art("old-pinned", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertIn("old-pinned", names(plan.keep))
        self.assertIn("old-pinned", set(plan.protected))
        # Floor is 0 here, so only the pin survives; both unpinned artifacts go.
        self.assertEqual(names(plan.prune), {"new", "old"})

    def test_pinned_artifact_never_in_prune_even_if_bucket_excluded(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i), pinned=(i == 5)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertNotIn("a5", names(plan.prune))
        self.assertIn("a5", names(plan.keep))

    def test_min_latest_floor_with_zero_counts(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2"})
        self.assertEqual(set(plan.protected), {"a0", "a1", "a2"})

    def test_default_floor_keeps_single_latest(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(3)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a0"})

    def test_floor_larger_than_inventory(self):
        arts = [art("only", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), {"only"})
        self.assertEqual(plan.prune, ())

    def test_empty_inventory(self):
        plan = plan_retention([], RetentionPolicy(hourly=5, min_latest=2))
        self.assertEqual(plan, RetentionPlan(keep=(), prune=(), protected=frozenset(), reclaimed_bytes=0))

    def test_negative_policy_values_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=-1)

    def test_verify_plan_rejects_pruned_pin(self):
        pinned = art("p", BASE, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset(), reclaimed_bytes=10)
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_name(self):
        a = art("p", BASE)
        bad = RetentionPlan(keep=(), prune=(a,), protected=frozenset({"p"}), reclaimed_bytes=10)
        with self.assertRaises(ValueError):
            verify_plan(bad)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("keep", BASE, size=1000),
            art("pruned1", BASE - timedelta(days=10), size=300),
            art("pruned2", BASE - timedelta(days=20), size=200),
            art("pinned", BASE - timedelta(days=30), size=9999, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 500)
        self.assertEqual(names(plan.prune), {"pruned1", "pruned2"})

    def test_reclaimed_bytes_zero_when_nothing_pruned(self):
        arts = [art("a", BASE, size=50), art("b", BASE - timedelta(hours=1), size=70)]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_pinned_bytes_never_reclaimed(self):
        arts = [art("p", BASE - timedelta(days=99), size=5000, pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("neg", BASE, size=-1)

    def test_verify_plan_rejects_wrong_byte_total(self):
        a = art("x", BASE - timedelta(days=5), size=100)
        bad = RetentionPlan(keep=(), prune=(a,), protected=frozenset(), reclaimed_bytes=0)
        with self.assertRaises(ValueError):
            verify_plan(bad)


if __name__ == "__main__":
    unittest.main()
