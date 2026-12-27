import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_028 import (
    Artifact,
    RetentionPolicy,
    bucket_keys,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 6, 10, 12, 0, tzinfo=UTC)


def art(name, when, size=0):
    return Artifact(name=name, created_at=when, size_bytes=size)


def hours_ago(n, base=BASE):
    return base - timedelta(hours=n)


class TestTierClassification(unittest.TestCase):
    """C1: keep vs prune according to hourly/daily/weekly/monthly counts."""

    def test_hourly_keeps_newest_per_recent_hour(self):
        arts = [
            art("h0a", datetime(2024, 6, 10, 10, 5, tzinfo=UTC)),
            art("h0b", datetime(2024, 6, 10, 10, 50, tzinfo=UTC)),  # newest in 10:xx
            art("h1", datetime(2024, 6, 10, 11, 30, tzinfo=UTC)),
            art("h2", datetime(2024, 6, 10, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep, ("h0b", "h1"))
        self.assertEqual(plan.prune, ("h2", "h0a"))

    def test_daily_keeps_newest_per_recent_day(self):
        arts = [
            art("d1a", datetime(2024, 6, 9, 1, 0, tzinfo=UTC)),
            art("d1b", datetime(2024, 6, 9, 23, 0, tzinfo=UTC)),
            art("d2", datetime(2024, 6, 8, 5, 0, tzinfo=UTC)),
            art("d3", datetime(2024, 6, 7, 5, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep, ("d2", "d1b"))
        self.assertEqual(plan.prune, ("d3", "d1a"))

    def test_weekly_keeps_newest_per_iso_week(self):
        # 2024-06-03 (Mon) .. 2024-06-09 (Sun) is ISO week 23;
        # 2024-06-10 (Mon) starts week 24.
        arts = [
            art("w24", datetime(2024, 6, 10, 8, 0, tzinfo=UTC)),
            art("w23a", datetime(2024, 6, 3, 8, 0, tzinfo=UTC)),
            art("w23b", datetime(2024, 6, 9, 20, 0, tzinfo=UTC)),
            art("w22", datetime(2024, 5, 27, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(plan.keep, ("w23b", "w24"))
        self.assertEqual(plan.prune, ("w22", "w23a"))

    def test_monthly_keeps_newest_per_recent_month(self):
        arts = [
            art("m6", datetime(2024, 6, 2, tzinfo=UTC)),
            art("m6b", datetime(2024, 6, 28, tzinfo=UTC)),
            art("m5", datetime(2024, 5, 15, tzinfo=UTC)),
            art("m4", datetime(2024, 4, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.keep, ("m5", "m6b"))
        self.assertEqual(plan.prune, ("m4", "m6"))

    def test_tiers_union(self):
        # Daily keeps d-latest; monthly keeps the newest of the previous month.
        arts = [
            art("new", datetime(2024, 6, 10, tzinfo=UTC)),
            art("may-old", datetime(2024, 5, 1, tzinfo=UTC)),
            art("may-new", datetime(2024, 5, 30, tzinfo=UTC)),
        ]
        policy = RetentionPolicy(daily=1, monthly=2, min_latest=0)
        plan = plan_retention(arts, policy)
        self.assertEqual(plan.keep, ("may-new", "new"))
        self.assertEqual(plan.prune, ("may-old",))
        self.assertEqual(plan.reasons["new"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["may-new"], ("monthly",))

    def test_count_larger_than_available_buckets_keeps_all_bucket_representatives(self):
        arts = [art(f"a{i}", hours_ago(i * 24)) for i in range(3)]
        plan = plan_retention(arts, RetentionPolicy(daily=10, min_latest=0))
        self.assertEqual(plan.prune, ())
        self.assertEqual(set(plan.keep), {"a0", "a1", "a2"})


class TestUtcAndBoundaries(unittest.TestCase):
    """C4: timezone-aware UTC timestamps and bucket boundaries."""

    def test_non_utc_offset_is_normalised_to_utc_for_bucketing(self):
        # 2024-06-10 01:30 at UTC+02:00 is 2024-06-09 23:30 UTC, i.e. day 9.
        plus2 = timezone(timedelta(hours=2))
        a = art("local", datetime(2024, 6, 10, 1, 30, tzinfo=plus2))
        self.assertEqual(a.created_at, datetime(2024, 6, 9, 23, 30, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))
        self.assertEqual(bucket_keys(a.created_at, "daily").isoformat(), "2024-06-09")

    def test_same_instant_in_different_offsets_is_one_hour_bucket(self):
        minus5 = timezone(timedelta(hours=-5))
        a = art("x", datetime(2024, 6, 10, 7, 15, tzinfo=minus5))  # 12:15 UTC
        b = art("y", datetime(2024, 6, 10, 12, 45, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan.keep, ("y",))
        self.assertEqual(plan.prune, ("x",))

    def test_naive_datetime_is_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 6, 10, 12, 0))
        with self.assertRaises(ValueError):
            bucket_keys(datetime(2024, 6, 10, 12, 0), "hourly")

    def test_hour_boundary_splits_buckets(self):
        arts = [
            art("h10", datetime(2024, 6, 10, 10, 59, 59, tzinfo=UTC)),
            art("h11", datetime(2024, 6, 10, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep, ("h10", "h11"))

    def test_day_boundary_at_utc_midnight(self):
        arts = [
            art("end", datetime(2024, 6, 10, 23, 59, 59, tzinfo=UTC)),
            art("start", datetime(2024, 6, 11, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep, ("end", "start"))

    def test_iso_week_boundary_sunday_to_monday(self):
        # 2024-06-09 is Sunday (ISO week 23), 2024-06-10 is Monday (week 24).
        self.assertEqual(bucket_keys(datetime(2024, 6, 9, 23, 59, tzinfo=UTC), "weekly"), (2024, 23))
        self.assertEqual(bucket_keys(datetime(2024, 6, 10, 0, 0, tzinfo=UTC), "weekly"), (2024, 24))

    def test_iso_week_across_year_boundary(self):
        # 2025-01-01 (Wed) belongs to ISO week 1 of 2025; 2024-12-30 (Mon) too.
        self.assertEqual(bucket_keys(datetime(2025, 1, 1, tzinfo=UTC), "weekly"), (2025, 1))
        self.assertEqual(bucket_keys(datetime(2024, 12, 30, tzinfo=UTC), "weekly"), (2025, 1))

    def test_month_boundary_december_to_january(self):
        arts = [
            art("dec", datetime(2024, 12, 31, 23, 0, tzinfo=UTC)),
            art("jan", datetime(2025, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.keep, ("dec", "jan"))

    def test_bucket_counts_only_distinct_buckets(self):
        # Two artifacts in the same day must consume only one daily slot.
        arts = [
            art("old", datetime(2024, 6, 8, 9, tzinfo=UTC)),
            art("d9a", datetime(2024, 6, 9, 9, tzinfo=UTC)),
            art("d9b", datetime(2024, 6, 9, 18, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep, ("old", "d9b"))
        self.assertEqual(plan.prune, ("d9a",))

    def test_unknown_tier_rejected(self):
        with self.assertRaises(ValueError):
            bucket_keys(BASE, "yearly")


class TestPinnedAndFloor(unittest.TestCase):
    """C2: pins and latest-N floor survive even with zero counts."""

    def test_zero_counts_keep_only_latest_floor(self):
        arts = [art(f"a{i}", hours_ago(i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(set(plan.keep), {"a0", "a1"})
        self.assertEqual(set(plan.prune), {"a2", "a3", "a4"})
        self.assertEqual(plan.reasons["a0"], ("latest",))

    def test_default_policy_keeps_single_newest(self):
        arts = [art("old", hours_ago(50)), art("new", hours_ago(1))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep, ("new",))
        self.assertEqual(plan.prune, ("old",))

    def test_zero_floor_and_zero_counts_prunes_everything_unpinned(self):
        arts = [art("a", hours_ago(1)), art("b", hours_ago(2))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(set(plan.prune), {"a", "b"})

    def test_pinned_survives_zero_counts(self):
        arts = [art("old-pin", hours_ago(500)), art("x", hours_ago(1)), art("y", hours_ago(2))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1), pinned=["old-pin"])
        self.assertIn("old-pin", plan.keep)
        self.assertNotIn("old-pin", plan.prune)
        self.assertEqual(plan.reasons["old-pin"], ("pinned",))
        self.assertEqual(set(plan.prune), {"y"})

    def test_pinned_overrides_tiers_and_is_recorded_as_reason(self):
        arts = [art("p", datetime(2024, 1, 1, tzinfo=UTC)), art("new", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0, monthly=1), pinned={"p"})
        self.assertEqual(plan.keep, ("p", "new"))
        self.assertEqual(plan.reasons["p"], ("pinned",))

    def test_unknown_pin_is_ignored(self):
        arts = [art("a", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1), pinned=["ghost"])
        self.assertEqual(plan.keep, ("a",))
        self.assertEqual(plan.prune, ())

    def test_no_pinned_artifact_ever_marked_for_deletion(self):
        arts = [art(f"n{i}", hours_ago(i * 7)) for i in range(40)]
        pins = {"n3", "n17", "n39"}
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=5, daily=5, weekly=5, monthly=5, min_latest=2),
            RetentionPolicy(hourly=100, min_latest=0),
        ):
            plan = plan_retention(arts, policy, pinned=pins)
            self.assertFalse(pins & set(plan.prune), policy)
            self.assertTrue(pins <= set(plan.keep), policy)

    def test_latest_floor_protects_newest_even_when_older_than_all_buckets(self):
        arts = [art("only", datetime(2020, 1, 1, tzinfo=UTC))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.keep, ("only",))


class TestReclamation(unittest.TestCase):
    """C3: reclaimed bytes accounting and protection invariants."""

    def test_reclaimed_bytes_sums_only_pruned_sizes(self):
        arts = [
            art("keep-new", hours_ago(1), size=1000),
            art("prune-a", hours_ago(30), size=250),
            art("prune-b", hours_ago(60), size=750),
            art("pinned-old", hours_ago(900), size=4000),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1), pinned=["pinned-old"])
        self.assertEqual(set(plan.prune), {"prune-a", "prune-b"})
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.kept_bytes, 5000)

    def test_reclaimed_plus_kept_equals_total(self):
        arts = [art(f"a{i}", hours_ago(i * 5), size=i * 11) for i in range(12)]
        total = sum(a.size_bytes for a in arts)
        plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=2, min_latest=2))
        self.assertEqual(plan.reclaimed_bytes + plan.kept_bytes, total)

    def test_nothing_pruned_means_zero_reclaimed(self):
        arts = [art("a", BASE, size=123)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_zero_size_artifacts_reclaim_nothing(self):
        arts = [art("a", hours_ago(1)), art("b", hours_ago(9))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.prune, ("b",))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", BASE, size=-1)

    def test_inputs_not_mutated_and_duplicates_rejected(self):
        arts = [art("a", BASE, 5), art("a", hours_ago(1), 5)]
        with self.assertRaises(ValueError):
            plan_retention(arts, RetentionPolicy())
        good = [art("b", BASE, 5), art("c", hours_ago(1), 7)]
        snapshot = list(good)
        plan_retention(good, RetentionPolicy(min_latest=1), pinned=["c"])
        self.assertEqual(good, snapshot)

    def test_invalid_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=True)


if __name__ == "__main__":
    unittest.main()
