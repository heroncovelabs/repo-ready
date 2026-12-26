import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_052 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("h0", BASE + timedelta(minutes=30)),  # 12:30
            art("h0-old", BASE),                      # 12:00, same hour as h0
            art("h1", BASE - timedelta(hours=1)),     # 11:00
            art("h2", BASE - timedelta(hours=2)),     # 10:00
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_n=1))
        self.assertEqual(names(plan.keep), {"h0", "h1"})
        self.assertEqual(names(plan.prune), {"h0-old", "h2"})

    def test_daily_keeps_newest_per_day(self):
        arts = [art(f"d{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, latest_n=1))
        self.assertEqual(names(plan.keep), {"d0", "d1", "d2"})
        self.assertEqual(names(plan.prune), {"d3", "d4"})

    def test_weekly_uses_iso_weeks(self):
        # 2024-03-18 (Mon) and 2024-03-24 (Sun) share an ISO week; 2024-03-25 (Mon) does not.
        arts = [
            art("sun", datetime(2024, 3, 24, 10, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 18, 10, tzinfo=UTC)),
            art("next-mon", datetime(2024, 3, 25, 10, tzinfo=UTC)),
            art("prev", datetime(2024, 3, 10, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_n=1))
        self.assertEqual(names(plan.keep), {"sun", "next-mon"})
        self.assertEqual(names(plan.prune), {"mon", "prev"})

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("mar", datetime(2024, 3, 2, tzinfo=UTC)),
            art("mar-late", datetime(2024, 3, 30, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 28, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_n=1))
        self.assertEqual(names(plan.keep), {"mar-late", "feb"})
        self.assertEqual(names(plan.prune), {"mar", "jan"})

    def test_granularities_combine_as_union(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(3)]
        arts.append(art("old-day", BASE - timedelta(days=10)))
        plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=2, latest_n=1))
        self.assertIn("old-day", names(plan.keep))
        self.assertEqual(plan.reasons["old-day"], ("daily",))
        self.assertEqual(plan.reasons["a0"], ("daily", "hourly", "latest"))

    def test_zero_counts_disable_gfs_but_keep_latest_floor(self):
        arts = [art(f"x{i}", BASE - timedelta(days=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=2))
        self.assertEqual(names(plan.keep), {"x0", "x1"})
        self.assertEqual(names(plan.prune), {"x2", "x3"})

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestTimezoneHandling(unittest.TestCase):
    def test_aware_non_utc_timestamp_normalised_to_utc(self):
        tz_plus2 = timezone(timedelta(hours=2))
        a = art("a", datetime(2024, 3, 15, 1, 30, tzinfo=tz_plus2))
        self.assertEqual(a.created_at, datetime(2024, 3, 14, 23, 30, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 3, 15, 12, 0))

    def test_buckets_use_utc_not_local_day(self):
        # 2024-03-14 23:30 UTC and 2024-03-15 00:30 UTC are different UTC days,
        # even though in UTC+2 they fall on the same local day (03-15 01:30 / 02:30).
        tz_plus2 = timezone(timedelta(hours=2))
        early = art("early", datetime(2024, 3, 15, 1, 30, tzinfo=tz_plus2))  # 03-14 23:30Z
        late = art("late", datetime(2024, 3, 15, 2, 30, tzinfo=tz_plus2))    # 03-15 00:30Z
        plan = plan_retention([early, late], RetentionPolicy(daily=2, latest_n=1))
        self.assertEqual(names(plan.keep), {"late", "early"})
        self.assertEqual(plan.reasons["early"], ("daily",))

    def test_same_instant_in_different_zones_is_equal(self):
        a = art("a", datetime(2024, 3, 15, 12, tzinfo=UTC))
        b = art("b", datetime(2024, 3, 15, 14, tzinfo=timezone(timedelta(hours=2))))
        self.assertEqual(a.created_at, b.created_at)


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_separates_buckets(self):
        arts = [
            art("end-of-hour", datetime(2024, 3, 15, 12, 59, 59, tzinfo=UTC)),
            art("start-of-hour", datetime(2024, 3, 15, 13, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_n=1))
        self.assertEqual(names(plan.keep), {"start-of-hour", "end-of-hour"})

    def test_day_boundary_at_utc_midnight(self):
        arts = [
            art("just-before", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2024, 3, 15, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_n=1))
        self.assertEqual(names(plan.keep), {"midnight"})
        self.assertEqual(names(plan.prune), {"just-before"})

    def test_week_boundary_year_crossing(self):
        # 2024-12-30 (Mon) starts ISO week 2025-W01; 2024-12-29 (Sun) is in 2024-W52.
        arts = [
            art("w01-mon", datetime(2024, 12, 30, tzinfo=UTC)),
            art("w52-sun", datetime(2024, 12, 29, 23, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_n=1))
        self.assertEqual(names(plan.keep), {"w01-mon", "w52-sun"})
        # With a single weekly slot, the older ISO week is pruned.
        plan = plan_retention(arts, RetentionPolicy(weekly=1, latest_n=1))
        self.assertEqual(names(plan.prune), {"w52-sun"})

    def test_month_boundary_year_crossing(self):
        arts = [
            art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_n=1))
        self.assertEqual(names(plan.keep), {"jan", "dec"})
        plan = plan_retention(arts, RetentionPolicy(monthly=1, latest_n=1))
        self.assertEqual(names(plan.prune), {"dec"})

    def test_bucket_count_limits_distinct_buckets_not_artifacts(self):
        arts = [art(f"m{i}", BASE - timedelta(minutes=i)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, latest_n=1))
        self.assertEqual(names(plan.keep), {"m0"})
        self.assertEqual(len(plan.prune), 9)


class TestPinnedAndSafetyFloor(unittest.TestCase):
    def test_pinned_kept_when_all_counts_zero(self):
        arts = [
            art("new", BASE),
            art("old-pin", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_n=1))
        self.assertIn("old-pin", names(plan.keep))
        self.assertEqual(plan.reasons["old-pin"], ("pinned",))
        self.assertEqual(names(plan.prune), {"old"})

    def test_pinned_overrides_retention_counts(self):
        arts = [art(f"p{i}", BASE - timedelta(days=i), pinned=(i == 4)) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_n=1))
        self.assertEqual(names(plan.keep), {"p0", "p1", "p4"})
        self.assertEqual(names(plan.prune), {"p2", "p3", "p5"})

    def test_pinned_is_never_pruned_even_when_newer_bucket_member_exists(self):
        arts = [
            art("newer", BASE),
            art("older-pinned", BASE - timedelta(minutes=5), pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, latest_n=1))
        self.assertIn("older-pinned", names(plan.keep))
        self.assertNotIn("older-pinned", names(plan.prune))

    def test_latest_floor_protects_newest_even_with_zero_counts(self):
        arts = [art(f"f{i}", BASE - timedelta(days=i * 100)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=3))
        self.assertEqual(names(plan.keep), {"f0", "f1", "f2"})
        self.assertEqual(plan.reasons["f0"], ("latest",))

    def test_latest_floor_default_keeps_single_newest(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=9))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a"})

    def test_pinned_and_protected_never_in_prune(self):
        arts = [art(f"z{i}", BASE - timedelta(hours=i * 7), pinned=(i % 3 == 0)) for i in range(12)]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, latest_n=2))
        pruned = names(plan.prune)
        for a in arts:
            if a.pinned:
                self.assertNotIn(a.name, pruned)
        self.assertNotIn("z0", pruned)
        self.assertNotIn("z1", pruned)
        self.assertEqual(names(plan.keep) | pruned, names(arts))
        self.assertFalse(names(plan.keep) & pruned)


class TestByteReclamationAndValidation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("keep-new", BASE, size=1_000),
            art("prune-a", BASE - timedelta(days=5), size=2_500),
            art("prune-b", BASE - timedelta(days=6), size=4_000),
            art("pinned-old", BASE - timedelta(days=50), size=9_999, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_n=1))
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self):
        arts = [art("a", BASE, size=10), art("b", BASE - timedelta(days=1), size=20)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_n=1))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_reclaimed_plus_kept_bytes_equals_total(self):
        arts = [art(f"s{i}", BASE - timedelta(days=i), size=(i + 1) * 100) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_n=1))
        kept_bytes = sum(a.size_bytes for a in plan.keep)
        self.assertEqual(kept_bytes + plan.reclaimed_bytes, sum(a.size_bytes for a in arts))

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", BASE, size=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("dup", BASE), art("dup", BASE - timedelta(days=1))], RetentionPolicy())

    def test_negative_retention_count_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_latest_n_below_one_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(latest_n=0)


if __name__ == "__main__":
    unittest.main()
