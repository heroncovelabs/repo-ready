import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_140 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("h12-late", datetime(2024, 3, 15, 12, 45, tzinfo=UTC)),
            art("h12-early", datetime(2024, 3, 15, 12, 0, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 15, 11, 15, tzinfo=UTC)),
            art("h10", datetime(2024, 3, 15, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h12-late", "h11"})
        self.assertEqual(names(plan.prune), {"h12-early", "h10"})

    def test_daily_keeps_newest_per_day(self):
        arts = [
            art("d15", BASE),
            art("d15-early", datetime(2024, 3, 15, 1, tzinfo=UTC)),
            art("d14", datetime(2024, 3, 14, 23, tzinfo=UTC)),
            art("d13", datetime(2024, 3, 13, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d15", "d14"})

    def test_weekly_keeps_newest_per_iso_week(self):
        # 2024-03-11 (Mon) and 2024-03-17 (Sun) share ISO week 11.
        arts = [
            art("sun-w11", datetime(2024, 3, 17, 8, tzinfo=UTC)),
            art("mon-w11", datetime(2024, 3, 11, 8, tzinfo=UTC)),
            art("sun-w10", datetime(2024, 3, 10, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun-w11", "sun-w10"})

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("mar", datetime(2024, 3, 2, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("feb-early", datetime(2024, 2, 1, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 31, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb"})

    def test_tiers_union(self):
        arts = [
            art("a", BASE),
            art("b", BASE - timedelta(hours=1)),
            art("c", BASE - timedelta(days=1)),
            art("d", BASE - timedelta(days=40)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=2, monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b", "c", "d"})
        self.assertEqual(plan.prune, ())

    def test_keep_and_prune_partition_input(self):
        arts = [art(f"x{i}", BASE - timedelta(hours=i)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(hourly=3, min_latest=0))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(arts))
        self.assertEqual(names(plan.keep) & names(plan.prune), set())


class TestTimezoneAndBoundaries(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 3, 15, 12))

    def test_non_utc_aware_timestamp_normalised_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        a = art("tz", datetime(2024, 3, 15, 14, 0, tzinfo=plus_two))
        self.assertEqual(a.created_at, datetime(2024, 3, 15, 12, 0, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_hour_bucket_uses_utc_not_local_offset(self):
        # 2024-03-15 23:30 UTC equals 2024-03-16 01:30 at UTC+2: same UTC day.
        plus_two = timezone(timedelta(hours=2))
        later = art("later", datetime(2024, 3, 16, 1, 30, tzinfo=plus_two))
        earlier = art("earlier", datetime(2024, 3, 15, 23, 0, tzinfo=UTC))
        plan = plan_retention([later, earlier], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"later"})

    def test_day_boundary_at_utc_midnight(self):
        arts = [
            art("just-after", datetime(2024, 3, 16, 0, 0, 1, tzinfo=UTC)),
            art("just-before", datetime(2024, 3, 15, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"just-after", "just-before"})
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"just-after"})

    def test_week_boundary_iso_monday(self):
        # Sunday 2024-03-17 23:59 and Monday 2024-03-18 00:00 are different ISO weeks.
        arts = [
            art("mon", datetime(2024, 3, 18, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2024, 3, 17, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon"})

    def test_month_boundary_at_utc_month_end(self):
        arts = [
            art("apr1", datetime(2024, 4, 1, 0, 0, tzinfo=UTC)),
            art("mar31", datetime(2024, 3, 31, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"apr1", "mar31"})
        plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"apr1"})


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("old-pin", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"old-pin"})
        self.assertEqual(names(plan.prune), {"new", "old"})
        self.assertEqual(plan.reasons["old-pin"], "pinned")

    def test_pinned_does_not_consume_bucket_slot(self):
        arts = [
            art("pinned-new", datetime(2024, 3, 15, 12, 30, tzinfo=UTC), pinned=True),
            art("unpinned-same-hour", datetime(2024, 3, 15, 12, 0, tzinfo=UTC)),
            art("prev-hour", datetime(2024, 3, 15, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"pinned-new", "unpinned-same-hour"})
        self.assertEqual(names(plan.prune), {"prev-hour"})

    def test_latest_floor_kept_with_zero_counts(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2"})
        self.assertEqual(plan.reasons["a0"], "latest-floor")

    def test_default_floor_keeps_single_latest(self):
        arts = [art("n", BASE), art("o", BASE - timedelta(days=9))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"n"})

    def test_floor_larger_than_input(self):
        arts = [art("only", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), {"only"})
        self.assertEqual(plan.prune, ())

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(hourly=5, min_latest=2))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_protected_never_in_prune(self):
        arts = [art(f"p{i}", BASE - timedelta(days=i), pinned=(i % 3 == 0)) for i in range(12)]
        plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=1, min_latest=2))
        protected = {a.name for a in arts if a.pinned} | {"p0", "p1"}
        self.assertTrue(protected <= names(plan.keep))
        self.assertEqual(names(plan.prune) & protected, set())


class TestReclamationAndValidation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("keep", BASE, size=1000),
            art("pin", BASE - timedelta(days=5), size=5000, pinned=True),
            art("gone1", BASE - timedelta(days=6), size=250),
            art("gone2", BASE - timedelta(days=7), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), {"gone1", "gone2"})
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self):
        arts = [art("a", BASE, size=42)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_reclaimed_bytes_excludes_pinned_size(self):
        arts = [
            art("new", BASE, size=1),
            art("pinned-big", BASE - timedelta(days=30), size=10**9, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", BASE, size=-1)

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("dup", BASE), art("dup", BASE)], RetentionPolicy())

    def test_reasons_cover_every_artifact(self):
        arts = [art(f"r{i}", BASE - timedelta(hours=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=1))
        self.assertEqual(set(plan.reasons), names(arts))
        for a in plan.prune:
            self.assertEqual(plan.reasons[a.name], "pruned")


if __name__ == "__main__":
    unittest.main()
