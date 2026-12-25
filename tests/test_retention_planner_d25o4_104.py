import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_104 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, stamp, size=100, pinned=False):
    return Artifact(name=name, created_at=stamp, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


class TestTimezoneHandling(unittest.TestCase):
    def test_offset_timestamp_is_bucketed_in_utc(self):
        # 2024-03-01 00:30 +02:00 is 2024-02-29 22:30 UTC, so it shares the
        # Feb 29 daily bucket with the 12:00 UTC artifact.
        tz2 = timezone(timedelta(hours=2))
        a = art("local", datetime(2024, 3, 1, 0, 30, tzinfo=tz2))
        b = art("noon", datetime(2024, 2, 29, 12, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), {"local"})
        self.assertEqual(names(plan.prune), {"noon"})

    def test_naive_timestamp_is_rejected(self):
        naive = art("naive", datetime(2024, 1, 1, 0, 0))
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy(daily=1))

    def test_ordering_uses_instant_not_wall_clock(self):
        # 2024-05-01 20:00 -05:00 is 2024-05-02 01:00 UTC, which is later than
        # 2024-05-01 02:00 UTC even though its wall-clock reading is earlier.
        tz5 = timezone(timedelta(hours=-5))
        wall_clock_later = art("offset", datetime(2024, 5, 1, 20, 0, tzinfo=tz5))
        utc_later = art("utc", datetime(2024, 5, 1, 2, 0, tzinfo=UTC))
        plan = plan_retention([wall_clock_later, utc_later], RetentionPolicy(latest_min=2))
        self.assertEqual([a.name for a in plan.keep], ["offset", "utc"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self):
        arts = [
            art("h09", datetime(2024, 6, 1, 9, 59, tzinfo=UTC)),
            art("h10a", datetime(2024, 6, 1, 10, 0, tzinfo=UTC)),
            art("h10b", datetime(2024, 6, 1, 10, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        # Newest per hour: h10b (10:xx) and h09 (09:xx); h10a is superseded.
        self.assertEqual(names(plan.keep), {"h10b", "h09"})
        self.assertEqual(names(plan.prune), {"h10a"})

    def test_daily_boundary_at_utc_midnight(self):
        arts = [
            art("d1", datetime(2024, 6, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2", datetime(2024, 6, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), {"d1", "d2"})
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), {"d2"})

    def test_weekly_boundary_uses_iso_monday_start(self):
        # 2024-01-07 is a Sunday (ISO week 1); 2024-01-08 is Monday (week 2).
        arts = [
            art("sun", datetime(2024, 1, 7, 23, 59, tzinfo=UTC)),
            art("mon", datetime(2024, 1, 8, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), {"sun", "mon"})
        plan = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(names(plan.keep), {"mon"})

    def test_monthly_boundary(self):
        arts = [
            art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb01", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), {"jan31", "feb01"})
        plan = plan_retention(arts, RetentionPolicy(monthly=1))
        self.assertEqual(names(plan.keep), {"feb01"})

    def test_bucket_count_limits_distinct_buckets_not_artifacts(self):
        # Three artifacts on one day; daily=1 keeps only the newest.
        arts = [
            art("a", datetime(2024, 4, 4, 1, 0, tzinfo=UTC)),
            art("b", datetime(2024, 4, 4, 2, 0, tzinfo=UTC)),
            art("c", datetime(2024, 4, 4, 3, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), {"c"})
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_gfs_tiers_combine(self):
        base = datetime(2024, 6, 30, 12, 0, tzinfo=UTC)
        arts = [
            art(f"a{i}", base - timedelta(hours=i)) for i in range(0, 48)
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=2))
        # Hourly: a0, a1, a2 (newest 3 hours). Daily: newest of June 30 is a0;
        # newest of June 29 is a13 (23:00 UTC), the second daily bucket.
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2", "a13"})


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("new", datetime(2024, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(names(plan.prune), {"new"})

    def test_latest_min_floor_with_zero_counts(self):
        arts = [
            art(f"a{i}", datetime(2024, 1, 1 + i, tzinfo=UTC)) for i in range(5)
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_min=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(names(plan.prune), {"a0", "a1", "a2"})

    def test_latest_min_larger_than_population(self):
        arts = [art("only", datetime(2024, 1, 1, tzinfo=UTC))]
        plan = plan_retention(arts, RetentionPolicy(latest_min=10))
        self.assertEqual(names(plan.keep), {"only"})
        self.assertEqual(plan.prune, ())

    def test_pinned_is_never_pruned_across_policies(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art(f"p{i}", base + timedelta(hours=i * 7), pinned=(i % 3 == 0))
            for i in range(30)
        ]
        policies = [
            RetentionPolicy(),
            RetentionPolicy(hourly=1),
            RetentionPolicy(daily=1, weekly=1, monthly=1),
            RetentionPolicy(latest_min=1),
        ]
        for policy in policies:
            plan = plan_retention(arts, policy)
            pinned = {a.name for a in arts if a.pinned}
            self.assertTrue(pinned <= names(plan.keep))
            self.assertFalse(pinned & names(plan.prune))

    def test_pinned_does_not_consume_bucket_slot_incorrectly(self):
        # Pinned artifact is kept; bucket logic still keeps the newest unpinned
        # artifact of the most recent day.
        arts = [
            art("pinned", datetime(2024, 3, 2, 8, tzinfo=UTC), pinned=True),
            art("day2", datetime(2024, 3, 2, 9, tzinfo=UTC)),
            art("day1", datetime(2024, 3, 1, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), {"pinned", "day2"})
        self.assertEqual(names(plan.prune), {"day1"})


class TestReclamationAndValidation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("keep", datetime(2024, 1, 3, tzinfo=UTC), size=1000),
            art("p1", datetime(2024, 1, 2, tzinfo=UTC), size=250),
            art("p2", datetime(2024, 1, 1, tzinfo=UTC), size=750, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_min=1))
        self.assertEqual(names(plan.keep), {"keep", "p2"})
        self.assertEqual(plan.reclaimed_bytes, 250)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self):
        arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC), size=10)]
        plan = plan_retention(arts, RetentionPolicy(latest_min=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_keep_and_prune_partition_input(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"x{i}", base + timedelta(days=i), size=i) for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, weekly=2, monthly=1))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(arts))
        self.assertEqual(names(plan.keep) & names(plan.prune), set())
        self.assertEqual(
            plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune)
        )

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self):
        bad = art("bad", datetime(2024, 1, 1, tzinfo=UTC), size=-5)
        with self.assertRaises(ValueError):
            plan_retention([bad], RetentionPolicy(daily=1))

    def test_duplicate_names_rejected(self):
        a = art("same", datetime(2024, 1, 1, tzinfo=UTC))
        b = art("same", datetime(2024, 1, 2, tzinfo=UTC))
        with self.assertRaises(ValueError):
            plan_retention([a, b], RetentionPolicy(daily=1))


if __name__ == "__main__":
    unittest.main()
