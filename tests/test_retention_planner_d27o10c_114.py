import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_114 import (
    Artifact,
    RetentionError,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


class TimezoneTests(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2024, 1, 1, 12, 0))

    def test_aware_non_utc_timestamp_normalised_to_utc_buckets(self):
        # 2024-03-10 23:30 at UTC-5 is 2024-03-11 04:30 UTC: same day as the UTC artifact below.
        est = timezone(timedelta(hours=-5))
        a = art("est", datetime(2024, 3, 10, 23, 30, tzinfo=est))
        b = art("utc", datetime(2024, 3, 11, 1, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
        # Both fall on UTC day 2024-03-11, so only the newest (utc 01:00 vs est 04:30) survives.
        self.assertEqual(names(plan.keep), {"est"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_newest_ordering_uses_real_instant_not_wall_clock(self):
        # 10:00 at UTC+2 (08:00 UTC) is older than 09:00 UTC.
        plus2 = timezone(timedelta(hours=2))
        older = art("older", datetime(2024, 5, 1, 10, 0, tzinfo=plus2))
        newer = art("newer", datetime(2024, 5, 1, 9, 0, tzinfo=UTC))
        plan = plan_retention([older, newer], RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), {"newer"})


class BucketTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour_bucket(self):
        base = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
        arts = [
            art("h10a", base),
            art("h10b", base + timedelta(minutes=30)),
            art("h09", base - timedelta(hours=1)),
            art("h08", base - timedelta(hours=2)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h10b", "h09"})
        self.assertEqual(names(plan.prune), {"h10a", "h08"})

    def test_hour_boundary_23_59_and_00_00_are_different_buckets(self):
        arts = [
            art("late", datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"late", "early"})

    def test_daily_boundary_midnight_utc(self):
        arts = [
            art("d1_2359", datetime(2024, 1, 1, 23, 59, tzinfo=UTC)),
            art("d2_0000", datetime(2024, 1, 2, 0, 0, tzinfo=UTC)),
            art("d2_0100", datetime(2024, 1, 2, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"d2_0100"})
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d1_2359", "d2_0100"})

    def test_weekly_uses_iso_weeks_starting_monday(self):
        # 2024-01-07 is Sunday (ISO week 1 of 2024), 2024-01-08 is Monday (week 2).
        arts = [
            art("sun", datetime(2024, 1, 7, 12, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 1, 8, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon"})
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})

    def test_weekly_iso_year_boundary(self):
        # 2025-12-31 belongs to ISO week 1 of 2026; 2025-12-28 belongs to week 52 of 2025.
        arts = [
            art("w52", datetime(2025, 12, 28, 6, 0, tzinfo=UTC)),
            art("w1", datetime(2025, 12, 31, 6, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"w52", "w1"})

    def test_monthly_boundary_and_leap_day(self):
        arts = [
            art("jan31", datetime(2024, 1, 31, 23, 0, tzinfo=UTC)),
            art("feb29", datetime(2024, 2, 29, 12, 0, tzinfo=UTC)),
            art("mar01", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"feb29", "mar01"})
        self.assertEqual(names(plan.prune), {"jan31"})

    def test_gaps_do_not_consume_bucket_slots(self):
        arts = [
            art("a", datetime(2024, 1, 1, tzinfo=UTC)),
            art("b", datetime(2024, 1, 20, tzinfo=UTC)),
        ]
        # Two daily slots: both artifacts are on distinct days with nothing between them.
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})

    def test_union_of_granularities(self):
        arts = [
            art("m1", datetime(2024, 1, 15, tzinfo=UTC)),
            art("m2", datetime(2024, 2, 15, tzinfo=UTC)),
            art("m3", datetime(2024, 3, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"m2", "m3"})


class PinAndFloorTests(unittest.TestCase):
    def test_zero_policy_keeps_only_latest_floor(self):
        arts = [art(f"a{i}", datetime(2024, 1, i + 1, tzinfo=UTC)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(names(plan.prune), {"a0", "a1", "a2"})

    def test_zero_policy_zero_floor_prunes_everything_unpinned(self):
        arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC)), art("b", datetime(2024, 1, 2, tzinfo=UTC))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), set())
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_pinned_overrides_zero_counts_and_floor(self):
        arts = [
            art("old_pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("old", datetime(2020, 1, 2, tzinfo=UTC)),
            art("new", datetime(2024, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"old_pin"})
        self.assertEqual(names(plan.prune), {"old", "new"})
        decision = {d.artifact.name: d for d in plan.decisions}
        self.assertEqual(decision["old_pin"].reasons, ("pinned",))

    def test_pinned_artifact_is_never_pruned_under_any_policy(self):
        arts = [art(f"p{i}", datetime(2024, 1, i + 1, tzinfo=UTC), pinned=(i == 0)) for i in range(10)]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=0),
            RetentionPolicy(min_latest=10),
        ):
            plan = plan_retention(arts, policy)
            self.assertIn("p0", names(plan.keep))
            self.assertNotIn("p0", names(plan.prune))

    def test_latest_floor_is_protected_even_when_buckets_would_prune(self):
        arts = [
            art("x1", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
            art("x2", datetime(2024, 1, 1, 0, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=2))
        self.assertEqual(names(plan.prune), set())
        for d in plan.decisions:
            self.assertTrue(d.keep)
            self.assertIn("latest", d.reasons)

    def test_negative_or_non_int_policy_rejected(self):
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(RetentionError):
            RetentionPolicy(weekly=1.5)
        with self.assertRaises(RetentionError):
            RetentionPolicy(min_latest=True)

    def test_duplicate_names_rejected(self):
        ts = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([art("dup", ts), art("dup", ts)], RetentionPolicy())


class ReclaimTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_only_pruned(self):
        arts = [
            art("a", datetime(2024, 1, 1, tzinfo=UTC), size=1000),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), size=250),
            art("c", datetime(2024, 1, 3, tzinfo=UTC), size=4000),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), {"a", "b"})
        self.assertEqual(plan.reclaimed_bytes, 1250)
        self.assertEqual(plan.kept_bytes, 4000)
        self.assertEqual(plan.reclaimed_bytes + plan.kept_bytes, 5250)

    def test_pinned_bytes_are_not_reclaimed(self):
        arts = [
            art("pin", datetime(2020, 1, 1, tzinfo=UTC), size=9999, pinned=True),
            art("old", datetime(2020, 1, 2, tzinfo=UTC), size=5),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_nothing_to_prune_reclaims_zero(self):
        plan = plan_retention([art("a", datetime(2024, 1, 1, tzinfo=UTC), size=10)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(RetentionError):
            art("neg", datetime(2024, 1, 1, tzinfo=UTC), size=-1)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
