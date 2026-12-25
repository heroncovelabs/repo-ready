import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_104 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


class TimezoneTests(unittest.TestCase):
    def test_aware_non_utc_timestamp_is_normalised_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        a = art("a", datetime(2024, 5, 1, 12, 30, tzinfo=plus_two))
        self.assertEqual(a.created_at, datetime(2024, 5, 1, 10, 30, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 5, 1, 12, 0))

    def test_hour_bucket_uses_utc_not_local_day(self):
        # 23:30 UTC and 00:30 UTC next day are different UTC days, even though
        # in UTC-5 both fall on the same local day.
        tz = timezone(timedelta(hours=-5))
        arts = [
            art("late", datetime(2024, 5, 1, 23, 30, tzinfo=UTC)),
            art("early", datetime(2024, 5, 2, 0, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_min=0))
        self.assertEqual(names(plan.keep), {"late", "early"})
        # Same instants expressed in a local zone must give the same answer.
        local = [dataclasses.replace(a, created_at=a.created_at.astimezone(tz)) for a in arts]
        plan_local = plan_retention(local, RetentionPolicy(daily=2, latest_min=0))
        self.assertEqual(names(plan_local.keep), {"late", "early"})


class BucketBoundaryTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour_bucket(self):
        base = datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
        arts = [
            art("h10-00", base),
            art("h10-59", base + timedelta(minutes=59)),
            art("h09-30", base - timedelta(minutes=30)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_min=0))
        self.assertEqual(names(plan.keep), {"h10-59", "h09-30"})
        self.assertEqual(names(plan.prune), {"h10-00"})

    def test_hourly_boundary_at_exact_hour_starts_new_bucket(self):
        arts = [
            art("x", datetime(2024, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("y", datetime(2024, 5, 1, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_min=0))
        self.assertEqual(names(plan.keep), {"x", "y"})

    def test_daily_boundary_at_midnight_utc(self):
        arts = [
            art("d1", datetime(2024, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2", datetime(2024, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_min=0))
        self.assertEqual(names(plan.keep), {"d1", "d2"})
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_min=0))
        self.assertEqual(names(plan.keep), {"d2"})

    def test_weekly_uses_iso_monday_start(self):
        # 2024-05-05 is a Sunday (ISO week 18), 2024-05-06 is Monday (week 19).
        arts = [
            art("sun", datetime(2024, 5, 5, 12, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 5, 6, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_min=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})
        plan = plan_retention(arts, RetentionPolicy(weekly=1, latest_min=0))
        self.assertEqual(names(plan.keep), {"mon"})

    def test_monthly_boundary_and_year_rollover(self):
        arts = [
            art("dec", datetime(2023, 12, 31, 23, 0, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
            art("jan-late", datetime(2024, 1, 31, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_min=0))
        self.assertEqual(names(plan.keep), {"jan-late", "dec"})
        self.assertEqual(names(plan.prune), {"jan"})

    def test_tier_counts_classify_keep_vs_prune(self):
        # One artifact per day for 10 days, daily=3 keeps the three newest.
        base = datetime(2024, 5, 1, 12, 0, tzinfo=UTC)
        arts = [art(f"d{i}", base + timedelta(days=i)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, latest_min=0))
        self.assertEqual(names(plan.keep), {"d9", "d8", "d7"})
        self.assertEqual(len(plan.prune), 7)
        self.assertEqual(plan.reasons["d9"], ("daily",))


class PinnedAndFloorTests(unittest.TestCase):
    def test_pinned_artifact_kept_when_all_counts_zero(self):
        arts = [
            art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("old", datetime(2020, 1, 2, tzinfo=UTC)),
            art("new", datetime(2024, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_min=0))
        self.assertIn("old-pinned", names(plan.keep))
        self.assertEqual(names(plan.prune), {"old", "new"})
        self.assertIn("pinned", plan.reasons["old-pinned"])

    def test_pinned_does_not_consume_tier_slots(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [
            art("pin", base + timedelta(days=5), pinned=True),
            art("d1", base + timedelta(days=1)),
            art("d0", base),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_min=0))
        self.assertEqual(names(plan.keep), {"pin", "d1"})
        self.assertEqual(names(plan.prune), {"d0"})

    def test_latest_floor_kept_when_counts_are_zero(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i), size=10) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(latest_min=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_floor_keeps_newest_single_artifact(self):
        arts = [
            art("old", datetime(2020, 1, 1, tzinfo=UTC)),
            art("new", datetime(2021, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_no_pinned_or_protected_artifact_is_ever_pruned(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [
            art(f"p{i}", base - timedelta(days=i * 30), size=1 + i, pinned=(i % 3 == 0))
            for i in range(12)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(latest_min=3),
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, latest_min=0),
            RetentionPolicy(monthly=50, latest_min=5),
        ):
            plan = plan_retention(arts, policy)
            prunable_names = names(plan.prune)
            for a in arts:
                if a.pinned:
                    self.assertNotIn(a.name, prunable_names)
            newest = sorted(arts, key=lambda a: a.created_at, reverse=True)
            for a in newest[: policy.latest_min]:
                self.assertNotIn(a.name, prunable_names)


class ReclamationTests(unittest.TestCase):
    def test_reclaimed_bytes_is_sum_of_pruned_sizes(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [
            art("keep", base + timedelta(days=2), size=1000),
            art("prune1", base + timedelta(days=1), size=250),
            art("prune2", base, size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_min=0))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(names(plan.prune), {"prune1", "prune2"})

    def test_pinned_bytes_are_not_reclaimed(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [
            art("pinned", base, size=5000, pinned=True),
            art("old", base - timedelta(days=1), size=300),
            art("new", base + timedelta(days=1), size=100),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_min=1))
        self.assertEqual(plan.reclaimed_bytes, 300)

    def test_nothing_pruned_reclaims_zero(self):
        arts = [art("only", datetime(2024, 5, 1, tzinfo=UTC), size=42)]
        plan = plan_retention(arts, RetentionPolicy(latest_min=1))
        self.assertIsInstance(plan, RetentionPlan)
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class ValidationTests(unittest.TestCase):
    def test_duplicate_names_rejected(self):
        t = datetime(2024, 5, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", t), art("a", t)], RetentionPolicy())

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 5, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
