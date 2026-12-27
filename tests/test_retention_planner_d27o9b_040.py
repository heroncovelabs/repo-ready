import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_040 import (
    Artifact,
    ProtectedDeletionError,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


def art(name, when, size=10, pinned=False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_recent_hour(self):
        arts = [
            art("a", utc(2024, 1, 1, 10, 5)),
            art("b", utc(2024, 1, 1, 10, 50)),
            art("c", utc(2024, 1, 1, 11, 0)),
            art("d", utc(2024, 1, 1, 9, 30)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(plan.keep, ("b", "c"))
        self.assertEqual(plan.prune, ("d", "a"))

    def test_daily_keeps_newest_per_recent_day(self):
        arts = [
            art("d1a", utc(2024, 3, 1, 1)),
            art("d1b", utc(2024, 3, 1, 23)),
            art("d2", utc(2024, 3, 2, 12)),
            art("d3", utc(2024, 3, 3, 12)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(plan.keep, ("d2", "d3"))
        self.assertEqual(plan.prune, ("d1a", "d1b"))

    def test_weekly_keeps_newest_per_recent_iso_week(self):
        # 2024-01-01 is a Monday; 2024-01-07 is Sunday of the same ISO week.
        arts = [
            art("w1-mon", utc(2024, 1, 1)),
            art("w1-sun", utc(2024, 1, 7, 23, 59)),
            art("w2-mon", utc(2024, 1, 8)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(plan.keep, ("w2-mon",))
        plan = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(plan.keep, ("w1-sun", "w2-mon"))
        self.assertEqual(plan.prune, ("w1-mon",))

    def test_monthly_keeps_newest_per_recent_month(self):
        arts = [
            art("dec-2023", utc(2023, 12, 31, 22)),
            art("jan-a", utc(2024, 1, 1)),
            art("jan-b", utc(2024, 1, 31, 23)),
            art("feb", utc(2024, 2, 15)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(plan.keep, ("jan-b", "feb"))
        self.assertEqual(plan.prune, ("dec-2023", "jan-a"))

    def test_counts_combine_as_union(self):
        arts = [art(f"x{i}", utc(2024, 1, 1) + timedelta(hours=i)) for i in range(48)]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=1))
        # Two newest hours plus the newest artifact of the single newest day.
        self.assertEqual(plan.keep, ("x46", "x47"))
        self.assertEqual(len(plan.prune), 46)


class TestTimezones(unittest.TestCase):
    def test_non_utc_offset_is_normalised_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        a = Artifact("a", datetime(2024, 5, 1, 1, 30, tzinfo=plus_two))
        self.assertEqual(a.created_at.tzinfo, UTC)
        self.assertEqual(a.created_at, utc(2024, 4, 30, 23, 30))

    def test_bucketing_uses_utc_day_not_local_day(self):
        # 2024-05-01 01:30 at UTC+2 is 2024-04-30 23:30 UTC: same UTC day as
        # the 2024-04-30 artifact, so only the newest one survives daily=1.
        plus_two = timezone(timedelta(hours=2))
        arts = [
            art("early", utc(2024, 4, 30, 1)),
            Artifact("late-local", datetime(2024, 5, 1, 1, 30, tzinfo=plus_two)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("late-local",))
        self.assertEqual(plan.prune, ("early",))

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2024, 1, 1, 0, 0))


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_splits_buckets(self):
        arts = [art("h10", utc(2024, 1, 1, 10, 59, 59)), art("h11", utc(2024, 1, 1, 11, 0))]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(plan.keep, ("h10", "h11"))

    def test_midnight_utc_starts_new_day(self):
        arts = [art("eod", utc(2024, 1, 1, 23, 59, 59)), art("sod", utc(2024, 1, 2, 0, 0, 0))]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(plan.keep, ("eod", "sod"))
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("sod",))

    def test_year_boundary_month_bucket(self):
        arts = [art("nov", utc(2023, 11, 30)), art("dec", utc(2023, 12, 1)), art("jan", utc(2024, 1, 1))]
        plan = plan_retention(arts, RetentionPolicy(monthly=3))
        self.assertEqual(plan.keep, ("nov", "dec", "jan"))
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(plan.keep, ("dec", "jan"))

    def test_iso_week_year_boundary(self):
        # 2024-12-30 (Mon) and 2025-01-05 (Sun) share ISO week 2025-W01,
        # even though 2024-12-30 is in calendar year 2024.
        arts = [art("wk-a", utc(2024, 12, 30)), art("wk-b", utc(2025, 1, 5, 12))]
        plan = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(plan.keep, ("wk-b",))

    def test_zero_counts_keep_nothing_without_protection(self):
        arts = [art("a", utc(2024, 1, 1)), art("b", utc(2024, 1, 2))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ("a", "b"))


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_artifact_kept_with_zero_counts(self):
        arts = [art("old-pin", utc(2020, 1, 1), pinned=True), art("new", utc(2024, 1, 1))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertIn("old-pin", plan.keep)
        self.assertNotIn("old-pin", plan.prune)
        self.assertEqual(plan.reasons["old-pin"], ("pinned",))

    def test_pinned_artifact_kept_even_outside_all_tiers(self):
        arts = [art("pin", utc(2000, 1, 1), pinned=True)] + [
            art(f"n{i}", utc(2024, 1, 1) + timedelta(days=i)) for i in range(5)
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1))
        self.assertIn("pin", plan.keep)

    def test_min_latest_floor_survives_zero_counts(self):
        arts = [art(f"a{i}", utc(2024, 1, 1) + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(plan.keep, ("a3", "a4"))
        self.assertEqual(plan.reasons["a4"], ("min_latest",))

    def test_min_latest_larger_than_input_keeps_everything(self):
        arts = [art("only", utc(2024, 1, 1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.keep, ("only",))
        self.assertEqual(plan.prune, ())

    def test_floor_is_by_timestamp_not_input_order(self):
        arts = [art("late", utc(2024, 6, 1)), art("early", utc(2024, 1, 1)), art("mid", utc(2024, 3, 1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.keep, ("late",))

    def test_verify_plan_rejects_pinned_deletion(self):
        arts = [art("pin", utc(2020, 1, 1), pinned=True), art("new", utc(2024, 1, 1))]
        bad = RetentionPlan(keep=("new",), prune=("pin",), reclaimed_bytes=10, kept_bytes=10)
        with self.assertRaises(ProtectedDeletionError):
            verify_plan(bad, arts, RetentionPolicy())

    def test_verify_plan_rejects_floor_deletion(self):
        arts = [art("a", utc(2024, 1, 1)), art("b", utc(2024, 1, 2))]
        bad = RetentionPlan(keep=("a",), prune=("b",), reclaimed_bytes=10, kept_bytes=10)
        with self.assertRaises(ProtectedDeletionError):
            verify_plan(bad, arts, RetentionPolicy(min_latest=1))

    def test_verify_plan_rejects_wrong_reclaimed_bytes(self):
        arts = [art("a", utc(2024, 1, 1), size=7), art("b", utc(2024, 1, 2), size=3)]
        bad = RetentionPlan(keep=("b",), prune=("a",), reclaimed_bytes=3, kept_bytes=3)
        with self.assertRaises(ValueError):
            verify_plan(bad, arts, RetentionPolicy())


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("a", utc(2024, 1, 1), size=100),
            art("b", utc(2024, 1, 2), size=200),
            art("c", utc(2024, 1, 3), size=400),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.prune, ("a", "b"))
        self.assertEqual(plan.reclaimed_bytes, 300)
        self.assertEqual(plan.kept_bytes, 400)

    def test_pinned_bytes_are_not_reclaimed(self):
        arts = [
            art("pin", utc(2020, 1, 1), size=1000, pinned=True),
            art("old", utc(2021, 1, 1), size=50),
            art("new", utc(2024, 1, 1), size=5),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 50)

    def test_no_pruning_reclaims_zero(self):
        arts = [art("a", utc(2024, 1, 1), size=42)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("neg", utc(2024, 1, 1), size_bytes=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("dup", utc(2024, 1, 1)), art("dup", utc(2024, 1, 2))], RetentionPolicy())

    def test_negative_policy_count_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


if __name__ == "__main__":
    unittest.main()
