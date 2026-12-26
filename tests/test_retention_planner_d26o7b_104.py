import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_104 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def at(*args):
    return datetime(*args, tzinfo=UTC)


class TestClassification(unittest.TestCase):
    """C1: hourly/daily/weekly/monthly counts select the right artifacts."""

    def setUp(self):
        # One artifact per hour for 3 consecutive hours on the same UTC day,
        # plus older daily/weekly/monthly representatives.
        self.artifacts = [
            art("h0", at(2024, 5, 10, 12, 0)),
            art("h1", at(2024, 5, 10, 11, 0)),
            art("h2", at(2024, 5, 10, 10, 0)),
        ]

    def test_hourly_count_keeps_newest_per_hour(self):
        plan = plan_retention(self.artifacts, RetentionPolicy(hourly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("h0", "h1"))
        self.assertEqual(plan.prune, ("h2",))

    def test_daily_count_keeps_newest_per_day(self):
        arts = [
            art("d1-late", at(2024, 5, 10, 23, 0)),
            art("d1-early", at(2024, 5, 10, 1, 0)),
            art("d2", at(2024, 5, 9, 9, 0)),
            art("d3", at(2024, 5, 8, 9, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_floor=0))
        self.assertEqual(plan.keep, ("d1-late", "d2"))
        self.assertEqual(plan.prune, ("d1-early", "d3"))

    def test_weekly_count_uses_iso_weeks(self):
        # 2024-05-06 is a Monday; 2024-05-12 is the Sunday of the same ISO week.
        arts = [
            art("w2-sun", at(2024, 5, 12, 20, 0)),
            art("w2-mon", at(2024, 5, 6, 8, 0)),
            art("w1-sun", at(2024, 5, 5, 20, 0)),
            art("w1-mon", at(2024, 4, 29, 8, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("w2-sun", "w1-sun"))

    def test_monthly_count_keeps_newest_per_month(self):
        arts = [
            art("may", at(2024, 5, 20)),
            art("apr-late", at(2024, 4, 30)),
            art("apr-early", at(2024, 4, 1)),
            art("mar", at(2024, 3, 15)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("may", "apr-late"))
        self.assertEqual(plan.prune, ("apr-early", "mar"))

    def test_buckets_union(self):
        arts = [
            art("a", at(2024, 5, 10, 12)),
            art("b", at(2024, 5, 10, 11)),
            art("c", at(2024, 5, 9, 12)),
            art("d", at(2024, 4, 1, 12)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=2, monthly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("a", "b", "c", "d"))
        self.assertEqual(plan.prune, ())

    def test_counts_are_distinct_periods_not_calendar_slots(self):
        # Gaps do not consume bucket counts: only periods with artifacts count.
        arts = [
            art("x", at(2024, 5, 10)),
            art("y", at(2024, 2, 10)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("x", "y"))

    def test_plan_partitions_all_artifacts(self):
        plan = plan_retention(self.artifacts, RetentionPolicy(hourly=1, latest_floor=0))
        self.assertEqual(sorted(plan.keep + plan.prune), sorted(a.name for a in self.artifacts))
        self.assertFalse(set(plan.keep) & set(plan.prune))


class TestTimezoneAndBoundaries(unittest.TestCase):
    """C4: timezone-aware UTC handling and bucket edges."""

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(RetentionError):
            Artifact(name="n", created_at=datetime(2024, 5, 10, 12, 0))

    def test_non_utc_offset_normalised_to_utc_for_bucketing(self):
        # 2024-05-10 01:30 at UTC+2 is 2024-05-09 23:30 UTC, i.e. the previous UTC day.
        plus_two = timezone(timedelta(hours=2))
        arts = [
            art("utc-day10", at(2024, 5, 10, 0, 0)),
            art("plus2-local-day10", datetime(2024, 5, 10, 1, 30, tzinfo=plus_two)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_floor=0))
        # Both are kept because they fall on different UTC days (10th and 9th).
        self.assertEqual(plan.keep, ("utc-day10", "plus2-local-day10"))
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_floor=0))
        self.assertEqual(plan.keep, ("utc-day10",))

    def test_hour_boundary_separates_buckets(self):
        arts = [
            art("end-of-hour", at(2024, 5, 10, 11, 59, 59)),
            art("start-of-hour", at(2024, 5, 10, 11, 0, 0)),
            art("prev-hour", at(2024, 5, 10, 10, 59, 59)),
        ]
        # 11:59:59 and 11:00:00 share one bucket: only the newest is kept.
        plan = plan_retention(arts, RetentionPolicy(hourly=1, latest_floor=0))
        self.assertEqual(plan.keep, ("end-of-hour",))
        # The bucket before 11:00 is a distinct hour and counts separately.
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("end-of-hour", "prev-hour"))

    def test_day_boundary_at_utc_midnight(self):
        arts = [
            art("before-midnight", at(2024, 5, 10, 23, 59, 59)),
            art("at-midnight", at(2024, 5, 11, 0, 0, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_floor=0))
        self.assertEqual(plan.keep, ("at-midnight", "before-midnight"))

    def test_iso_week_boundary_sunday_to_monday(self):
        # Sunday 2024-05-12 23:59 UTC and Monday 2024-05-13 00:00 UTC are different ISO weeks.
        arts = [
            art("sun", at(2024, 5, 12, 23, 59)),
            art("mon", at(2024, 5, 13, 0, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("mon", "sun"))

    def test_month_boundary_and_year_rollover(self):
        arts = [
            art("jan-2025", at(2025, 1, 1, 0, 0)),
            art("dec-2024", at(2024, 12, 31, 23, 59)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("jan-2025", "dec-2024"))
        plan = plan_retention(arts, RetentionPolicy(monthly=1, latest_floor=0))
        self.assertEqual(plan.keep, ("jan-2025",))

    def test_zero_counts_keep_only_floor(self):
        # Sanity: a policy with zero counts keeps only the floor (no bucket logic runs).
        arts = [art("a", at(2024, 5, 10)), art("b", at(2024, 5, 9))]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=1))
        self.assertEqual(plan.keep, ("a",))

    def test_duplicate_names_rejected(self):
        with self.assertRaises(RetentionError):
            plan_retention([art("a", at(2024, 5, 10)), art("a", at(2024, 5, 9))])

    def test_negative_policy_values_rejected(self):
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(RetentionError):
            RetentionPolicy(latest_floor=-1)

    def test_negative_size_rejected(self):
        with self.assertRaises(RetentionError):
            Artifact(name="a", created_at=at(2024, 5, 10), size_bytes=-5)


class TestSafetyProtection(unittest.TestCase):
    """C2: pins and latest-N floor survive zero retention counts."""

    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("old-pinned", at(2020, 1, 1), pinned=True),
            art("new", at(2024, 5, 10)),
            art("old", at(2021, 1, 1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=0))
        self.assertIn("old-pinned", plan.keep)
        self.assertIn("old-pinned", plan.protected)
        self.assertEqual(plan.prune, ("new", "old"))

    def test_latest_floor_kept_with_zero_counts(self):
        arts = [
            art("n1", at(2024, 5, 10, 3)),
            art("n2", at(2024, 5, 10, 2)),
            art("n3", at(2024, 5, 10, 1)),
            art("n4", at(2024, 5, 10, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=2))
        self.assertEqual(plan.keep, ("n1", "n2"))
        self.assertEqual(plan.prune, ("n3", "n4"))

    def test_default_policy_keeps_newest_artifact(self):
        arts = [art("a", at(2024, 5, 10)), art("b", at(2024, 5, 9))]
        plan = plan_retention(arts)
        self.assertEqual(plan.keep, ("a",))

    def test_all_zero_policy_with_floor_zero_prunes_everything_unpinned(self):
        arts = [art("a", at(2024, 5, 10)), art("b", at(2024, 5, 9), pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=0))
        self.assertEqual(plan.keep, ("b",))
        self.assertEqual(plan.prune, ("a",))

    def test_pin_overrides_bucket_selection(self):
        # Pinned artifact is outside every bucket and beyond the floor, yet kept.
        arts = [
            art("recent", at(2024, 5, 10, 12)),
            art("pinned-old", at(2019, 6, 1), pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, latest_floor=1))
        self.assertEqual(plan.keep, ("recent", "pinned-old"))
        self.assertEqual(plan.prune, ())

    def test_pinned_counts_do_not_consume_bucket_slots_beyond_pin(self):
        # Pinned artifact is kept; bucket count is still honoured for unpinned ones.
        arts = [
            art("a", at(2024, 5, 10)),
            art("b", at(2024, 5, 9)),
            art("c", at(2024, 5, 8), pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_floor=0))
        self.assertEqual(plan.keep, ("a", "c"))
        self.assertEqual(plan.prune, ("b",))

    def test_verify_rejects_pinned_artifact_marked_for_deletion(self):
        arts = [art("a", at(2024, 5, 10)), art("p", at(2020, 1, 1), pinned=True)]
        tampered = RetentionPlan(
            keep=("a",),
            prune=("p",),
            reclaimed_bytes=0,
            kept_bytes=0,
            protected=frozenset(),
        )
        with self.assertRaises(RetentionError):
            verify_plan(tampered, arts)

    def test_verify_rejects_floor_protected_artifact_marked_for_deletion(self):
        arts = [art("a", at(2024, 5, 10)), art("b", at(2024, 5, 9))]
        tampered = RetentionPlan(
            keep=("b",),
            prune=("a",),
            reclaimed_bytes=0,
            kept_bytes=0,
            protected=frozenset({"a"}),
        )
        with self.assertRaises(RetentionError):
            verify_plan(tampered, arts)

    def test_verify_rejects_non_partition(self):
        arts = [art("a", at(2024, 5, 10)), art("b", at(2024, 5, 9))]
        bad = RetentionPlan(keep=("a",), prune=(), reclaimed_bytes=0, kept_bytes=0)
        with self.assertRaises(RetentionError):
            verify_plan(bad, arts)


class TestByteReclamation(unittest.TestCase):
    """C3: reclaimed bytes equal the pruned total; pinned bytes are never reclaimed."""

    def test_reclaimed_bytes_sum_of_pruned(self):
        arts = [
            art("keep-new", at(2024, 5, 10), size=100),
            art("prune-1", at(2024, 5, 9), size=250),
            art("prune-2", at(2024, 5, 8), size=1000),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=1))
        self.assertEqual(plan.reclaimed_bytes, 1250)
        self.assertEqual(plan.kept_bytes, 100)

    def test_pinned_bytes_not_reclaimed(self):
        arts = [
            art("pinned", at(2020, 1, 1), size=5_000, pinned=True),
            art("new", at(2024, 5, 10), size=10),
            art("old", at(2021, 1, 1), size=700),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=1))
        self.assertEqual(plan.reclaimed_bytes, 700)
        self.assertNotIn("pinned", plan.prune)

    def test_zero_reclaim_when_nothing_pruned(self):
        arts = [art("a", at(2024, 5, 10), size=42)]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=1))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_rejects_wrong_reclaimed_bytes(self):
        arts = [art("a", at(2024, 5, 10), size=10), art("b", at(2024, 5, 9), size=20)]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=1))
        wrong = replace(plan, reclaimed_bytes=plan.reclaimed_bytes + 1)
        with self.assertRaises(RetentionError):
            verify_plan(wrong, arts)

    def test_empty_input(self):
        plan = plan_retention([])
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
