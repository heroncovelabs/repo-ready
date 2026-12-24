from __future__ import annotations

import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_297 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name: str, ts: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(items) -> set[str]:
    return {a.name for a in items}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h12a", datetime(2024, 3, 15, 12, 5, tzinfo=UTC)),
            art("h12b", datetime(2024, 3, 15, 12, 50, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 15, 11, 30, tzinfo=UTC)),
            art("h10", datetime(2024, 3, 15, 10, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h12b", "h11"})
        self.assertEqual(names(plan.prune), {"h12a", "h10"})

    def test_daily_keeps_newest_per_day(self) -> None:
        arts = [
            art("d3", datetime(2024, 3, 3, 9, tzinfo=UTC)),
            art("d3late", datetime(2024, 3, 3, 23, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 2, 1, tzinfo=UTC)),
            art("d1", datetime(2024, 3, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d3late", "d2"})

    def test_weekly_uses_monday_start_iso_weeks(self) -> None:
        # 2024-03-10 is a Sunday (ISO week 10 of 2024, Monday 2024-03-04);
        # 2024-03-11 is the Monday starting week 11.
        arts = [
            art("sun", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),
            art("mon_w11", datetime(2024, 3, 11, 0, 1, tzinfo=UTC)),
            art("mon_w10", datetime(2024, 3, 4, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon_w11", "sun"})
        self.assertEqual(names(plan.prune), {"mon_w10"})

    def test_monthly_keeps_newest_per_month(self) -> None:
        arts = [
            art("mar", datetime(2024, 3, 2, tzinfo=UTC)),
            art("feb_late", datetime(2024, 2, 29, 23, tzinfo=UTC)),
            art("feb_early", datetime(2024, 2, 1, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb_late"})

    def test_zero_counts_prune_everything_above_floor(self) -> None:
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a0"})
        self.assertEqual(names(plan.prune), {"a1", "a2", "a3"})

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", BASE), art("x", BASE)])


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact(name="naive", created_at=datetime(2024, 1, 1), size_bytes=1)

    def test_non_utc_offset_bucketed_in_utc(self) -> None:
        # 2024-03-15 01:30 at UTC+02:00 is 2024-03-14 23:30 UTC -> day 14.
        tz_plus2 = timezone(timedelta(hours=2))
        arts = [
            art("local_15", datetime(2024, 3, 15, 1, 30, tzinfo=tz_plus2)),
            art("utc_15", datetime(2024, 3, 15, 0, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        # utc_15 (00:10 UTC on the 15th) is newer than local_15 (23:30 UTC on the 14th).
        self.assertEqual(names(plan.keep), {"utc_15", "local_15"})
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"utc_15"})

    def test_same_instant_different_offsets_are_equal_recency(self) -> None:
        tz_minus5 = timezone(timedelta(hours=-5))
        a = art("a", datetime(2024, 3, 15, 7, 0, tzinfo=tz_minus5))  # 12:00 UTC
        b = art("b", datetime(2024, 3, 15, 12, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=1, min_latest=0))
        # Same UTC hour: tie broken by name (descending), so "b" wins.
        self.assertEqual(names(plan.keep), {"b"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        arts = [
            art("x59", datetime(2024, 3, 15, 13, 0, tzinfo=UTC) - timedelta(seconds=1)),
            art("x00", datetime(2024, 3, 15, 13, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"x59", "x00"})

    def test_day_boundary_midnight(self) -> None:
        arts = [
            art("end", datetime(2024, 3, 15, 23, 59, 59, tzinfo=UTC)),
            art("start", datetime(2024, 3, 16, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"end", "start"})
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"start"})

    def test_year_boundary_month_and_week(self) -> None:
        # 2024-12-31 is Tuesday of ISO week 2025-W01; 2025-01-01 is in same week.
        arts = [
            art("dec31", datetime(2024, 12, 31, 12, tzinfo=UTC)),
            art("jan1", datetime(2025, 1, 1, 12, tzinfo=UTC)),
            art("dec30", datetime(2024, 12, 30, 12, tzinfo=UTC)),
        ]
        weekly = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(weekly.keep), {"jan1"})
        monthly = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(monthly.keep), {"jan1", "dec31"})

    def test_month_end_leap_day(self) -> None:
        arts = [
            art("feb29", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("mar1", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"feb29", "mar1"})


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        arts = [
            art("old_pinned", BASE - timedelta(days=400), pinned=True),
            art("new", BASE),
            art("old", BASE - timedelta(days=30)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"old_pinned"})
        self.assertEqual(names(plan.prune), {"new", "old"})

    def test_latest_n_floor_with_zero_counts(self) -> None:
        arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2"})
        self.assertEqual(names(plan.prune), {"a3", "a4"})

    def test_floor_larger_than_input(self) -> None:
        arts = [art("only", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), {"only"})
        self.assertEqual(plan.prune, ())

    def test_pinned_overrides_bucket_limits(self) -> None:
        arts = [
            art("pinned_old", datetime(2023, 1, 1, tzinfo=UTC), pinned=True),
            art("newest", datetime(2024, 3, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
        self.assertIn("pinned_old", names(plan.keep))
        self.assertNotIn("pinned_old", names(plan.prune))

    def test_pinned_artifact_never_in_prune_even_if_others_pruned(self) -> None:
        arts = [
            art("p", BASE - timedelta(days=9), pinned=True),
            art("q", BASE - timedelta(days=8)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.prune), {"q"})

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        pinned = art("p", BASE, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reclaimed_bytes=10)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_protected_name_in_prune(self) -> None:
        a = art("floor", BASE)
        bad = RetentionPlan(
            keep=(), prune=(a,), reclaimed_bytes=10, protected_names=frozenset({"floor"})
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_wrong_reclaimed_bytes(self) -> None:
        a = art("x", BASE, size=7)
        bad = RetentionPlan(keep=(), prune=(a,), reclaimed_bytes=3)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_prune_only(self) -> None:
        arts = [
            art("keep", BASE, size=1000),
            art("p1", BASE - timedelta(days=1), size=200),
            art("p2", BASE - timedelta(days=2), size=300),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 500)
        self.assertEqual(names(plan.prune), {"p1", "p2"})

    def test_pinned_bytes_not_reclaimed(self) -> None:
        arts = [
            art("keep", BASE, size=5),
            art("pin", BASE - timedelta(days=5), size=10_000, pinned=True),
            art("gone", BASE - timedelta(days=6), size=42),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 42)

    def test_zero_size_and_negative_size(self) -> None:
        plan = plan_retention([art("z", BASE, size=0), art("y", BASE - timedelta(days=1), size=0)])
        self.assertEqual(plan.reclaimed_bytes, 0)
        with self.assertRaises(ValueError):
            Artifact(name="neg", created_at=BASE, size_bytes=-1)

    def test_no_pinned_or_floor_artifact_ever_pruned(self) -> None:
        arts = [
            replace(art(f"a{i}", BASE - timedelta(hours=7 * i), size=i + 1), pinned=(i % 4 == 0))
            for i in range(30)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1, min_latest=2)
        plan = plan_retention(arts, policy)
        pruned = names(plan.prune)
        for a in arts:
            if a.pinned:
                self.assertNotIn(a.name, pruned)
        self.assertFalse(pruned & {"a0", "a1"})
        self.assertEqual(len(plan.keep) + len(plan.prune), len(arts))
        verify_plan(plan)


if __name__ == "__main__":
    unittest.main()
