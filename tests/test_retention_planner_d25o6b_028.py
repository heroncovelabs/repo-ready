import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_028 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def at(*args: int, tz=UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created=when, size_bytes=size, pinned=pinned)


def names(artifacts) -> set[str]:
    return {a.name for a in artifacts}


class TestTimestampHandling(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2024, 1, 1, 12, 0))

    def test_utc_aware_timestamp_accepted(self) -> None:
        a = art("a", at(2024, 1, 1, 12))
        self.assertEqual(a.created.utcoffset(), timedelta(0))

    def test_non_utc_offset_bucketed_by_utc_day(self) -> None:
        # 2024-03-10 01:30 at +05:00 is 2024-03-09 20:30 UTC, so the UTC day is the 9th.
        plus5 = timezone(timedelta(hours=5))
        late_utc = art("late", at(2024, 3, 9, 23, 0))
        shifted = art("shifted", datetime(2024, 3, 10, 1, 30, tzinfo=plus5))
        plan = plan_retention([late_utc, shifted], RetentionPolicy(daily=1, min_latest=0))
        # Both fall on UTC day 2024-03-09; the newest (late_utc 23:00 UTC) wins.
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"shifted"})

    def test_ordering_uses_absolute_time_across_offsets(self) -> None:
        minus8 = timezone(timedelta(hours=-8))
        # 2024-01-01 20:00 at -08:00 == 2024-01-02 04:00 UTC, newer than 03:00 UTC.
        earlier = art("earlier", at(2024, 1, 2, 3))
        later = art("later", datetime(2024, 1, 1, 20, 0, tzinfo=minus8))
        plan = plan_retention([earlier, later], RetentionPolicy(min_latest=1))
        self.assertEqual(plan.keep[0].name, "later")


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h10a", at(2024, 5, 1, 10, 5)),
            art("h10b", at(2024, 5, 1, 10, 50)),
            art("h09", at(2024, 5, 1, 9, 59)),
            art("h08", at(2024, 5, 1, 8, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h10b", "h09"})
        self.assertEqual(names(plan.prune), {"h10a", "h08"})

    def test_hour_boundary_at_59_vs_00(self) -> None:
        arts = [art("x", at(2024, 5, 1, 10, 59, 59)), art("y", at(2024, 5, 1, 11, 0, 0))]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"x", "y"})

    def test_daily_boundary_midnight_utc(self) -> None:
        arts = [art("d1", at(2024, 5, 1, 23, 59, 59)), art("d2", at(2024, 5, 2, 0, 0, 0))]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d1", "d2"})
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"d2"})

    def test_weekly_uses_iso_week_across_year_boundary(self) -> None:
        # 2024-12-30 (Monday) and 2025-01-02 (Thursday) are both ISO week 2025-W01.
        arts = [art("w_mon", at(2024, 12, 30, 8)), art("w_thu", at(2025, 1, 2, 8))]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"w_thu"})
        # 2024-12-29 (Sunday) is still ISO week 2024-W52.
        arts.append(art("w_sun", at(2024, 12, 29, 8)))
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"w_thu", "w_sun"})

    def test_monthly_boundary_between_months(self) -> None:
        arts = [art("jan31", at(2024, 1, 31, 23, 59)), art("feb1", at(2024, 2, 1, 0, 0))]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan31", "feb1"})
        plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"feb1"})

    def test_monthly_counts_distinct_months_not_artifacts(self) -> None:
        arts = [art(f"m{i}", at(2024, 3, 1 + i)) for i in range(5)]  # all March
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"m4"})

    def test_gfs_combined_classification(self) -> None:
        arts = [art(f"a{i:02d}", at(2024, 6, 1) - timedelta(hours=i * 6)) for i in range(12)]
        plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=2, min_latest=0))
        # Newest per UTC day for the two most recent days.
        self.assertEqual(names(plan.keep), {"a00", "a01"})
        self.assertEqual(plan.reasons["a00"], ("daily",))

    def test_reasons_record_each_bucket(self) -> None:
        arts = [art("only", at(2024, 6, 1, 12))]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1))
        self.assertEqual(plan.reasons["only"], ("daily", "hourly", "latest", "monthly", "weekly"))


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        arts = [
            art("old_pin", at(2020, 1, 1), pinned=True),
            art("old", at(2020, 1, 2)),
            art("new", at(2024, 1, 1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"old_pin"})
        self.assertIn("pinned", plan.reasons["old_pin"])

    def test_pinned_does_not_consume_bucket_slot(self) -> None:
        arts = [
            art("pin", at(2024, 6, 1, 12), pinned=True),
            art("day_new", at(2024, 6, 1, 11)),
            art("day_old", at(2024, 5, 31, 11)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"pin", "day_new", "day_old"})

    def test_pinned_override_within_pruned_window(self) -> None:
        arts = [art("p", at(2010, 1, 1), size=500, pinned=True), art("n", at(2024, 1, 1), size=7)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_min_latest_floor_with_zero_counts(self) -> None:
        arts = [art(f"v{i}", at(2024, 1, 1) + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), {"v2", "v3", "v4"})
        self.assertEqual(plan.reasons["v4"], ("latest",))

    def test_min_latest_larger_than_population(self) -> None:
        arts = [art("only", at(2024, 1, 1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), {"only"})
        self.assertEqual(plan.prune, ())

    def test_zero_counts_and_zero_floor_prune_everything_unpinned(self) -> None:
        arts = [art("a", at(2024, 1, 1)), art("b", at(2024, 1, 2))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_no_protected_artifact_ever_pruned(self) -> None:
        arts = [art(f"x{i}", at(2024, 1, 1) + timedelta(hours=i * 7), pinned=(i % 4 == 0)) for i in range(30)]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, min_latest=2),
            RetentionPolicy(min_latest=5),
        ):
            plan = plan_retention(arts, policy)
            pruned = names(plan.prune)
            for a in arts:
                if a.pinned:
                    self.assertNotIn(a.name, pruned)
            newest = sorted(arts, key=lambda a: a.created, reverse=True)[: policy.min_latest]
            self.assertTrue(names(newest).isdisjoint(pruned))
            self.assertEqual(names(plan.keep) | pruned, names(arts))


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self) -> None:
        arts = [
            art("keep_new", at(2024, 1, 3), size=100),
            art("prune1", at(2024, 1, 2), size=250),
            art("pinned_old", at(2023, 1, 1), size=1000, pinned=True),
            art("prune2", at(2023, 6, 1), size=50),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), {"prune1", "prune2"})
        self.assertEqual(plan.reclaimed_bytes, 300)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        plan = plan_retention([art("a", at(2024, 1, 1), size=99)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_reclaimed_bytes_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan, RetentionPlan(keep=(), prune=(), reasons={}))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_size_artifacts_reclaim_nothing(self) -> None:
        arts = [art("a", at(2024, 1, 1), size=0), art("b", at(2024, 2, 1), size=0)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), {"a"})
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", at(2024, 1, 1), size_bytes=-1)

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("", at(2024, 1, 1))

    def test_negative_or_non_int_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(weekly=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=True)  # type: ignore[arg-type]

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", at(2024, 1, 1)), art("a", at(2024, 1, 2))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
