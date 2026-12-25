import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_164 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 13, 12, 0, tzinfo=UTC)  # a Wednesday


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(artifacts) -> set[str]:
    return {a.name for a in artifacts}


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour_for_n_hours(self) -> None:
        arts = [
            art("h0a", BASE.replace(minute=5)),
            art("h0b", BASE.replace(minute=50)),  # newest in hour 12
            art("h1", BASE - timedelta(hours=1)),
            art("h2", BASE - timedelta(hours=2)),
            art("h3", BASE - timedelta(hours=3)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h0b", "h1"})
        self.assertEqual(names(plan.prune), {"h0a", "h2", "h3"})

    def test_daily_keeps_newest_per_day(self) -> None:
        arts = [
            art("d0", BASE),
            art("d0-early", BASE.replace(hour=1)),
            art("d1", BASE - timedelta(days=1)),
            art("d2", BASE - timedelta(days=2)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d0", "d1"})
        self.assertEqual(names(plan.prune), {"d0-early", "d2"})

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-03-11 (Mon) and 2024-03-17 (Sun) share ISO week 11;
        # 2024-03-18 (Mon) starts week 12.
        arts = [
            art("sun", datetime(2024, 3, 17, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 11, 1, 0, tzinfo=UTC)),
            art("prev-sun", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun"})
        self.assertEqual(names(plan.prune), {"mon", "prev-sun"})

    def test_monthly_keeps_newest_per_month(self) -> None:
        arts = [
            art("mar", datetime(2024, 3, 2, tzinfo=UTC)),
            art("feb-late", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("feb-early", datetime(2024, 2, 1, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 31, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb-late"})
        self.assertEqual(names(plan.prune), {"feb-early", "jan"})

    def test_tiers_combine_as_union(self) -> None:
        arts = [
            art("a", BASE),
            art("b", BASE - timedelta(hours=1)),
            art("c", BASE - timedelta(days=1)),
            art("d", BASE - timedelta(days=40)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=2, monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b", "c", "d"})
        self.assertEqual(plan.prune, ())
        self.assertIn("monthly", plan.reasons["d"])

    def test_keep_and_prune_partition_all_artifacts(self) -> None:
        arts = [art(f"x{i}", BASE - timedelta(hours=i)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(hourly=3, min_latest=1))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(arts))
        self.assertEqual(names(plan.keep) & names(plan.prune), set())


class TestTimezoneHandling(unittest.TestCase):
    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        # 2024-03-13 00:30 at UTC+02:00 is 2024-03-12 22:30 UTC.
        plus2 = timezone(timedelta(hours=2))
        arts = [
            art("local-midnight", datetime(2024, 3, 13, 0, 30, tzinfo=plus2)),
            art("utc-evening", datetime(2024, 3, 12, 22, 45, tzinfo=UTC)),
        ]
        # Both fall into UTC day 2024-03-12; the newest (22:45 UTC) wins.
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"utc-evening"})

    def test_ordering_uses_absolute_time_not_wall_clock(self) -> None:
        plus5 = timezone(timedelta(hours=5))
        # 09:00 at UTC+5 is 04:00 UTC, which is earlier than 05:00 UTC.
        earlier_wall = art("earlier-wall", datetime(2024, 3, 13, 9, 0, tzinfo=plus5))
        later_utc = art("later-utc", datetime(2024, 3, 13, 5, 0, tzinfo=UTC))
        plan = plan_retention([earlier_wall, later_utc], RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), {"later-utc"})

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2024, 3, 13, 12, 0))

    def test_non_datetime_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("str-ts", "2024-03-13T12:00:00Z")  # type: ignore[arg-type]


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_splits_buckets(self) -> None:
        arts = [
            art("12:59", datetime(2024, 3, 13, 12, 59, 59, tzinfo=UTC)),
            art("13:00", datetime(2024, 3, 13, 13, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"12:59", "13:00"})

    def test_day_boundary_splits_buckets(self) -> None:
        arts = [
            art("23:59", datetime(2024, 3, 13, 23, 59, 59, tzinfo=UTC)),
            art("00:00", datetime(2024, 3, 14, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"23:59", "00:00"})
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"00:00"})

    def test_month_boundary_splits_buckets(self) -> None:
        arts = [
            art("feb-29", datetime(2024, 2, 29, 23, 0, tzinfo=UTC)),
            art("mar-01", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"feb-29", "mar-01"})

    def test_year_boundary_is_a_new_month(self) -> None:
        arts = [
            art("dec", datetime(2023, 12, 31, 23, 0, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"dec", "jan"})

    def test_iso_week_year_boundary(self) -> None:
        # 2024-12-30 (Mon) and 2025-01-05 (Sun) are both ISO week 2025-W01;
        # 2024-12-29 (Sun) is still ISO week 2024-W52.
        arts = [
            art("mon", datetime(2024, 12, 30, 1, 0, tzinfo=UTC)),
            art("sun", datetime(2025, 1, 5, 23, 0, tzinfo=UTC)),
            art("prev-sun", datetime(2024, 12, 29, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun"})

    def test_same_timestamp_ties_are_deterministic(self) -> None:
        when = datetime(2024, 3, 13, 12, 0, tzinfo=UTC)
        arts = [art("b", when), art("a", when)]
        plan1 = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        plan2 = plan_retention(list(reversed(arts)), RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan1.keep, plan2.keep)
        self.assertEqual(names(plan1.keep), {"b"})  # name tie-break: "b" > "a"

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", BASE), art("x", BASE)], RetentionPolicy())


class TestPinnedAndSafetyFloor(unittest.TestCase):
    def test_pinned_flag_overrides_zero_retention(self) -> None:
        arts = [
            art("old-pinned", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertIn("old-pinned", names(plan.keep))
        self.assertEqual(names(plan.prune), {"old"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pins_argument_overrides_zero_retention(self) -> None:
        arts = [
            art("pin-me", BASE - timedelta(days=30)),
            art("drop-me", BASE - timedelta(days=31)),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1), pins=["pin-me"])
        self.assertEqual(names(plan.keep), {"new", "pin-me"})
        self.assertEqual(names(plan.prune), {"drop-me"})

    def test_pinned_artifact_is_never_pruned_under_strict_policy(self) -> None:
        arts = [art(f"p{i}", BASE - timedelta(hours=i), pinned=(i % 2 == 0)) for i in range(8)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        pruned = names(plan.prune)
        self.assertEqual(pruned, {f"p{i}" for i in range(8) if i % 2 == 1})
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_latest_floor_kept_with_all_counts_zero(self) -> None:
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2"})
        self.assertEqual(names(plan.prune), {"a3", "a4"})
        self.assertEqual(plan.reasons["a0"], ("latest",))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        arts = [art("old", BASE - timedelta(days=10)), art("new", BASE)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_min_latest_zero_with_zero_counts_prunes_everything_unpinned(self) -> None:
        arts = [art("a", BASE), art("b", BASE - timedelta(hours=1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_floor_larger_than_population_keeps_all(self) -> None:
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(plan.prune, ())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5, min_latest=2))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_invalid_policy_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=True)  # type: ignore[arg-type]


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        arts = [
            art("keep", BASE, size=1000),
            art("p1", BASE - timedelta(days=5), size=250),
            art("p2", BASE - timedelta(days=6), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.kept_bytes, 1000)

    def test_reclaimed_bytes_excludes_pinned_sizes(self) -> None:
        arts = [
            art("new", BASE, size=10),
            art("pinned-big", BASE - timedelta(days=9), size=5_000_000, pinned=True),
            art("old", BASE - timedelta(days=10), size=42),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 42)

    def test_zero_size_artifacts_reclaim_nothing(self) -> None:
        arts = [art("new", BASE), art("old", BASE - timedelta(days=1), size=0)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), {"old"})
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("bad", BASE, size_bytes=-1)

    def test_non_int_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("bad", BASE, size_bytes=1.5)  # type: ignore[arg-type]

    def test_no_pinned_or_floor_artifact_in_prune(self) -> None:
        arts = [art(f"v{i}", BASE - timedelta(hours=3 * i), size=i + 1, pinned=(i == 4)) for i in range(12)]
        policy = RetentionPolicy(hourly=2, daily=1, min_latest=2)
        plan = plan_retention(arts, policy, pins=["v7"])
        protected = {"v0", "v1", "v4", "v7"}  # floor (v0, v1), pinned (v4 flag, v7 pin set)
        self.assertTrue(protected.isdisjoint(names(plan.prune)))
        self.assertEqual(plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune))


if __name__ == "__main__":
    unittest.main()
