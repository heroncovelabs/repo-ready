from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_191 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(arts) -> set[str]:
    return {a.name for a in arts}


class TimezoneTests(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2024, 1, 1, 12), 1)

    def test_aware_non_utc_offset_is_normalised_for_buckets(self) -> None:
        # 2024-03-10 23:30 at UTC-05:00 is 2024-03-11 04:30 UTC.
        tz = timezone(timedelta(hours=-5))
        late_local = art("local", datetime(2024, 3, 10, 23, 30, tzinfo=tz))
        utc_same_day = art("utc", datetime(2024, 3, 11, 1, 0, tzinfo=UTC))
        plan = plan_retention([late_local, utc_same_day], RetentionPolicy(daily=1, min_latest=0))
        # Both fall on UTC day 2024-03-11, so only the newest (04:30 UTC) is kept.
        self.assertEqual(names(plan.keep), {"local"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_ordering_uses_absolute_time_not_wall_clock(self) -> None:
        tz = timezone(timedelta(hours=9))
        # 08:00 at UTC+9 is 2024-04-30 23:00 UTC, so it is older than 01:00 UTC on 2024-05-01
        # even though its wall-clock hour is later.
        utc_newer = art("utc_newer", datetime(2024, 5, 1, 1, 0, tzinfo=UTC))
        local_older = art("local_older", datetime(2024, 5, 1, 8, 0, tzinfo=tz))
        plan = plan_retention([utc_newer, local_older], RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), {"utc_newer"})
        self.assertEqual(names(plan.prune), {"local_older"})


class BucketBoundaryTests(unittest.TestCase):
    def test_hourly_boundary_splits_on_utc_hour(self) -> None:
        a = art("h10", datetime(2024, 1, 1, 10, 59, 59, tzinfo=UTC))
        b = art("h11", datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC))
        c = art("h10b", datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h10", "h11"})
        self.assertEqual(names(plan.prune), {"h10b"})

    def test_daily_boundary_at_utc_midnight(self) -> None:
        a = art("d1_late", datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC))
        b = art("d2_start", datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d1_late", "d2_start"})

    def test_weekly_boundary_uses_iso_monday(self) -> None:
        # 2024-01-07 is a Sunday (end of ISO week 1); 2024-01-08 Monday starts week 2.
        sun = art("sun", datetime(2024, 1, 7, 23, 0, tzinfo=UTC))
        mon = art("mon", datetime(2024, 1, 8, 0, 0, tzinfo=UTC))
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon"})

    def test_monthly_boundary_at_month_end(self) -> None:
        jan = art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC))
        feb = art("feb1", datetime(2024, 2, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([jan, feb], RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"feb1"})
        plan = plan_retention([jan, feb], RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan31", "feb1"})

    def test_tier_counts_select_newest_per_bucket(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [art(f"d{i}", base + timedelta(days=i, hours=i % 3)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
        self.assertEqual(names(plan.keep), {"d9", "d8", "d7"})

    def test_zero_counts_keep_nothing_beyond_floor(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 4)


class PinAndFloorTests(unittest.TestCase):
    def test_pinned_artifact_kept_when_all_counts_zero(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [art("old_pin", base, pinned=True), art("new", base + timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"old_pin"})
        self.assertEqual(names(plan.prune), {"new"})

    def test_min_latest_floor_kept_when_counts_zero(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})

    def test_floor_larger_than_input_keeps_all(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [art("only", base)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=5))
        self.assertEqual(names(plan.keep), {"only"})
        self.assertEqual(plan.prune, ())

    def test_pinned_overrides_tier_counts_and_floor(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [art("p", base, pinned=True)] + [
            art(f"n{i}", base + timedelta(days=i + 1)) for i in range(3)
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=1))
        self.assertIn("p", names(plan.keep))
        self.assertNotIn("p", names(plan.prune))

    def test_pinned_never_in_prune_even_with_many_newer(self) -> None:
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art("pinned_old", base, pinned=True)] + [
            art(f"x{i}", base + timedelta(hours=i + 1)) for i in range(50)
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=5, daily=2, weekly=1, monthly=1, min_latest=3))
        self.assertNotIn("pinned_old", names(plan.prune))


class ReclaimAndInvariantTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_prune_only(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [
            art("a", base, size=100),
            art("b", base + timedelta(days=1), size=200),
            art("c", base + timedelta(days=2), size=400, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), {"a", "b"})
        self.assertEqual(plan.reclaimed_bytes, 300)
        self.assertEqual(plan.kept_bytes, 400)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [art("a", base, size=5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_keep_and_prune_partition_input(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(hours=i), size=i) for i in range(30)]
        plan = plan_retention(arts, RetentionPolicy(hourly=4, daily=2, min_latest=2))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(arts))
        self.assertEqual(names(plan.keep) & names(plan.prune), set())
        self.assertEqual(plan.reclaimed_bytes + plan.kept_bytes, sum(range(30)))

    def test_duplicate_names_rejected(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", base), art("a", base)])

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2024, 1, 1, tzinfo=UTC), -1)

    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
