import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_104 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts) -> list[str]:
    return [a.name for a in artifacts]


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", at(2026, 3, 10, 12, 50)),
            art("b", at(2026, 3, 10, 12, 10)),
            art("c", at(2026, 3, 10, 11, 30)),
            art("d", at(2026, 3, 10, 10, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c"])
        self.assertEqual(names(plan.prune), ["b", "d"])
        self.assertEqual(plan.reasons["c"], ("hourly",))

    def test_daily_weekly_monthly_counts(self) -> None:
        start = at(2026, 1, 1, 6)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(120)]
        policy = RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        daily = [n for n, why in plan.reasons.items() if "daily" in why]
        weekly = [n for n, why in plan.reasons.items() if "weekly" in why]
        monthly = [n for n, why in plan.reasons.items() if "monthly" in why]
        self.assertEqual(len(daily), 7)
        self.assertEqual(len(weekly), 4)
        self.assertEqual(len(monthly), 3)
        # Newest artifact is 2026-04-30; months April, March and February.
        self.assertEqual(
            sorted(a.created_at.month for a in plan.keep if a.name in monthly),
            [2, 3, 4],
        )
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)

    def test_zero_counts_prune_everything_but_floor(self) -> None:
        artifacts = [art(f"x{i}", at(2026, 5, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 5)

    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_rejects_duplicate_names(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("a", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 1, 1, 12), 1)

    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30+02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("late_utc", at(2026, 6, 2, 1, 30, tz=plus_two)),
            art("same_day", at(2026, 6, 1, 8, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late_utc"])
        self.assertEqual(names(plan.prune), ["same_day"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("wall_late", at(2026, 6, 1, 10, 0)),
            art("instant_late", at(2026, 6, 1, 9, 0, tz=minus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["instant_late"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            art("after", at(2026, 2, 1, 13, 0, 0)),
            art("before", at(2026, 2, 1, 12, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_midnight_day_boundary(self) -> None:
        artifacts = [
            art("new_day", at(2026, 2, 2, 0, 0, 0)),
            art("old_day", at(2026, 2, 1, 23, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new_day"])
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new_day", "old_day"])

    def test_iso_week_boundary_across_year(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 starts week 2.
        # 2025-12-29 (Monday) belongs to ISO week 1 of 2026.
        artifacts = [
            art("week2", at(2026, 1, 5, 0, 0)),
            art("week1_sun", at(2026, 1, 4, 23, 59)),
            art("week1_mon", at(2025, 12, 29, 0, 0)),
            art("w52_2025", at(2025, 12, 28, 23, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["week2", "week1_sun", "w52_2025"])
        self.assertEqual(names(plan.prune), ["week1_mon"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("march", at(2026, 3, 1, 0, 0)),
            art("feb_end", at(2026, 2, 28, 23, 59)),
            art("feb_start", at(2026, 2, 1, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["march", "feb_end"])

    def test_empty_buckets_are_skipped(self) -> None:
        artifacts = [
            art("jun", at(2026, 6, 15)),
            art("jan", at(2026, 1, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jun", "jan"])


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("new", at(2026, 4, 2)),
            art("old_pinned", at(2020, 1, 1), pinned=True),
            art("old", at(2021, 1, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old_pinned"])
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))
        self.assertIn("old_pinned", plan.protected)

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("newest", at(2026, 4, 2, 18)),
            art("same_day_pinned", at(2026, 4, 2, 9), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newest", "same_day_pinned"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 4, 1, i)) for i in range(6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), ["b5", "b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b5", "b4", "b3"}))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_floor_keeps_newest(self) -> None:
        artifacts = [art("only", at(2026, 4, 1))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["only"])

    def test_no_protected_artifact_pruned(self) -> None:
        start = at(2025, 1, 1)
        artifacts = [
            art(f"p{i:03d}", start + timedelta(hours=7 * i), pinned=i % 11 == 0)
            for i in range(300)
        ]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=3, daily=2, weekly=2, monthly=1, keep_latest=4)
        )
        pruned = set(names(plan.prune))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("pinned", at(2026, 1, 1), pinned=True)
        floor = art("floor", at(2026, 1, 2))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan((), (pinned,), frozenset(), {}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan((), (floor,), frozenset({"floor"}), {}))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 4, 3), size=1_000),
            art("drop1", at(2026, 4, 2), size=250),
            art("drop2", at(2026, 4, 1), size=750),
            art("pinned", at(2026, 3, 1), size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", at(2026, 4, 3), size=10), art("b", at(2026, 4, 2), size=20)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("bad", at(2026, 1, 1), -1)


if __name__ == "__main__":
    unittest.main()
