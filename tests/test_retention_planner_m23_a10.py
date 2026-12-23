import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_a10 import (
    DAILY,
    HOURLY,
    LATEST,
    MONTHLY,
    PINNED,
    WEEKLY,
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def build(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build("a", datetime(2026, 1, 1, 12))

    def test_offset_timestamp_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifact = build("a", datetime(2026, 1, 1, 1, 30, tzinfo=plus_two))
        self.assertEqual(artifact.created_at, utc(2025, 12, 31, 23, 30))
        self.assertEqual(artifact.created_at.tzinfo, timezone.utc)

    def test_buckets_use_utc_not_local_day(self) -> None:
        # Both are on 2026-01-02 local time but on different UTC days.
        minus_five = timezone(timedelta(hours=-5))
        late = build("late", datetime(2026, 1, 2, 20, 0, tzinfo=minus_five))
        early = build("early", datetime(2026, 1, 2, 10, 0, tzinfo=minus_five))
        plan = plan_retention([late, early], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "early"})


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            build("h10a", utc(2026, 3, 1, 10, 5)),
            build("h10b", utc(2026, 3, 1, 10, 59, 59)),
            build("h11", utc(2026, 3, 1, 11, 0, 0)),
            build("h09", utc(2026, 3, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a", "h09"})

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            build("before", utc(2026, 3, 1, 23, 59, 59)),
            build("after", utc(2026, 3, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            build("sunday", utc(2026, 3, 8, 23, 0)),
            build("monday", utc(2026, 3, 9, 1, 0)),
            build("saturday", utc(2026, 3, 7, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})
        self.assertEqual(names(plan.prune), {"saturday"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            build("jan31", utc(2026, 1, 31, 23, 59)),
            build("feb01", utc(2026, 2, 1, 0, 0)),
            build("jan01", utc(2026, 1, 1, 0, 0)),
            build("dec", utc(2025, 12, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb01", "jan31"})
        self.assertEqual(plan.reasons["jan31"], (MONTHLY,))

    def test_combined_policy_records_reasons(self) -> None:
        start = utc(2026, 1, 1)
        artifacts = [build(f"d{i:02d}", start + timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # d59 is Sunday 2026-03-01, the only March artifact.
        self.assertEqual(plan.reasons["d59"], (HOURLY, DAILY, WEEKLY, MONTHLY))
        # d58 is 2026-02-28, the newest artifact of February.
        self.assertEqual(plan.reasons["d58"], (DAILY, MONTHLY))
        self.assertEqual(plan.reasons["d57"], (DAILY,))
        # d52 is Sunday 2026-02-22, ending the previous ISO week.
        self.assertEqual(plan.reasons["d52"], (WEEKLY,))
        self.assertEqual(len(plan.keep), 4)
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [build("a", utc(2026, 1, 1)), build("a", utc(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [build(f"a{i}", utc(2026, 1, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.reasons["a4"], (LATEST,))
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            build("old", utc(2025, 1, 1), pinned=True),
            build("mid", utc(2026, 1, 1)),
            build("new", utc(2026, 2, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], (PINNED,))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            build("newer", utc(2026, 3, 1, 18)),
            build("older", utc(2026, 3, 1, 6), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newer", "older"})
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = utc(2026, 1, 1)
        artifacts = [
            build(f"a{i:03d}", start + timedelta(hours=7 * i), pinned=i % 13 == 0)
            for i in range(200)
        ]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=4)
        plan = plan_retention(artifacts, policy)
        pruned = names(plan.prune)
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))
        self.assertTrue(plan.protected <= names(plan.keep))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = build("pinned", utc(2026, 1, 1), pinned=True)
        floor = build("floor", utc(2026, 1, 2))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"floor"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            build("keep", utc(2026, 1, 3), size=1_000),
            build("pin", utc(2026, 1, 1), size=5_000, pinned=True),
            build("drop1", utc(2026, 1, 2), size=250),
            build("drop2", utc(2025, 12, 1), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)
        self.assertEqual(plan.retained_bytes, 6_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [build(f"a{i}", utc(2026, 1, 1, i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 30)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
