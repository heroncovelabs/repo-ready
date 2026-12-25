import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_172 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *ts: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*ts, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_timestamps_normalised_to_utc(self) -> None:
        artifact = art("a", 2026, 1, 1, 1, 30, tz=timezone(timedelta(hours=2)))
        self.assertEqual(artifact.created_at, datetime(2025, 12, 31, 23, 30, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_daily_buckets_use_utc_dates(self) -> None:
        # Local date is 2026-01-01 but the UTC date is 2025-12-31: two distinct days.
        offset = art("offset", 2026, 1, 1, 1, 30, tz=timezone(timedelta(hours=2)))
        utc = art("utc", 2026, 1, 1, 0, 10)
        plan = plan_retention([offset, utc], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"offset", "utc"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-start", 2026, 3, 4, 10, 0, 0),
            art("h10-end", 2026, 3, 4, 10, 59, 59),
            art("h11-start", 2026, 3, 4, 11, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-start", "h10-end"})
        self.assertEqual(names(plan.prune), {"h10-start"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 3, 4, 23, 59, 59),
            art("midnight", 2026, 3, 5, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"midnight"})

    def test_weekly_uses_iso_weeks(self) -> None:
        artifacts = [
            art("sunday", 2026, 3, 8, 12),  # ISO week 10
            art("saturday", 2026, 3, 7, 12),  # ISO week 10
            art("monday", 2026, 3, 9, 0),  # ISO week 11
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})
        self.assertEqual(names(plan.prune), {"saturday"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", 2026, 1, 31, 23, 59),
            art("jan-mid", 2026, 1, 15),
            art("feb-start", 2026, 2, 1, 0, 0),
            art("dec", 2025, 12, 20),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-start", "jan-end"})

    def test_granularities_combine(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"b{i}", start + timedelta(hours=6 * i), 10) for i in range(60)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1, keep_latest=0))
        newest = artifacts[-1].name
        self.assertEqual(plan.reasons[newest], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(sum("hourly" in r for r in plan.reasons.values()), 2)
        self.assertEqual(sum("daily" in r for r in plan.reasons.values()), 3)
        self.assertEqual(sum("weekly" in r for r in plan.reasons.values()), 2)
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)


class TestSafetyRules(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("old-pinned", 2025, 6, 1, pinned=True),
            art("a", 2026, 1, 1),
            art("b", 2026, 1, 2),
            art("c", 2026, 1, 3),
        ]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"old-pinned", "b", "c"})
        self.assertEqual(plan.reasons["c"], ("latest",))
        self.assertEqual(names(plan.prune), {"a"})

    def test_zero_counts_and_zero_floor_still_keep_pinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("pinned-same-hour", 2026, 1, 1, 10, 5, pinned=True),
            art("newest", 2026, 1, 1, 10, 50),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"pinned-same-hour", "newest"})
        self.assertEqual(plan.prune, ())

    def test_protected_set_never_pruned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.protected, frozenset({"old-pinned", "c"}))
        self.assertFalse(plan.protected & names(plan.prune))
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", 2026, 1, 1)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 1, 3, size=1_000),
            art("prune-1", 2026, 1, 2, size=250),
            art("prune-2", 2026, 1, 1, size=750),
            art("pinned", 2025, 1, 1, size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"prune-1", "prune-2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", 2026, 1, 1, size=10), art("b", 2026, 1, 2, size=20)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", 2026, 1, 1, size=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
