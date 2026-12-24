import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_010 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            art("a", datetime(2026, 1, 1, 12, 0))

    def test_offsets_are_normalized_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30+02:00 on Mar 2 is 23:30 UTC on Mar 1, the same UTC day as "b".
        artifacts = [
            art("a", datetime(2026, 3, 2, 1, 30, tzinfo=plus_two)),
            art("b", datetime(2026, 3, 1, 12, 0, tzinfo=UTC)),
            art("c", datetime(2026, 2, 28, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c"])
        self.assertEqual(names(plan.prune), ["b"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
        artifacts = [
            art("h10a", base),
            art("h10b", base + timedelta(minutes=59, seconds=59)),
            art("h11", base + timedelta(hours=1)),
            art("h09", base - timedelta(seconds=1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a", "h09"])

    def test_day_boundary_splits_buckets(self) -> None:
        artifacts = [
            art("midnight", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
            art("late", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2026, 5, 1, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_iso_week_boundary_starts_monday(self) -> None:
        # 2026-01-04 is a Sunday; 2026-01-05 is the Monday starting ISO week 2.
        artifacts = [
            art("monday", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),
            art("sunday", datetime(2026, 1, 4, 23, 59, tzinfo=UTC)),
            art("thursday", datetime(2026, 1, 1, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["thursday"])

    def test_month_boundary_and_combined_tiers(self) -> None:
        artifacts = [
            art("mar1", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb28", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
            art("feb10", datetime(2026, 2, 10, 8, 0, tzinfo=UTC)),
            art("jan15", datetime(2026, 1, 15, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, monthly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar1", "feb28", "jan15"])
        self.assertEqual(names(plan.prune), ["feb10"])
        self.assertEqual(plan.reasons["mar1"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["jan15"], ("monthly",))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 6, 1, tzinfo=UTC)
        self.artifacts = [
            art(f"build-{i}", base + timedelta(days=i), size=10 * (i + 1)) for i in range(5)
        ]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["build-4", "build-3"])
        self.assertEqual(plan.protected, frozenset({"build-4", "build-3"}))

    def test_pinned_kept_with_zero_counts_and_no_floor(self) -> None:
        artifacts = self.artifacts + [
            art("release", datetime(2025, 1, 1, tzinfo=UTC), size=999, pinned=True)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertTrue(all(not a.pinned for a in plan.prune))

    def test_pinned_override_beats_tier_selection(self) -> None:
        artifacts = [
            art("new", datetime(2026, 6, 1, 12, tzinfo=UTC)),
            art("old", datetime(2026, 6, 1, 8, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        pinned = art("pinned", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        floor = art("floor", datetime(2026, 1, 2, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(
                RetentionPlan(keep=(), prune=(floor,), reasons={}, protected=frozenset({"floor"}))
            )

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(RetentionError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)
        duplicate = art("build-0", datetime(2020, 1, 1, tzinfo=UTC))
        with self.assertRaises(RetentionError):
            plan_retention(self.artifacts + [duplicate], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        base = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [
            art("a", base + timedelta(days=3), size=1_000),
            art("b", base + timedelta(days=2), size=2_000, pinned=True),
            art("c", base + timedelta(days=1), size=3_000),
            art("d", base, size=4_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "d"])
        self.assertEqual(plan.reclaimed_bytes, 7_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", datetime(2026, 6, 1, tzinfo=UTC), size=500)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
