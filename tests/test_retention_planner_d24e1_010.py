import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_010 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(
    name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC
) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 12), 1)

    def test_offsets_normalised_to_utc_buckets(self) -> None:
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("late-utc", 2025, 12, 31, 23, 45),
            art("offset", 2026, 1, 1, 1, 30, tz=plus_two),
            art("early-utc", 2025, 12, 31, 22, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late-utc"})
        self.assertEqual(names(plan.prune), {"offset", "early-utc"})

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("utc", 2026, 3, 1, 12, 0),
            art("eastern", 2026, 3, 1, 8, 0, tz=minus_five),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"eastern"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-59", 2026, 5, 4, 10, 59, 59),
            art("h11-00", 2026, 5, 4, 11, 0, 0),
            art("h11-30", 2026, 5, 4, 11, 30, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-30", "h10-59"})
        self.assertEqual(plan.reasons["h10-59"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 5, 4, 23, 59, 59),
            art("after", 2026, 5, 5, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after"})

    def test_weekly_boundary_sunday_to_monday(self) -> None:
        # 2026-05-10 is a Sunday; 2026-05-11 starts a new ISO week.
        artifacts = [
            art("mon", 2026, 5, 11, 0, 0),
            art("sun", 2026, 5, 10, 23, 0),
            art("sat", 2026, 5, 9, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_weekly_boundary_across_iso_year(self) -> None:
        # 2026-01-01 (Thursday) belongs to ISO week 2026-W01, as does 2025-12-29.
        artifacts = [
            art("jan1", 2026, 1, 1, 9, 0),
            art("dec29", 2025, 12, 29, 9, 0),
            art("dec28", 2025, 12, 28, 9, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan1", "dec28"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("mar1", 2026, 3, 1, 0, 0),
            art("feb28", 2026, 2, 28, 23, 59),
            art("feb1", 2026, 2, 1, 0, 0),
            art("jan15", 2026, 1, 15, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar1", "feb28"})
        self.assertEqual(names(plan.prune), {"feb1", "jan15"})

    def test_tiers_combine(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        artifacts = [Artifact(f"b{i:03d}", start - timedelta(hours=6 * i), 10) for i in range(300)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        kept = names(plan.keep)
        self.assertEqual(plan.reasons["b000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertIn("b001", kept)  # second hourly bucket
        self.assertIn("b004", kept)  # newest on 2026-06-29 (daily)
        self.assertIn("b008", kept)  # newest on 2026-06-28 (daily)
        self.assertEqual(len(plan.keep) + len(plan.prune), 300)
        self.assertEqual(len([a for a in plan.keep if "monthly" in plan.reasons[a.name]]), 3)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("new", 2026, 7, 3, 12, 0, size=10),
            art("mid", 2026, 7, 2, 12, 0, size=20),
            art("old-pinned", 2026, 7, 1, 12, 0, size=40, pinned=True),
            art("oldest", 2026, 6, 1, 12, 0, size=80),
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"new", "mid", "old-pinned"})
        self.assertEqual(names(plan.prune), {"oldest"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(plan.reasons["new"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"new", "mid", "old-pinned"}))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("a", 2026, 7, 1, 18, 0),
            art("b-pinned", 2026, 7, 1, 12, 0, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b-pinned"})
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_inventory_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        pinned = self.artifacts[2]
        latest = self.artifacts[0]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"new"})))
        verify_plan(RetentionPlan(keep=(), prune=(self.artifacts[3],)))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            art("x", 2026, 1, 1, size=-5)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", 2026, 1, 1), art("dup", 2026, 1, 2)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 8, 2, 0, 0, size=1_000),
            art("drop1", 2026, 8, 1, 0, 0, size=2_048),
            art("drop2", 2026, 7, 31, 0, 0, size=4_096),
            art("pin", 2026, 7, 30, 0, 0, size=8_192, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 2_048 + 4_096)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
