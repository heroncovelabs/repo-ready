import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_064 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12, 0))

    def test_offset_timestamp_normalised_to_utc(self) -> None:
        local = datetime(2026, 3, 1, 1, 30, tzinfo=timezone(timedelta(hours=2)))
        artifact = art("a", local)
        self.assertEqual(artifact.created_at, datetime(2026, 2, 28, 23, 30, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_month_bucket_uses_utc_not_local_offset(self) -> None:
        # 01:30 on March 1st at +02:00 is still February in UTC.
        feb_late = art("feb-late", datetime(2026, 3, 1, 1, 30, tzinfo=timezone(timedelta(hours=2))))
        feb_early = art("feb-early", datetime(2026, 2, 10, tzinfo=UTC))
        mar = art("mar", datetime(2026, 3, 2, tzinfo=UTC))
        plan = plan_retention([feb_late, feb_early, mar], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb-late"})
        self.assertEqual(names(plan.prune), {"feb-early"})


class TestBuckets(unittest.TestCase):
    def test_hour_boundary_splits_buckets(self) -> None:
        before = art("before", datetime(2026, 5, 4, 10, 59, 59, tzinfo=UTC))
        at = art("at", datetime(2026, 5, 4, 11, 0, 0, tzinfo=UTC))
        same_hour = art("same-hour", datetime(2026, 5, 4, 10, 0, 0, tzinfo=UTC))
        plan = plan_retention([before, at, same_hour], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"at", "before"})
        self.assertEqual(names(plan.prune), {"same-hour"})

    def test_day_boundary_at_midnight(self) -> None:
        late = art("late", datetime(2026, 5, 3, 23, 59, tzinfo=UTC))
        midnight = art("midnight", datetime(2026, 5, 4, 0, 0, tzinfo=UTC))
        earlier = art("earlier", datetime(2026, 5, 3, 8, 0, tzinfo=UTC))
        plan = plan_retention([late, midnight, earlier], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"midnight", "late"})

    def test_iso_week_boundary_between_sunday_and_monday(self) -> None:
        sunday = art("sunday", datetime(2026, 5, 3, 23, 0, tzinfo=UTC))
        monday = art("monday", datetime(2026, 5, 4, 1, 0, tzinfo=UTC))
        saturday = art("saturday", datetime(2026, 5, 2, 12, 0, tzinfo=UTC))
        plan = plan_retention([sunday, monday, saturday], RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday"})
        plan = plan_retention([sunday, monday, saturday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})

    def test_combined_gfs_counts(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(240)]
        policy = RetentionPolicy(hourly=3, daily=4, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        reasons = plan.reasons
        self.assertEqual(sum("hourly" in r for r in reasons.values()), 3)
        self.assertEqual(sum("daily" in r for r in reasons.values()), 4)
        self.assertEqual(sum("weekly" in r for r in reasons.values()), 2)
        self.assertEqual(sum("monthly" in r for r in reasons.values()), 2)
        self.assertEqual(len(plan.keep) + len(plan.prune), 240)
        self.assertEqual(names(plan.keep) & names(plan.prune), set())

    def test_plan_is_independent_of_input_order(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", start + timedelta(hours=5 * i)) for i in range(50)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(artifacts[::-1], policy))

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b5"})

    def test_pinned_artifact_overrides_zero_counts(self) -> None:
        artifacts = [replace(a, pinned=True) if a.name == "b0" else a for a in self.artifacts]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0"})
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertIn("b0", plan.protected)

    def test_pinned_artifact_outside_buckets_is_kept(self) -> None:
        artifacts = [replace(a, pinned=True) if a.name == "b1" else a for a in self.artifacts]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=1))
        self.assertEqual(names(plan.keep), {"b5", "b4", "b1"})
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        plain = art("x", datetime(2026, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=(), prune=(plain,), protected=frozenset({"x"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5, keep_latest=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]
        artifacts[0] = replace(artifacts[0], pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        # Kept: b5 (60), b4 (50), pinned b0 (10); pruned: b1..b3 = 20 + 30 + 40.
        self.assertEqual(names(plan.prune), {"b1", "b2", "b3"})
        self.assertEqual(plan.reclaimed_bytes, 90)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", start + timedelta(days=i), size=1024) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
