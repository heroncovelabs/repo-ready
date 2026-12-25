import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_104 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_offsets_normalised_to_utc_for_bucketing(self) -> None:
        # 23:30 at -05:00 is 04:30 UTC on the next day, same day as "b".
        behind = timezone(timedelta(hours=-5))
        artifacts = [
            art("a", datetime(2026, 1, 1, 23, 30, tzinfo=behind)),
            art("b", datetime(2026, 1, 2, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_newest_determined_by_utc_instant(self) -> None:
        ahead = timezone(timedelta(hours=9))
        artifacts = [
            art("tokyo", datetime(2026, 1, 1, 18, 0, tzinfo=ahead)),  # 09:00 UTC
            art("utc", datetime(2026, 1, 1, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"utc"})


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 10, 8, 0, tzinfo=UTC)
        artifacts = [
            art("h8a", base + timedelta(minutes=5)),
            art("h8b", base + timedelta(minutes=59, seconds=59)),
            art("h9", base + timedelta(hours=1)),
            art("h10", base + timedelta(hours=2, minutes=30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h10", "h9"})
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h10", "h9", "h8b"})

    def test_daily_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("before", datetime(2026, 3, 10, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 11, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_weekly_uses_iso_weeks(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),  # Sunday, ISO week 10
            art("mon", datetime(2026, 3, 9, 1, 0, tzinfo=UTC)),  # Monday, ISO week 11
            art("tue", datetime(2026, 3, 10, 1, 0, tzinfo=UTC)),  # ISO week 11
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tue", "sun"})
        self.assertEqual(names(plan.prune), {"mon"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb2", datetime(2026, 2, 15, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb2"})
        self.assertEqual(names(plan.prune), {"jan", "feb1"})

    def test_combined_policy_records_reasons(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(hours=6 * i)) for i in range(40)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        self.assertEqual(plan.reasons["a0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertIn("hourly", plan.reasons["a1"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts)], RetentionPolicy())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        self.artifacts = [
            art(f"b{i}", base - timedelta(days=i), size=10 * (i + 1), pinned=(i == 7))
            for i in range(10)
        ]

    def test_zero_counts_keep_latest_floor_and_pins(self) -> None:
        policy = RetentionPolicy(keep_latest=3)
        plan = plan_retention(self.artifacts, policy)
        self.assertEqual(names(plan.keep), {"b0", "b1", "b2", "b7"})
        self.assertEqual(plan.reasons["b7"], ("pinned",))
        self.assertEqual(plan.reasons["b0"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b0", "b1", "b2", "b7"}))

    def test_pinned_kept_with_zero_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b7"})

    def test_pinned_overrides_bucket_pruning(self) -> None:
        ts = datetime(2026, 3, 10, 12, tzinfo=UTC)
        artifacts = [
            art("new", ts + timedelta(minutes=30)),
            art("old", ts, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"new", "old"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("l", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"})))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        for keep_latest in range(12):
            plan = plan_retention(self.artifacts, RetentionPolicy(daily=2, keep_latest=keep_latest))
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("drop1", base - timedelta(days=1), size=250),
            art("drop2", base - timedelta(days=2), size=750),
            art("pin", base - timedelta(days=3), size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(days=i), size=42) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
