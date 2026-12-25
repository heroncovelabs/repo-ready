import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_179 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 1, 1, 10, 5), 10),
            Artifact("b", _at(2026, 1, 1, 10, 45), 10),
            Artifact("c", _at(2026, 1, 1, 11, 0), 10),
            Artifact("d", _at(2026, 1, 1, 9, 59), 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["c", "b"])
        self.assertEqual(_names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after", _at(2026, 3, 2, 0, 0, 0), 1),
            Artifact("older", _at(2026, 3, 1, 1, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["older"])

    def test_timezone_aware_timestamps_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-02 01:00 +02:00 is 2026-03-01 23:00 UTC.
            Artifact("local", _at(2026, 3, 2, 1, 0, tz=plus_two), 1),
            Artifact("utc", _at(2026, 3, 1, 22, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["local"])
        self.assertEqual(_names(plan.prune), ["utc"])

    def test_naive_timestamp_rejected(self) -> None:
        artifacts = [Artifact("naive", datetime(2026, 1, 1), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            Artifact("sunday", _at(2026, 1, 4, 23, 0), 1),
            Artifact("monday", _at(2026, 1, 5, 0, 0), 1),
            Artifact("saturday", _at(2026, 1, 3, 12, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["monday", "sunday"])
        self.assertEqual(_names(plan.prune), ["saturday"])

    def test_monthly_boundary_and_combined_reasons(self) -> None:
        artifacts = [
            Artifact("jan-end", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb-start", _at(2026, 2, 1, 0, 0), 1),
            Artifact("jan-mid", _at(2026, 1, 15, 0, 0), 1),
            Artifact("dec", _at(2025, 12, 20, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["feb-start", "jan-end"])
        self.assertEqual(plan.reasons["feb-start"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["jan-end"], ("monthly",))
        self.assertEqual(_names(plan.prune), ["jan-mid", "dec"])

    def test_pinned_and_latest_survive_zero_counts(self) -> None:
        start = _at(2026, 5, 1)
        artifacts = [
            Artifact(f"build-{i}", start + timedelta(hours=i), 100, pinned=(i == 0)) for i in range(5)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["build-4", "build-3", "build-0"])
        self.assertEqual(plan.reasons["build-0"], ("pinned",))
        self.assertEqual(plan.reasons["build-4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"build-0", "build-3", "build-4"}))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            Artifact("new", _at(2026, 6, 1, 12, 30), 5),
            Artifact("old-pinned", _at(2026, 6, 1, 12, 10), 7, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep", _at(2026, 7, 2), 1_000),
            Artifact("drop-1", _at(2026, 7, 1, 12), 2_500),
            Artifact("drop-2", _at(2026, 7, 1, 6), 4_000),
            Artifact("pin", _at(2026, 6, 1), 9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["drop-1", "drop-2"])
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        pinned = Artifact("pin", _at(2026, 1, 1), 1, pinned=True)
        latest = Artifact("latest", _at(2026, 1, 2), 1)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))

    def test_no_protected_artifact_pruned_across_policies(self) -> None:
        start = _at(2026, 1, 1)
        artifacts = [
            Artifact(f"b{i}", start + timedelta(hours=7 * i), i, pinned=(i % 9 == 0)) for i in range(60)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=4),
        ):
            plan = plan_retention(artifacts, policy)
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)

    def test_invalid_policy_and_duplicates_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        duplicate = [Artifact("x", _at(2026, 1, 1), 1), Artifact("x", _at(2026, 1, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(duplicate, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
