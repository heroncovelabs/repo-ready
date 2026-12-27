import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_154 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def kept(plan: RetentionPlan) -> list[str]:
    return [artifact.name for artifact in plan.keep]


def pruned(plan: RetentionPlan) -> list[str]:
    return [artifact.name for artifact in plan.prune]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 1, 1, 12), 1)

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day, sharing a day with "b".
        eastern = timezone(timedelta(hours=-5))
        artifacts = [
            art("a", at(2026, 1, 1, 23, 30, tz=eastern)),
            art("b", at(2026, 1, 2, 10)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(kept(plan), ["b"])
        self.assertEqual(pruned(plan), ["a"])

    def test_ordering_uses_absolute_time(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("utc", at(2026, 1, 1, 11)),
            art("offset", at(2026, 1, 1, 12, 30, tz=plus_two)),  # 10:30 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(kept(plan), ["utc"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-start", at(2026, 3, 1, 10, 0, 0)),
            art("h10-end", at(2026, 3, 1, 10, 59, 59)),
            art("h11-start", at(2026, 3, 1, 11, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(kept(plan), ["h11-start", "h10-end"])
        self.assertEqual(pruned(plan), ["h10-start"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("day1-late", at(2026, 3, 1, 23, 59, 59)),
            art("day2-early", at(2026, 3, 2, 0, 0, 0)),
            art("day2-late", at(2026, 3, 2, 18)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(kept(plan), ["day2-late", "day1-late"])
        self.assertEqual(pruned(plan), ["day2-early"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sat", at(2026, 3, 7, 12)),
            art("sun", at(2026, 3, 8, 23)),
            art("mon", at(2026, 3, 9, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(kept(plan), ["mon", "sun"])
        self.assertEqual(pruned(plan), ["sat"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-30", at(2026, 1, 30)),
            art("jan-31", at(2026, 1, 31, 23, 59)),
            art("feb-01", at(2026, 2, 1, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(kept(plan), ["feb-01"])
        plan = plan_retention(artifacts, RetentionPolicy(monthly=5, keep_latest=0))
        self.assertEqual(kept(plan), ["feb-01", "jan-31"])
        self.assertEqual(pruned(plan), ["jan-30"])

    def test_rules_combine_and_record_reasons(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [art(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(200)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        newest = artifacts[-1].name
        self.assertEqual(plan.reasons[newest], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertLessEqual(len(plan.keep), 2 + 3 + 2 + 2)
        self.assertEqual(kept(plan_retention(reversed(artifacts), policy)), kept(plan))


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 5, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(kept(plan), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", at(2026, 5, 1)), art("new", at(2026, 5, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(kept(plan), ["new"])

    def test_pinned_override_survives_zero_counts(self) -> None:
        artifacts = [
            art("release", at(2025, 1, 1), pinned=True),
            art("old", at(2025, 6, 1)),
            art("new", at(2026, 5, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(kept(plan), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_does_not_consume_bucket_or_floor(self) -> None:
        artifacts = [
            art("pinned-old", at(2026, 5, 1, 1), pinned=True),
            art("mid", at(2026, 5, 1, 2)),
            art("new", at(2026, 5, 1, 3)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(kept(plan), ["new", "pinned-old"])
        self.assertEqual(pruned(plan), ["mid"])

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("pinned", at(2026, 5, 1), pinned=True)
        latest = art("latest", at(2026, 5, 2))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"b{i:03d}", start + timedelta(hours=7 * i), pinned=i % 17 == 0) for i in range(150)
        ]
        for keep_latest in (0, 1, 5):
            plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=keep_latest))
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            Artifact("neg", at(2026, 1, 1), -1)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", at(2026, 1, 1)), art("dup", at(2026, 1, 2))], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 5, 3), size=1_000),
            art("pinned", at(2026, 5, 1), size=5_000, pinned=True),
            art("drop-a", at(2026, 5, 2), size=250),
            art("drop-b", at(2026, 4, 30), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(sorted(pruned(plan)), ["drop-a", "drop-b"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 5, i + 1), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=7))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan_retention([], RetentionPolicy()).reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
