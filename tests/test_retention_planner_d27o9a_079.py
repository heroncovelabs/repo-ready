import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_079 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 3, 1, 10, 59),
            art("b", 2026, 3, 1, 11, 0),
            art("c", 2026, 3, 1, 11, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_daily_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("late", 2026, 3, 1, 23, 59, 59),
            art("early", 2026, 3, 2, 0, 0, 0),
            art("noon", 2026, 3, 2, 12, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "noon"})
        self.assertEqual(plan.reasons["late"], ("daily",))

    def test_weekly_boundary_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1), 2026-01-05 a Monday (ISO week 2).
        artifacts = [
            art("mon_prev", 2025, 12, 29, 9),
            art("sun", 2026, 1, 4, 23),
            art("mon", 2026, 1, 5, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})
        self.assertEqual(names(plan.prune), {"mon_prev"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan_first", 2026, 1, 1),
            art("jan_last", 2026, 1, 31, 23, 59),
            art("feb", 2026, 2, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan_last", "feb"})

    def test_combined_policy_records_all_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"build-{i}", start + timedelta(hours=6 * i), 10) for i in range(40)
        ]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1, keep_latest=1)
        )
        newest = "build-39"
        self.assertEqual(plan.reasons[newest], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["build-38"], ("hourly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(names(plan.keep) & names(plan.prune))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("prev_day", 2026, 3, 2, 1, 30, tz=plus_two),
            art("same_day", 2026, 3, 2, 8, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"prev_day", "same_day"})

    def test_same_instant_different_offsets_share_bucket(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("utc", 2026, 3, 2, 3, 0),
            art("est", 2026, 3, 1, 22, 30, tz=minus_five),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"est"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 3, 1), 1)


class TestProtection(unittest.TestCase):
    def test_zero_counts_keep_only_safety_floor_and_pins(self) -> None:
        artifacts = [
            art("old_pinned", 2025, 1, 1, pinned=True),
            art("old", 2025, 6, 1),
            art("recent", 2026, 3, 1),
            art("newest", 2026, 3, 2),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"old_pinned", "recent", "newest"})
        self.assertEqual(names(plan.prune), {"old"})
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))
        self.assertEqual(plan.reasons["newest"], ("latest",))

    def test_default_policy_keeps_latest_artifact(self) -> None:
        artifacts = [art("a", 2026, 1, 1), art("b", 2026, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b"})

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("pinned_same_hour", 2026, 3, 1, 10, 5, pinned=True),
            art("newest_same_hour", 2026, 3, 1, 10, 50),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"pinned_same_hour", "newest_same_hour"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_protected_artifacts(self) -> None:
        pinned = art("pinned", 2025, 1, 1, pinned=True)
        newest = art("newest", 2026, 1, 1)
        policy = RetentionPolicy(keep_latest=1)
        for victim in (pinned, newest):
            tampered = RetentionPlan(keep=(), prune=(victim,), reasons={})
            with self.assertRaises(AssertionError):
                verify_plan(tampered, [pinned, newest], policy)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", 2026, 1, 1), art("dup", 2026, 1, 2)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 3, 3, size=1_000),
            art("pinned", 2026, 1, 1, size=5_000, pinned=True),
            art("drop1", 2026, 3, 1, size=250),
            art("drop2", 2026, 2, 1, size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", 2026, 1, 1, size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
