import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_052 import (
    Artifact,
    RetentionError,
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


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", _at(2026, 1, 1), -1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("a", _at(2026, 1, 1), 1), Artifact("a", _at(2026, 1, 2), 1)]
        with self.assertRaises(RetentionError):
            plan_retention(artifacts, RetentionPolicy())


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("h10a", _at(2026, 3, 1, 10, 5), 1),
            Artifact("h10b", _at(2026, 3, 1, 10, 55), 1),
            Artifact("h11", _at(2026, 3, 1, 11, 0), 1),
            Artifact("h09", _at(2026, 3, 1, 9, 59, 59), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h11", "h10b"])
        self.assertEqual(_names(plan.prune), ["h10a", "h09"])
        self.assertEqual(plan.reasons["h10b"], ("hourly",))

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after", _at(2026, 3, 2, 0, 0, 0), 1),
            Artifact("earlier", _at(2026, 3, 1, 8), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["earlier"])

    def test_weekly_bucket_boundary_is_iso_monday(self) -> None:
        # 2026-03-01 is a Sunday; 2026-03-02 is the following Monday.
        artifacts = [
            Artifact("sun", _at(2026, 3, 1, 23), 1),
            Artifact("mon", _at(2026, 3, 2, 1), 1),
            Artifact("sat", _at(2026, 2, 28, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["sat"])

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            Artifact("jan-end", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb-start", _at(2026, 2, 1, 0, 0), 1),
            Artifact("jan-mid", _at(2026, 1, 15), 1),
            Artifact("dec", _at(2025, 12, 31), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["feb-start", "jan-end"])
        self.assertEqual(_names(plan.prune), ["jan-mid", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = _at(2026, 1, 1)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(200)
        ]
        policy = RetentionPolicy(hourly=3, daily=4, weekly=3, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        newest = "b199"
        self.assertEqual(plan.reasons[newest], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertEqual(sum(1 for r in plan.reasons.values() if "daily" in r), 4)
        self.assertEqual(sum(1 for r in plan.reasons.values() if "weekly" in r), 3)
        self.assertEqual(sum(1 for r in plan.reasons.values() if "monthly" in r), 2)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # Local 2026-03-02 01:30 at +02:00 is 2026-03-01 23:30 UTC.
        artifacts = [
            Artifact("local-next-day", _at(2026, 3, 2, 1, 30, tz=plus_two), 1),
            Artifact("utc-same-day", _at(2026, 3, 1, 22, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["local-next-day"])
        self.assertEqual(_names(plan.prune), ["utc-same-day"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            Artifact("utc", _at(2026, 3, 1, 12), 1),
            Artifact("est", _at(2026, 3, 1, 8, tz=minus_five), 1),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), ["est"])


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = _at(2026, 1, 1)
        self.artifacts = [
            Artifact(f"b{i}", start + timedelta(days=i), 100 + i, pinned=(i == 0))
            for i in range(6)
        ]

    def test_zero_counts_keep_latest_floor_and_pins(self) -> None:
        policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, keep_latest=2)
        plan = plan_retention(self.artifacts, policy)
        self.assertEqual(_names(plan.keep), ["b5", "b4", "b0"])
        self.assertEqual(plan.protected, frozenset({"b5", "b4", "b0"}))
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_pinned_overrides_tier_pruning(self) -> None:
        artifacts = [
            Artifact("old-pinned", _at(2026, 3, 1, 1), 50, pinned=True),
            Artifact("new", _at(2026, 3, 1, 2), 50),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(plan.prune, ())

    def test_everything_pruned_without_floor_or_pins(self) -> None:
        artifacts = [dataclasses.replace(a, pinned=False) for a in self.artifacts]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 6)

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = Artifact("p", _at(2026, 1, 1), 1, pinned=True)
        unsafe = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionError):
            verify_plan(unsafe)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = Artifact("l", _at(2026, 1, 1), 1)
        unsafe = RetentionPlan(keep=(), prune=(latest,), reasons={}, protected=frozenset({"l"}))
        with self.assertRaises(RetentionError):
            verify_plan(unsafe)

    def test_no_protected_artifact_pruned_across_policies(self) -> None:
        for keep_latest in range(0, 8):
            for daily in range(0, 4):
                policy = RetentionPolicy(daily=daily, keep_latest=keep_latest)
                plan = plan_retention(self.artifacts, policy)
                pruned = set(_names(plan.prune))
                self.assertFalse(pruned & plan.protected)
                self.assertFalse(any(a.pinned for a in plan.prune))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 1, 1), 1_000),
            Artifact("b", _at(2026, 1, 2), 2_500),
            Artifact("c", _at(2026, 1, 3), 4_000, pinned=True),
            Artifact("d", _at(2026, 1, 4), 8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["b", "a"])
        self.assertEqual(plan.reclaimed_bytes, 3_500)
        self.assertEqual(plan.retained_bytes, 12_000)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        artifacts = [Artifact("a", _at(2026, 1, 1), 1_000)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
