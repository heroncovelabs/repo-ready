import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_258 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


NO_FLOOR = RetentionPolicy(keep_latest=0)


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 1, 1, 10, 5),
            art("b", 2026, 1, 1, 10, 50),
            art("c", 2026, 1, 1, 11, 0),
            art("d", 2026, 1, 1, 12, 30),
        ]
        plan = plan_retention(artifacts, replace(NO_FLOOR, hourly=2))
        self.assertEqual(names(plan.keep), ["d", "c"])
        self.assertEqual(names(plan.prune), ["b", "a"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("late", 2026, 3, 1, 23, 59, 59),
            art("early", 2026, 3, 2, 0, 0, 0),
            art("older", 2026, 3, 1, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, replace(NO_FLOOR, daily=2))
        self.assertEqual(names(plan.keep), ["early", "late"])
        self.assertEqual(names(plan.prune), ["older"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday (week 2).
        artifacts = [
            art("sun", 2026, 1, 4, 23),
            art("mon", 2026, 1, 5, 1),
            art("sat", 2026, 1, 3, 12),
            art("prev", 2025, 12, 29, 12),
        ]
        plan = plan_retention(artifacts, replace(NO_FLOOR, weekly=2))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat", "prev"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", 2026, 1, 31, 23, 59),
            art("feb-start", 2026, 2, 1, 0, 0),
            art("jan-mid", 2026, 1, 15),
            art("dec", 2025, 12, 20),
        ]
        plan = plan_retention(artifacts, replace(NO_FLOOR, monthly=3))
        self.assertEqual(names(plan.keep), ["feb-start", "jan-end", "dec"])
        self.assertEqual(names(plan.prune), ["jan-mid"])

    def test_combined_periods_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"build-{i}", start + timedelta(hours=6 * i), 10) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=1, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["build-39"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["build-38"], ("hourly",))
        self.assertEqual(plan.reasons["build-35"], ("daily",))
        self.assertEqual(plan.reasons["build-31"], ("daily",))
        self.assertEqual(names(plan.keep), ["build-39", "build-38", "build-35", "build-31"])
        self.assertEqual(len(plan.prune), 36)
        self.assertNotIn("build-37", plan.reasons)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"x{i}", 2026, 1, 1 + i) for i in range(5)]
        policy = RetentionPolicy(daily=2)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(artifacts[::-1], policy))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local", 2026, 5, 2, 1, 30, tz=plus_two),
            art("utc", 2026, 5, 1, 22, 0),
        ]
        plan = plan_retention(artifacts, replace(NO_FLOOR, daily=1))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_ordering_compares_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("ny", 2026, 5, 1, 8, tz=minus_five),  # 13:00 UTC
            art("utc", 2026, 5, 1, 12),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["ny"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 1, 1), 1)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"b{i}", 2026, 1, 1, i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [
            art("old-release", 2024, 6, 1, pinned=True),
            art("new", 2026, 1, 1),
            art("mid", 2025, 1, 1),
        ]
        plan = plan_retention(artifacts, NO_FLOOR)
        self.assertEqual(names(plan.keep), ["old-release"])
        self.assertEqual(names(plan.prune), ["new", "mid"])
        self.assertEqual(plan.reasons["old-release"], ("pinned",))

    def test_pinned_artifact_never_pruned_when_outside_buckets(self) -> None:
        artifacts = [art(f"d{i}", 2026, 2, 1 + i, pinned=(i == 0)) for i in range(10)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=1))
        self.assertIn("d0", names(plan.keep))
        self.assertTrue(all(not a.pinned for a in plan.prune))
        self.assertFalse(plan.protected & set(names(plan.prune)))

    def test_verify_plan_rejects_protected_deletion(self) -> None:
        pinned = art("pinned", 2026, 1, 1, pinned=True)
        latest = art("latest", 2026, 1, 2)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan((), (pinned,), {}, frozenset()))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan((), (latest,), {}, frozenset({"latest"})))

    def test_invalid_policy_and_duplicates_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", 2026, 1, 1), art("dup", 2026, 1, 2)], NO_FLOOR)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 1, 3, size=1_000),
            art("p1", 2026, 1, 2, size=250),
            art("p2", 2026, 1, 1, size=4_096),
            art("pin", 2025, 1, 1, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["p1", "p2"])
        self.assertEqual(plan.reclaimed_bytes, 4_346)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"m{i}", 2026, 1 + i, 1, size=500) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=12))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
