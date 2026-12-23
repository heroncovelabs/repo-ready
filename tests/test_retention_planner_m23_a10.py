import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_a10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", utc(2026, 1, 1, 10, 5)),
            art("b", utc(2026, 1, 1, 10, 55)),
            art("c", utc(2026, 1, 1, 11, 0)),
            art("d", utc(2026, 1, 1, 9, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", utc(2026, 1, 1, 23, 59, 59)),
            art("after", utc(2026, 1, 2, 0, 0, 0)),
            art("older", utc(2026, 1, 1, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["older"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday.
        artifacts = [
            art("sun", utc(2026, 1, 4, 23)),
            art("mon", utc(2026, 1, 5, 1)),
            art("sat", utc(2026, 1, 3, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", utc(2026, 1, 31, 23, 59)),
            art("feb-start", utc(2026, 2, 1, 0, 0)),
            art("jan-mid", utc(2026, 1, 15)),
            art("dec", utc(2025, 12, 20)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-start", "jan-end"])
        self.assertEqual(names(plan.prune), ["jan-mid", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        base = utc(2026, 3, 10, 12)
        artifacts = [art(f"h{i}", base - timedelta(hours=i)) for i in range(72)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=3, daily=3, weekly=1, monthly=1, keep_latest=0)
        )
        self.assertEqual(plan.reasons["h0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["h2"], ("hourly",))
        # Newest artifact of 2026-03-09 and 2026-03-08 are at 23:00.
        self.assertEqual(plan.reasons["h13"], ("daily",))
        self.assertEqual(plan.reasons["h37"], ("daily",))
        self.assertEqual(len(plan.keep), 5)
        self.assertEqual(len(plan.prune), 67)


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # Local 2026-01-02 01:00+02:00 is 2026-01-01 23:00 UTC.
        artifacts = [
            art("local-next-day", datetime(2026, 1, 2, 1, 0, tzinfo=plus_two)),
            art("utc-same-day", utc(2026, 1, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local-next-day"])
        self.assertEqual(names(plan.prune), ["utc-same-day"])

    def test_ordering_compares_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("east", utc(2026, 1, 1, 12)),
            art("west", datetime(2026, 1, 1, 8, tzinfo=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("new", utc(2026, 1, 3)),
            art("old-pinned", utc(2025, 1, 1), pinned=True),
            art("mid", utc(2026, 1, 2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertIn("old-pinned", plan.protected)

    def test_pinned_overrides_tier_pruning(self) -> None:
        artifacts = [
            art("a", utc(2026, 1, 1, 10, 50)),
            art("b", utc(2026, 1, 1, 10, 10), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "b"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"x{i}", utc(2026, 1, 1) - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["x0", "x1"])
        self.assertEqual(plan.protected, frozenset({"x0", "x1"}))
        self.assertEqual(names(plan.prune), ["x2", "x3", "x4"])

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", utc(2026, 1, 1)), art("new", utc(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_no_protected_artifact_is_pruned(self) -> None:
        base = utc(2026, 6, 1)
        artifacts = [
            art(f"a{i}", base - timedelta(hours=7 * i), pinned=i % 9 == 0) for i in range(200)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, keep_latest=4))
        pruned = set(names(plan.prune))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)

    def test_verify_plan_rejects_pruned_pinned_or_protected(self) -> None:
        pinned = art("p", utc(2026, 1, 1), pinned=True)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        floor = art("f", utc(2026, 1, 1))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        artifacts = [
            art("keep", utc(2026, 1, 3), size=1_000),
            art("drop1", utc(2026, 1, 2), size=250),
            art("drop2", utc(2026, 1, 1), size=750),
            art("pinned", utc(2025, 1, 1), size=10_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_zero_when_nothing_pruned(self) -> None:
        plan = plan_retention([art("only", utc(2026, 1, 1), size=5)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_non_int_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=True)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", utc(2026, 1, 1), size=-1)], RetentionPolicy())

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("a", utc(2026, 1, 1)), art("a", utc(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
