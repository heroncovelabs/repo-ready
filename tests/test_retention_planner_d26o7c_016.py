import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_016 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 12), 1)

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC the next day, sharing a day with "b".
        minus_five = timezone(timedelta(hours=-5))
        a = art("a", 2026, 3, 9, 23, 30, tz=minus_five)
        b = art("b", 2026, 3, 10, 6, 0)
        c = art("c", 2026, 3, 9, 12, 0)
        plan = plan_retention([a, b, c], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b", "c"})
        self.assertEqual(names(plan.prune), {"a"})

    def test_mixed_offsets_ordered_by_instant(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        early = art("early", 2026, 3, 10, 13, 0, tz=plus_two)  # 11:00 UTC
        late = art("late", 2026, 3, 10, 12, 0)
        plan = plan_retention([early, late], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"late"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        a = art("a", 2026, 5, 1, 10, 59, 59)
        b = art("b", 2026, 5, 1, 11, 0, 0)
        c = art("c", 2026, 5, 1, 11, 30, 0)
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})
        self.assertEqual(plan.reasons["c"], ("hourly",))

    def test_day_boundary(self) -> None:
        a = art("a", 2026, 5, 1, 23, 59, 59)
        b = art("b", 2026, 5, 2, 0, 0, 0)
        plan = plan_retention([a, b], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b"})
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})

    def test_iso_week_boundary(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday (week 2).
        sunday = art("sunday", 2026, 1, 4, 23, 0)
        saturday = art("saturday", 2026, 1, 3, 12, 0)
        monday = art("monday", 2026, 1, 5, 1, 0)
        plan = plan_retention([sunday, saturday, monday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})
        self.assertEqual(names(plan.prune), {"saturday"})

    def test_month_boundary(self) -> None:
        jan_end = art("jan_end", 2026, 1, 31, 23, 59)
        jan_start = art("jan_start", 2026, 1, 1, 0, 0)
        feb = art("feb", 2026, 2, 1, 0, 0)
        plan = plan_retention([jan_end, jan_start, feb], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb", "jan_end"})

    def test_tiers_combine(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        artifacts = [Artifact(f"b{i}", start - timedelta(hours=6 * i), 10) for i in range(40)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0))
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertIn("hourly", plan.reasons["b1"])
        # b4 is the newest build on 2026-06-29, the second occupied day.
        self.assertIn("daily", plan.reasons["b4"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(names(plan.keep) & names(plan.prune))


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_pinned_and_latest(self) -> None:
        artifacts = [
            art("new", 2026, 7, 3),
            art("mid", 2026, 7, 2),
            art("old", 2026, 7, 1, pinned=True),
            art("older", 2026, 6, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"new", "old"})
        self.assertEqual(plan.reasons["new"], ("latest",))
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"new", "old"}))

    def test_pinned_overrides_policy_without_floor(self) -> None:
        artifacts = [art("a", 2026, 7, 3, pinned=True), art("b", 2026, 7, 2, pinned=True), art("c", 2026, 7, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(names(plan.prune), {"c"})

    def test_safety_floor_larger_than_tiers(self) -> None:
        artifacts = [art(f"x{i}", 2026, 7, 1, 12, i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=3))
        self.assertEqual(names(plan.keep), {"x4", "x3", "x2"})

    def test_verify_rejects_pruning_protected(self) -> None:
        pinned = art("p", 2026, 7, 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        floor = art("f", 2026, 7, 2)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))

    def test_verify_rejects_overlapping_sets(self) -> None:
        a = art("a", 2026, 7, 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(a,), prune=(a,), protected=frozenset()))

    def test_no_protected_artifact_pruned_across_policies(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"a{i}", start + timedelta(hours=7 * i), 1, pinned=i % 9 == 0) for i in range(60)]
        for counts in [(0, 0, 0, 0, 0), (1, 1, 1, 1, 2), (3, 0, 2, 0, 5)]:
            policy = RetentionPolicy(*counts)
            plan = plan_retention(artifacts, policy)
            self.assertFalse(any(artifact.pinned for artifact in plan.prune))
            self.assertFalse(names(plan.prune) & plan.protected)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 8, 3, size=1_000),
            art("pin", 2026, 8, 2, size=2_000, pinned=True),
            art("drop1", 2026, 8, 1, size=300),
            art("drop2", 2026, 7, 31, size=4_096),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 4_396)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("a", 2026, 8, 1, size=50)], RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", 2026, 1, 1, size=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
