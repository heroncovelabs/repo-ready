import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_014 import (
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


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 1, 1, 10, 5),
            art("b", 2026, 1, 1, 10, 50),
            art("c", 2026, 1, 1, 11, 0),
            art("d", 2026, 1, 1, 12, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d", "c"})
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 3, 1, 23, 59, 59),
            art("after", 2026, 3, 2, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday (week 2).
        artifacts = [
            art("sat", 2026, 1, 3),
            art("sun", 2026, 1, 4),
            art("mon", 2026, 1, 5),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-early", 2026, 1, 2),
            art("jan-late", 2026, 1, 31, 23, 59),
            art("feb", 2026, 2, 1, 0, 0),
            art("mar", 2026, 3, 15),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb", "jan-late"})
        self.assertEqual(names(plan.prune), {"jan-early"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"d{i}", start + timedelta(days=i), 10) for i in range(40)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0))
        self.assertEqual(plan.reasons["d39"], ("daily", "weekly", "monthly"))
        # d39 is Monday 2026-02-09, so d38 is the newest of the previous ISO week.
        self.assertEqual(plan.reasons["d38"], ("daily", "weekly"))
        self.assertEqual(plan.reasons["d37"], ("daily",))
        # 2026-01-31 is the newest artifact of January.
        self.assertIn("monthly", plan.reasons["d30"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(names(plan.keep) & names(plan.prune))


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # Local 01:30 on March 2 at +02:00 is 23:30 UTC on March 1.
        artifacts = [
            art("utc-day1", 2026, 3, 1, 12, 0),
            art("local-day2", 2026, 3, 2, 1, 30, tz=plus_two),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local-day2"})
        self.assertEqual(names(plan.prune), {"utc-day1"})

    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("naive", datetime(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, 1, i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_pinned_kept_even_with_zero_counts(self) -> None:
        artifacts = [
            art("old-pinned", 2020, 1, 1, pinned=True),
            art("old", 2020, 1, 2),
            art("new", 2026, 1, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pinned_override_keeps_artifact_outside_tier(self) -> None:
        artifacts = [
            art("pinned", 2026, 1, 1, 9, pinned=True),
            art("newer", 2026, 1, 1, 10),
            art("newest", 2026, 1, 1, 11),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newest", "pinned"})
        self.assertEqual(names(plan.prune), {"newer"})

    def test_verify_plan_rejects_protected_prune(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        floor = art("f", 2026, 1, 1)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))

    def test_no_protected_artifact_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i}", start + timedelta(hours=7 * i), 1, pinned=i % 9 == 0) for i in range(100)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=2, keep_latest=4))
        pruned = names(plan.prune)
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 1, 3, size=1_000),
            art("drop1", 2026, 1, 2, size=250),
            art("drop2", 2026, 1, 1, size=750),
            art("pinned", 2025, 12, 1, size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", 2026, 1, 1, size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", 2026, 1, 1), art("x", 2026, 1, 2)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", 2026, 1, 1, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
