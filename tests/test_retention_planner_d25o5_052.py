import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_052 import (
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


class TestCounts(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 1, 1, 10, 5),
            art("b", 2026, 1, 1, 10, 50),
            art("c", 2026, 1, 1, 11, 0),
            art("d", 2026, 1, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "b"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_daily_weekly_monthly_combine(self) -> None:
        start = datetime(2026, 3, 31, 12, tzinfo=UTC)
        artifacts = [
            Artifact(f"d{i}", start - timedelta(days=i), 10) for i in range(60)
        ]
        plan = plan_retention(
            artifacts, RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0)
        )
        # daily: 31, 30, 29 Mar; weekly: Tue 31 Mar (ISO week 14), Sun 29 Mar
        # (week 13); monthly: 31 Mar, 28 Feb, 31 Jan.
        self.assertEqual(names(plan.keep), {"d0", "d1", "d2", "d31", "d59"})
        self.assertEqual(plan.reasons["d0"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d2"], ("daily", "weekly"))
        self.assertEqual(len(plan.prune), 55)

    def test_keep_and_prune_partition_input(self) -> None:
        artifacts = [art(f"x{h}", 2026, 5, 1, h) for h in range(24)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(tuple(artifacts)))
        self.assertFalse(names(plan.keep) & names(plan.prune))
        self.assertEqual([a.name for a in plan.keep], ["x23", "x22", "x21", "x20", "x19"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [art("before", 2026, 1, 1, 9, 59, 59), art("after", 2026, 1, 1, 10, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_midnight_splits_days(self) -> None:
        artifacts = [
            art("late", 2026, 1, 1, 23, 59, 59),
            art("early", 2026, 1, 2, 0, 0, 0),
            art("later", 2026, 1, 2, 0, 0, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"later", "late"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday.
        artifacts = [
            art("sun", 2026, 1, 4, 23, 59),
            art("mon", 2026, 1, 5, 0, 0),
            art("sat", 2026, 1, 3, 12),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})

    def test_iso_week_spanning_year_end(self) -> None:
        # 2025-12-29 .. 2026-01-04 is ISO week 1 of 2026.
        artifacts = [art("dec", 2025, 12, 30), art("jan", 2026, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})

    def test_month_boundary(self) -> None:
        artifacts = [art("feb", 2026, 2, 28, 23, 59), art("mar", 2026, 3, 1, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb", "mar"})


class TestTimezones(unittest.TestCase):
    def test_offsets_normalized_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("shifted", 2026, 1, 2, 1, 30, tz=plus_two),
            art("utc", 2026, 1, 1, 23, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"shifted"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 20:00 at -05:00 is 01:00 UTC next day, newer than 23:00 UTC.
        artifacts = [art("utc", 2026, 1, 1, 23), art("east", 2026, 1, 1, 20, tz=minus_five)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"east"})

    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("n", datetime(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("old-pinned", 2020, 1, 1, pinned=True),
            art("mid", 2025, 1, 1),
            art("new", 2026, 1, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertIn("old-pinned", plan.protected)

    def test_pinned_overrides_bucket_loss(self) -> None:
        artifacts = [
            art("newer", 2026, 1, 1, 10, 50),
            art("pinned", 2026, 1, 1, 10, 10, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newer", "pinned"})
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"b{d}", 2026, 1, d) for d in range(1, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("a", 2026, 1, 1), art("b", 2026, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b"})

    def test_no_protected_artifact_pruned(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"p{i}", start - timedelta(hours=7 * i), 1, pinned=i % 9 == 0)
            for i in range(200)
        ]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=4)
        )
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)
            self.assertNotIn(artifact.name, plan.protected)

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        floor = art("f", 2026, 1, 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 1, 3, size=1000),
            art("drop1", 2026, 1, 2, size=250),
            art("drop2", 2026, 1, 1, size=750),
            art("pin", 2025, 1, 1, size=5000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_zero_when_nothing_pruned(self) -> None:
        plan = plan_retention([art("only", 2026, 1, 1, size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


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
