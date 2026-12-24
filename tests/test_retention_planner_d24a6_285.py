import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_285 import (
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
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_offset_timestamp_normalised_to_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifact = art("a", 2026, 1, 1, 2, tz=plus_five)
        self.assertEqual(artifact.created_at, datetime(2025, 12, 31, 21, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_daily_buckets_use_utc_calendar_day(self) -> None:
        # Both are 2026-01-01 locally but fall on different UTC days.
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [art("late", 2026, 1, 1, 22, tz=minus_five), art("early", 2026, 1, 1, 10, tz=minus_five)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "early"})

    def test_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), -1)
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-a", 2026, 3, 1, 10, 5),
            art("h10-b", 2026, 3, 1, 10, 55),
            art("h11", 2026, 3, 1, 11, 0),
            art("h09", 2026, 3, 1, 9, 59, 59),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10-b"})
        self.assertEqual(names(plan.prune), {"h10-a", "h09"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [art("before", 2026, 3, 1, 23, 59, 59), art("after", 2026, 3, 2, 0, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-03-01 is a Sunday, 2026-03-02 a Monday; 2026-02-23 the previous Monday.
        artifacts = [
            art("mon", 2026, 3, 2, 0),
            art("sun", 2026, 3, 1, 23),
            art("prev-mon", 2026, 2, 23, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"prev-mon"})

    def test_weekly_bucket_across_year_end(self) -> None:
        # 2025-12-29 and 2026-01-01 share ISO week 2026-W01.
        artifacts = [art("jan", 2026, 1, 1), art("dec", 2025, 12, 29)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb-end", 2026, 2, 28, 23, 59),
            art("mar-start", 2026, 3, 1, 0, 0),
            art("feb-start", 2026, 2, 1),
            art("jan", 2026, 1, 15),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar-start", "feb-end"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(4 * 60)]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        newest = artifacts[-1].name
        self.assertEqual(plan.reasons[newest], ("hourly", "daily", "weekly", "monthly"))
        self.assertLessEqual(len(plan.keep), 3 + 7 + 4 + 3)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))
        self.assertEqual(names(plan.keep) & names(plan.prune), set())


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"b{i}", 2026, 1, i + 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b4", "b3"})
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention([art("old", 2026, 1, 1), art("new", 2026, 1, 2)], RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [art("old-pinned", 2020, 1, 1, pinned=True), art("mid", 2025, 1, 1), art("new", 2026, 1, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertIn("old-pinned", plan.protected)

    def test_pinned_outside_buckets_is_kept(self) -> None:
        artifacts = [art("a", 2026, 3, 1, 10, 30, pinned=True), art("b", 2026, 3, 1, 10, 45)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("l", 2026, 1, 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"})))

    def test_verify_plan_rejects_overlap(self) -> None:
        artifact = art("x", 2026, 1, 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(artifact,), prune=(artifact,)))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("new", 2026, 1, 3, size=1_000),
            art("mid", 2026, 1, 2, size=2_500),
            art("old", 2026, 1, 1, size=4_000),
            art("pin", 2025, 6, 1, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", 2026, 1, 1, size=500)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
