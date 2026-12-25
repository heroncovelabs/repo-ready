import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_170 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, when, size=100, pinned=False):
    return Artifact(name, when, size, pinned)


def names(artifacts):
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1, 12), 10)

    def test_rejects_negative_size_and_counts(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), -1)
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_rejects_duplicate_names(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([art("a", when), art("a", when)], RetentionPolicy())


class TestUtcTimestamps(unittest.TestCase):
    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        late = art("late", datetime(2026, 3, 11, 1, 30, tzinfo=plus_two))
        early = art("early", datetime(2026, 3, 10, 22, 0, tzinfo=UTC))
        plan = plan_retention([late, early], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        newer = art("newer", datetime(2026, 3, 10, 9, 0, tzinfo=minus_five))  # 14:00 UTC
        older = art("older", datetime(2026, 3, 10, 13, 0, tzinfo=UTC))
        plan = plan_retention([older, newer], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["newer"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10a", datetime(2026, 5, 1, 10, 0, tzinfo=UTC)),
            art("h10b", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11", datetime(2026, 5, 1, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
            art("noon", datetime(2026, 5, 2, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["noon", "before"])
        self.assertEqual(plan.reasons["before"], ("daily",))

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 the following Monday.
        artifacts = [
            art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2026, 1, 5, 1, 0, tzinfo=UTC)),
            art("tue", datetime(2026, 1, 6, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue", "sun"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb2", datetime(2026, 2, 2, 0, 0, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb2", "jan31"])
        self.assertEqual(names(plan.prune), ["feb1", "dec"])

    def test_periods_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 6, 30, 12, 0, tzinfo=UTC)
        artifacts = [art(f"d{i}", start - timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["d0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d1"], ("daily",))
        # 2026-06-30 is a Tuesday, so d2 (Sunday 06-28) opens the previous ISO week.
        self.assertEqual(plan.reasons["d2"], ("daily", "weekly"))
        # d30 is 2026-05-31; the 60-day window has no April artifact for a third month.
        self.assertEqual(plan.reasons["d30"], ("monthly",))
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2", "d30"])
        self.assertEqual(len(plan.prune), 56)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 4, 1, tzinfo=UTC)
        self.artifacts = [
            art(f"b{i}", start - timedelta(hours=i), size=10 * (i + 1), pinned=i == 7)
            for i in range(10)
        ]

    def test_zero_counts_keep_latest_floor_and_pins(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b0", "b1", "b7"])
        self.assertEqual(plan.protected, frozenset({"b0", "b1", "b7"}))
        self.assertEqual(plan.reasons["b7"], ("pinned",))
        verify_plan(plan)

    def test_pinned_kept_even_with_no_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b7"])
        verify_plan(plan)

    def test_pinned_overrides_pruning_within_bucket(self) -> None:
        when = datetime(2026, 4, 1, 10, tzinfo=UTC)
        artifacts = [
            art("new", when + timedelta(minutes=30)),
            art("old", when, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old"])
        self.assertEqual(plan.prune, ())

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        pinned = next(a for a in plan.keep if a.pinned)
        tampered = dataclasses.replace(plan, prune=plan.prune + (pinned,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered)

    def test_verify_rejects_pruned_protected_artifact(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        latest = plan.keep[0]
        tampered = RetentionPlan(
            keep=plan.keep[1:], prune=(latest,) + plan.prune, protected=plan.protected
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        start = datetime(2026, 4, 1, tzinfo=UTC)
        artifacts = [
            art("a", start, size=1_000),
            art("b", start - timedelta(days=1), size=2_000, pinned=True),
            art("c", start - timedelta(days=2), size=3_000),
            art("d", start - timedelta(days=3), size=4_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "d"])
        self.assertEqual(plan.reclaimed_bytes, 7_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        when = datetime(2026, 4, 1, tzinfo=UTC)
        plan = plan_retention([art("a", when, size=5)], RetentionPolicy(keep_latest=0, daily=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
