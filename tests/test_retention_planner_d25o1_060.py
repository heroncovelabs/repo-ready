import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_060 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_offset_timestamp_normalized_to_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifact = Artifact("a", _at(2026, 1, 2, 3, tz=plus_five), 1)
        self.assertEqual(artifact.created_at, _at(2026, 1, 1, 22))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_daily_bucket_uses_utc_not_local_date(self) -> None:
        # Both are on 2026-01-02 local time (+05:00) but on different UTC days.
        plus_five = timezone(timedelta(hours=5))
        early = Artifact("early", _at(2026, 1, 2, 3, tz=plus_five), 1)
        late = Artifact("late", _at(2026, 1, 2, 6, tz=plus_five), 1)
        plan = plan_retention([early, late], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["late", "early"])

    def test_negative_size_and_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", _at(2026, 1, 1), -1)
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("a", _at(2026, 1, 1), 1), Artifact("a", _at(2026, 1, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("h10_00", _at(2026, 3, 1, 10, 0), 1),
            Artifact("h10_59", _at(2026, 3, 1, 10, 59, 59), 1),
            Artifact("h11_00", _at(2026, 3, 1, 11, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h11_00", "h10_59"])
        self.assertEqual(_names(plan.prune), ["h10_00"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after", _at(2026, 3, 2, 0, 0), 1),
            Artifact("older", _at(2026, 3, 1, 1, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["older"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-03-01 is a Sunday; 2026-03-02 is the Monday starting a new ISO week.
        artifacts = [
            Artifact("sat", _at(2026, 2, 28, 12), 1),
            Artifact("sun", _at(2026, 3, 1, 12), 1),
            Artifact("mon", _at(2026, 3, 2, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["sat"])

    def test_monthly_boundary_and_year_rollover(self) -> None:
        artifacts = [
            Artifact("nov", _at(2025, 11, 30, 23), 1),
            Artifact("dec_early", _at(2025, 12, 1), 1),
            Artifact("dec_late", _at(2025, 12, 31, 23, 59), 1),
            Artifact("jan", _at(2026, 1, 1), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["jan", "dec_late"])
        self.assertEqual(_names(plan.prune), ["dec_early", "nov"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = _at(2026, 1, 1)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 1) for i in range(200)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        newest = artifacts[-1].name
        self.assertEqual(plan.reasons[newest], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))
        self.assertLess(len(plan.keep), 2 + 3 + 2 + 2)
        for artifact in plan.prune:
            self.assertNotIn(artifact.name, plan.reasons)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = _at(2026, 1, 1)
        self.artifacts = [
            Artifact(f"b{i}", start + timedelta(days=i), 100 * (i + 1), pinned=(i == 0))
            for i in range(5)
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["b4", "b3", "b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertEqual(plan.reasons["b4"], ("latest",))
        self.assertEqual(_names(plan.prune), ["b2", "b1"])

    def test_zero_everything_still_keeps_pinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["b0"])

    def test_pinned_overrides_bucket_pruning(self) -> None:
        pinned_old = Artifact("old", _at(2026, 1, 1, 10, 0), 1, pinned=True)
        newer = Artifact("new", _at(2026, 1, 1, 10, 30), 1)
        plan = plan_retention([pinned_old, newer], RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["new", "old"])
        self.assertEqual(plan.prune, ())

    def test_verify_rejects_plan_pruning_pinned(self) -> None:
        bad = RetentionPlan(keep=tuple(self.artifacts[1:]), prune=(self.artifacts[0],))
        with self.assertRaisesRegex(RetentionSafetyError, "b0"):
            verify_plan(bad, self.artifacts, RetentionPolicy(keep_latest=0))

    def test_verify_rejects_plan_pruning_latest(self) -> None:
        bad = RetentionPlan(keep=tuple(self.artifacts[:4]), prune=(self.artifacts[4],))
        with self.assertRaisesRegex(RetentionSafetyError, "b4"):
            verify_plan(bad, self.artifacts, RetentionPolicy(keep_latest=1))

    def test_verify_rejects_incomplete_partition(self) -> None:
        bad = RetentionPlan(keep=tuple(self.artifacts[:2]), prune=())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, self.artifacts, RetentionPolicy(keep_latest=0))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = _at(2026, 1, 1)
        artifacts = [
            Artifact(f"b{i}", start + timedelta(days=i), 100 * (i + 1)) for i in range(5)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=1))
        self.assertEqual(_names(plan.prune), ["b2", "b1", "b0"])
        self.assertEqual(plan.reclaimed_bytes, 300 + 200 + 100)

    def test_reclaimed_bytes_excludes_pinned(self) -> None:
        artifacts = [
            Artifact("big", _at(2026, 1, 1), 10_000, pinned=True),
            Artifact("small", _at(2026, 1, 2), 5),
            Artifact("newest", _at(2026, 1, 3), 7),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["small"])
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
