import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_016 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestRetentionPolicy(unittest.TestCase):
    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)


class TestPlanRetention(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("h10a", _at(2026, 3, 1, 10, 5), 10),
            Artifact("h10b", _at(2026, 3, 1, 10, 50), 10),
            Artifact("h11", _at(2026, 3, 1, 11, 0), 10),
            Artifact("h09", _at(2026, 3, 1, 9, 59), 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"h11", "h10b"})
        self.assertEqual(_names(plan.prune), {"h10a", "h09"})

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after", _at(2026, 3, 2, 0, 0, 0), 1),
            Artifact("older", _at(2026, 3, 1, 12, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"after", "before"})
        self.assertEqual(_names(plan.prune), {"older"})

    def test_weekly_uses_iso_week_boundary(self) -> None:
        # 2026-03-08 is a Sunday, 2026-03-09 a Monday starting a new ISO week.
        artifacts = [
            Artifact("sun", _at(2026, 3, 8, 23, 0), 1),
            Artifact("sat", _at(2026, 3, 7, 12, 0), 1),
            Artifact("mon", _at(2026, 3, 9, 1, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"mon", "sun"})
        self.assertEqual(_names(plan.prune), {"sat"})

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            Artifact("jan31", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb01", _at(2026, 2, 1, 0, 0), 1),
            Artifact("jan15", _at(2026, 1, 15), 1),
            Artifact("dec", _at(2025, 12, 20), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"feb01", "jan31"})
        self.assertEqual(plan.reasons["feb01"], ("monthly",))

    def test_granularities_combine(self) -> None:
        start = _at(2026, 3, 31, 12)
        artifacts = [
            Artifact(f"a{i:02d}", start - timedelta(days=i), 1) for i in range(60)
        ]
        plan = plan_retention(
            artifacts, RetentionPolicy(daily=3, weekly=3, monthly=2, keep_latest=0)
        )
        # Daily: Mar 31, 30, 29. Weekly overlaps with daily for the two newest
        # ISO weeks and adds Sun Mar 22. Monthly adds the newest of February.
        self.assertEqual(_names(plan.keep), {"a00", "a01", "a02", "a09", "a31"})
        self.assertEqual(len(plan.prune), 55)

    def test_offset_timestamps_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-02 01:30 +02:00 is 2026-03-01 23:30 UTC.
            Artifact("local", _at(2026, 3, 2, 1, 30, tz=plus_two), 1),
            Artifact("utc", _at(2026, 3, 1, 22, 0), 1),
            Artifact("next", _at(2026, 3, 2, 8, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"next", "local"})
        self.assertEqual(_names(plan.prune), {"utc"})

    def test_rejects_naive_timestamps(self) -> None:
        artifacts = [Artifact("naive", datetime(2026, 3, 1, 10), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_rejects_duplicate_names_and_negative_sizes(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [Artifact("x", _at(2026, 3, 1), 1), Artifact("x", _at(2026, 3, 2), 1)],
                RetentionPolicy(),
            )
        with self.assertRaises(ValueError):
            plan_retention([Artifact("x", _at(2026, 3, 1), -1)], RetentionPolicy())

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [
            Artifact("new", _at(2026, 3, 3), 1),
            Artifact("mid", _at(2026, 3, 2), 1),
            Artifact("old", _at(2026, 1, 1), 1, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [Artifact(f"b{i}", _at(2026, 3, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), {"b4", "b3"})
        self.assertEqual(_names(plan.prune), {"b0", "b1", "b2"})

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 3, 1), 1),
            Artifact("b", _at(2026, 3, 2), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), {"b"})

    def test_reclaimed_bytes(self) -> None:
        artifacts = [
            Artifact("keep", _at(2026, 3, 3), 100),
            Artifact("pin", _at(2026, 3, 1), 7, pinned=True),
            Artifact("drop1", _at(2026, 3, 2), 250),
            Artifact("drop2", _at(2026, 2, 1), 1_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_250)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestVerifyPlan(unittest.TestCase):
    def test_never_prunes_protected_artifacts(self) -> None:
        start = _at(2026, 3, 31)
        artifacts = [
            Artifact(f"c{i:02d}", start - timedelta(hours=7 * i), 1, pinned=i % 5 == 0)
            for i in range(40)
        ]
        policy = RetentionPolicy(hourly=2, daily=2, keep_latest=3)
        plan = plan_retention(artifacts, policy)
        pruned = _names(plan.prune)
        self.assertFalse(pruned & {a.name for a in artifacts if a.pinned})
        self.assertFalse(pruned & {"c00", "c01", "c02"})
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_rejects_plan_pruning_pinned_artifact(self) -> None:
        pinned = Artifact("pin", _at(2026, 3, 1), 5, pinned=True)
        newest = Artifact("new", _at(2026, 3, 2), 5)
        bad = RetentionPlan(keep=(newest,), prune=(pinned,))
        with self.assertRaises(AssertionError):
            verify_plan(bad, [pinned, newest], RetentionPolicy(keep_latest=1))

    def test_rejects_plan_pruning_latest_floor(self) -> None:
        newest = Artifact("new", _at(2026, 3, 2), 5)
        bad = RetentionPlan(keep=(), prune=(newest,))
        with self.assertRaises(AssertionError):
            verify_plan(bad, [newest], RetentionPolicy(keep_latest=1))


if __name__ == "__main__":
    unittest.main()
