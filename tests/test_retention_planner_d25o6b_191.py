import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_191 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 1, 1, 10, 5)),
            Artifact("b", _at(2026, 1, 1, 10, 55)),
            Artifact("c", _at(2026, 1, 1, 11, 0)),
            Artifact("d", _at(2026, 1, 1, 9, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(plan.keep, ("c", "b"))
        self.assertEqual(plan.prune, ("a", "d"))

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            Artifact("late", _at(2026, 3, 1, 23, 59, 59)),
            Artifact("early", _at(2026, 3, 2, 0, 0, 0)),
            Artifact("older", _at(2026, 3, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(plan.keep, ("early", "late"))
        self.assertEqual(plan.prune, ("older",))

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday starting a new ISO week.
        artifacts = [
            Artifact("sun", _at(2026, 1, 4, 23)),
            Artifact("mon", _at(2026, 1, 5, 1)),
            Artifact("sat", _at(2026, 1, 3, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(plan.keep, ("mon", "sun"))
        self.assertEqual(plan.prune, ("sat",))

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            Artifact("jan-end", _at(2026, 1, 31, 23, 59)),
            Artifact("feb-start", _at(2026, 2, 1, 0, 0)),
            Artifact("jan-mid", _at(2026, 1, 15)),
            Artifact("dec", _at(2025, 12, 31)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(plan.keep, ("feb-start", "jan-end"))
        self.assertEqual(plan.prune, ("jan-mid", "dec"))

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = _at(2026, 5, 31, 12)
        artifacts = [Artifact(f"b{i}", start - timedelta(hours=6 * i)) for i in range(40)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        )
        self.assertEqual(plan.reasons["b0"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertIn("hourly", plan.reasons["b1"])
        # b2 shares b0's UTC day; b3 (May 30 18:00) opens the next daily bucket.
        self.assertIn("b2", plan.prune)
        self.assertEqual(plan.reasons["b3"], ("daily",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(set(plan.keep) & set(plan.prune))

    def test_non_utc_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-06-02 01:30 +02:00 is 2026-06-01 23:30 UTC.
            Artifact("local-next-day", datetime(2026, 6, 2, 1, 30, tzinfo=plus_two)),
            Artifact("utc-same-day", _at(2026, 6, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(plan.keep, ("local-next-day",))
        self.assertEqual(plan.prune, ("utc-same-day",))

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 1, 1))

    def test_pinned_survives_zero_counts(self) -> None:
        artifacts = [
            Artifact("new", _at(2026, 1, 3), size_bytes=10),
            Artifact("old-pinned", _at(2025, 1, 1), size_bytes=100, pinned=True),
            Artifact("mid", _at(2026, 1, 2), size_bytes=20),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ("old-pinned",))
        self.assertEqual(plan.prune, ("new", "mid"))
        self.assertEqual(plan.protected, frozenset({"old-pinned"}))
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_latest_floor_survives_zero_counts(self) -> None:
        artifacts = [Artifact(f"b{i}", _at(2026, 1, 1 + i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(plan.keep, ("b4", "b3"))
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.prune, ("b2", "b1", "b0"))

    def test_reclaimed_bytes_sums_pruned_only(self) -> None:
        artifacts = [
            Artifact("keep", _at(2026, 2, 1), size_bytes=1_000),
            Artifact("drop1", _at(2026, 1, 31), size_bytes=250),
            Artifact("drop2", _at(2026, 1, 30), size_bytes=750),
            Artifact("pin", _at(2026, 1, 1), size_bytes=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.prune, ("drop1", "drop2"))
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("x", _at(2026, 1, 1)), Artifact("x", _at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_invalid_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=True)

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        artifacts = [
            Artifact("pin", _at(2026, 1, 1), pinned=True),
            Artifact("new", _at(2026, 1, 2)),
        ]
        bad = RetentionPlan(keep=("new",), prune=("pin",), protected=frozenset())
        with self.assertRaises(ValueError):
            verify_plan(bad, artifacts, RetentionPolicy(keep_latest=1))

    def test_verify_plan_rejects_pruned_latest_artifact(self) -> None:
        artifacts = [Artifact("old", _at(2026, 1, 1)), Artifact("new", _at(2026, 1, 2))]
        bad = RetentionPlan(keep=("old",), prune=("new",), protected=frozenset())
        with self.assertRaises(ValueError):
            verify_plan(bad, artifacts, RetentionPolicy(keep_latest=1))


if __name__ == "__main__":
    unittest.main()
