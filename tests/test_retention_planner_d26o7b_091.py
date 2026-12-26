import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_091 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 3, 1, 10, 5), 1),
            Artifact("b", _at(2026, 3, 1, 10, 55), 1),
            Artifact("c", _at(2026, 3, 1, 11, 0), 1),
            Artifact("d", _at(2026, 3, 1, 9, 59, 59), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"c", "b"})
        self.assertEqual(_names(plan.prune), {"a", "d"})

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            Artifact("late", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("early", _at(2026, 3, 2, 0, 0, 0), 1),
            Artifact("noon", _at(2026, 3, 1, 12, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"early", "late"})
        self.assertEqual(_names(plan.prune), {"noon"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            Artifact("sun", _at(2026, 3, 1, 23, 0), 1),  # Sunday, ISO week 9
            Artifact("mon", _at(2026, 3, 2, 0, 0), 1),  # Monday, ISO week 10
            Artifact("sat", _at(2026, 2, 28, 12, 0), 1),  # Saturday, ISO week 9
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"mon", "sun"})
        self.assertEqual(_names(plan.prune), {"sat"})

    def test_monthly_keeps_newest_per_month(self) -> None:
        artifacts = [
            Artifact("jan-end", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb-start", _at(2026, 2, 1, 0, 0), 1),
            Artifact("jan-mid", _at(2026, 1, 15), 1),
            Artifact("dec", _at(2025, 12, 31), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"feb-start", "jan-end"})
        self.assertEqual(_names(plan.prune), {"jan-mid", "dec"})

    def test_combined_policy_records_reasons(self) -> None:
        start = _at(2026, 3, 10, 12)
        artifacts = [Artifact(f"b{i}", start - timedelta(hours=6 * i), 10) for i in range(40)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        )
        self.assertEqual(plan.reasons["b0"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b1"], ("hourly",))
        self.assertNotIn("b2", plan.reasons)  # same UTC day as b0
        self.assertEqual(plan.reasons["b3"], ("daily",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(_names(plan.keep) & _names(plan.prune))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            Artifact("local", _at(2026, 3, 2, 1, 30, tz=plus_two), 1),
            Artifact("utc", _at(2026, 3, 1, 22, 0), 1),
            Artifact("next", _at(2026, 3, 2, 0, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"next", "local"})
        self.assertEqual(_names(plan.prune), {"utc"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 3, 1, 12), 1)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = _at(2026, 3, 1)
        self.artifacts = [
            Artifact(f"b{i}", start - timedelta(days=i), 100 * (i + 1)) for i in range(5)
        ]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), {"b0", "b1"})
        self.assertEqual(plan.protected, frozenset({"b0", "b1"}))

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[4] = replace(artifacts[4], pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), {"b4"})
        self.assertEqual(plan.reasons["b4"], ("pinned",))
        self.assertNotIn("b4", _names(plan.prune))

    def test_pinned_artifact_outside_buckets_is_kept(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[3] = replace(artifacts[3], pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(_names(plan.keep), {"b0", "b3"})
        self.assertEqual(plan.protected, frozenset({"b0", "b3"}))

    def test_verify_plan_rejects_pruning_protected(self) -> None:
        pinned = Artifact("p", _at(2026, 1, 1), 5, pinned=True)
        floor = Artifact("f", _at(2026, 1, 2), 5)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([self.artifacts[0], self.artifacts[0]], RetentionPolicy())

    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = _at(2026, 3, 1)
        artifacts = [
            Artifact("b0", start, 100),
            Artifact("b1", start - timedelta(days=1), 200, pinned=True),
            Artifact("b2", start - timedelta(days=2), 300),
            Artifact("b3", start - timedelta(days=3), 400),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), {"b2", "b3"})
        self.assertEqual(plan.reclaimed_bytes, 700)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifact = Artifact("only", _at(2026, 3, 1), 999)
        plan = plan_retention([artifact], RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
