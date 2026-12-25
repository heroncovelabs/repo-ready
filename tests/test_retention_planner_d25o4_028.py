import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_028 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TimestampTests(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 12), 10)

    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            Artifact("late", at(2026, 3, 11, 1, 30, tz=plus_two), 1),
            Artifact("early", at(2026, 3, 10, 22, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})
        self.assertEqual(plan.keep[0].created_at_utc, at(2026, 3, 10, 23, 30))


class BucketBoundaryTests(unittest.TestCase):
    def test_hourly_boundary_splits_adjacent_minutes(self) -> None:
        artifacts = [
            Artifact("h10-59", at(2026, 5, 1, 10, 59, 59), 1),
            Artifact("h11-00", at(2026, 5, 1, 11, 0, 0), 1),
            Artifact("h11-30", at(2026, 5, 1, 11, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-30", "h10-59"})
        self.assertEqual(names(plan.prune), {"h11-00"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("before", at(2026, 5, 1, 23, 59, 59), 1),
            Artifact("after", at(2026, 5, 2, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday.
        artifacts = [
            Artifact("sun", at(2026, 1, 4, 23, 0), 1),
            Artifact("sat", at(2026, 1, 3, 12, 0), 1),
            Artifact("mon", at(2026, 1, 5, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary_and_count_limit(self) -> None:
        artifacts = [
            Artifact("jan-end", at(2026, 1, 31, 23, 59), 1),
            Artifact("feb-start", at(2026, 2, 1, 0, 0), 1),
            Artifact("feb-mid", at(2026, 2, 15), 1),
            Artifact("dec", at(2025, 12, 20), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-mid", "jan-end"})
        self.assertEqual(names(plan.prune), {"feb-start", "dec"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = at(2026, 6, 30, 12)
        artifacts = [Artifact(f"b{i:02d}", start - timedelta(hours=6 * i), 1) for i in range(130)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0))
        self.assertEqual(plan.reasons["b00"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b01"], ("hourly",))
        # Newest of 2026-06-29 is 18:00, i.e. b03.
        self.assertIn("daily", plan.reasons["b03"])
        # Previous month: the newest May artifact is 2026-05-31 18:00 UTC.
        may = [a for a in plan.keep if a.created_at_utc.month == 5]
        self.assertEqual([a.created_at_utc for a in may], [at(2026, 5, 31, 18)])
        self.assertEqual(plan.reasons[may[0].name], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 130)

    def test_unordered_input_produces_same_plan(self) -> None:
        artifacts = [Artifact(f"x{i}", at(2026, 4, 1) + timedelta(hours=i), 1) for i in range(10)]
        policy = RetentionPolicy(hourly=3, daily=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(artifacts[::-1], policy))


class SafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            Artifact("new", at(2026, 7, 3), 100),
            Artifact("mid", at(2026, 7, 2), 200),
            Artifact("old", at(2026, 7, 1), 300, pinned=True),
            Artifact("oldest", at(2026, 6, 1), 400),
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"new", "mid", "old"})
        self.assertEqual(names(plan.prune), {"oldest"})
        self.assertEqual(plan.protected, {"new", "mid", "old"})

    def test_pinned_survives_with_no_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            Artifact("same-day-new", at(2026, 7, 3, 18), 1),
            Artifact("same-day-pinned", at(2026, 7, 3, 6), 1, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"same-day-new", "same-day-pinned"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        bad = RetentionPlan(keep=(), prune=(self.artifacts[2],))
        with self.assertRaisesRegex(RetentionSafetyError, "pinned"):
            verify_plan(bad)

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        bad = RetentionPlan(keep=(), prune=(self.artifacts[0],), reasons={"new": ("latest",)})
        with self.assertRaisesRegex(RetentionSafetyError, "protected"):
            verify_plan(bad)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            Artifact("neg", at(2026, 1, 1), -1)
        with self.assertRaises(ValueError):
            plan_retention([self.artifacts[0], self.artifacts[0]], RetentionPolicy())


class ReclamationTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep", at(2026, 8, 2), 1_000),
            Artifact("drop-a", at(2026, 8, 1, 12), 2_048),
            Artifact("drop-b", at(2026, 8, 1, 6), 4_096),
            Artifact("pin", at(2026, 7, 1), 8_192, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop-a", "drop-b"})
        self.assertEqual(plan.reclaimed_bytes, 2_048 + 4_096)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [Artifact(f"d{i}", at(2026, 8, 1 + i), 10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
