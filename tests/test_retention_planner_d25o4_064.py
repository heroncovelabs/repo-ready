import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_064 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 3, 1, 10, 5), 10),
            Artifact("b", _at(2026, 3, 1, 10, 45), 10),
            Artifact("c", _at(2026, 3, 1, 11, 0), 10),
            Artifact("d", _at(2026, 3, 1, 9, 59), 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"c", "b"})
        self.assertEqual(_names(plan.prune), {"a", "d"})
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_weekly_monthly_counts(self) -> None:
        start = _at(2026, 1, 1, 12)
        artifacts = [Artifact(f"day{i:02d}", start + timedelta(days=i), 1) for i in range(60)]
        plan = plan_retention(
            artifacts, RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        kept = _names(plan.keep)
        # 2026-03-01 (day59) is a Sunday: newest in ISO week 9 and in March.
        self.assertEqual(plan.reasons["day59"], ("daily", "weekly", "monthly"))
        # 2026-02-28 (day58) is newest in February.
        self.assertEqual(plan.reasons["day58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["day57"], ("daily",))
        # 2026-02-22 (day52) is the Sunday ending ISO week 8.
        self.assertEqual(plan.reasons["day52"], ("weekly",))
        self.assertEqual(kept, {"day59", "day58", "day57", "day52"})
        self.assertEqual(len(plan.prune), 56)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [Artifact(f"x{i}", _at(2026, 5, 1 + i), 1) for i in range(10)]
        policy = RetentionPolicy(daily=4)
        self.assertEqual(
            plan_retention(artifacts, policy), plan_retention(list(reversed(artifacts)), policy)
        )


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 9, 59, 59), 1),
            Artifact("after", _at(2026, 3, 1, 10, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"before", "after"})

    def test_day_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            Artifact("late", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("midnight", _at(2026, 3, 2, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"late", "midnight"})

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            Artifact("sunday", _at(2026, 3, 1, 23), 1),
            Artifact("saturday", _at(2026, 2, 28, 12), 1),
            Artifact("monday", _at(2026, 3, 2, 1), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"monday", "sunday"})
        self.assertEqual(_names(plan.prune), {"saturday"})

    def test_iso_week_spans_year_end(self) -> None:
        # 2025-12-29 and 2026-01-01 both belong to ISO week 2026-W01.
        artifacts = [
            Artifact("dec29", _at(2025, 12, 29), 1),
            Artifact("jan01", _at(2026, 1, 1), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"jan01"})

    def test_month_boundary(self) -> None:
        artifacts = [
            Artifact("jan31", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb01", _at(2026, 2, 1, 0, 0), 1),
            Artifact("jan15", _at(2026, 1, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"feb01", "jan31"})


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-03-02 01:30 +02:00 is 2026-03-01 23:30 UTC: same UTC day as "utc".
        artifacts = [
            Artifact("offset", _at(2026, 3, 2, 1, 30, tz=plus_two), 1),
            Artifact("utc", _at(2026, 3, 1, 22, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"offset"})
        self.assertEqual(_names(plan.prune), {"utc"})

    def test_ordering_uses_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            Artifact("wall_late", _at(2026, 3, 1, 12, tz=UTC), 1),
            Artifact("wall_early", _at(2026, 3, 1, 9, tz=minus_five), 1),  # 14:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), {"wall_early"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("naive", datetime(2026, 3, 1), 1)], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            Artifact(f"b{i}", _at(2026, 4, 1) + timedelta(hours=i), 100 + i) for i in range(6)
        ]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[0] = replace(artifacts[0], pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), {"b0"})
        self.assertEqual(plan.reasons["b0"], ("pinned",))

    def test_pinned_and_floor_combine(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[1] = replace(artifacts[1], pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), {"b5", "b1"})
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)
            self.assertNotIn(artifact.name, plan.protected)

    def test_verify_rejects_pinned_in_prune(self) -> None:
        pinned = Artifact("p", _at(2026, 4, 1), 1, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_verify_rejects_protected_in_prune(self) -> None:
        artifact = Artifact("q", _at(2026, 4, 1), 1)
        bad = RetentionPlan(keep=(), prune=(artifact,), reasons={}, protected=frozenset({"q"}))
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([self.artifacts[0], self.artifacts[0]], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("new", _at(2026, 6, 3), 500),
            Artifact("mid", _at(2026, 6, 2), 300, pinned=True),
            Artifact("old", _at(2026, 6, 1), 200),
            Artifact("older", _at(2026, 5, 31), 50),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), {"old", "older"})
        self.assertEqual(plan.reclaimed_bytes, 250)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [Artifact("only", _at(2026, 6, 1), 999)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
