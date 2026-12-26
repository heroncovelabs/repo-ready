import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_052 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *when: int, size: int = 100, pinned: bool = False, tz=UTC) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=tz), size, pinned)


def names(artifacts) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 3, 1, 10, 5),
            art("b", 2026, 3, 1, 10, 59, 59),
            art("c", 2026, 3, 1, 11, 0),
            art("d", 2026, 3, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "b"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("late", 2026, 3, 1, 23, 59, 59),
            art("early", 2026, 3, 2, 0, 0, 0),
            art("prev", 2026, 3, 1, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"early", "late"})
        self.assertEqual(plan.reasons["late"], ("daily",))

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        artifacts = [
            art("sun", 2026, 3, 8, 23),  # Sunday, ISO week 10
            art("mon", 2026, 3, 9, 1),  # Monday, ISO week 11
            art("sat", 2026, 3, 7, 12),  # Saturday, ISO week 10
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_weekly_across_iso_year_boundary(self) -> None:
        artifacts = [
            art("y2020w53", 2021, 1, 3, 12),  # ISO 2020-W53
            art("y2021w1", 2021, 1, 4, 12),
            art("y2020w53b", 2020, 12, 28, 12),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"y2021w1", "y2020w53"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", 2026, 1, 31, 23, 59),
            art("feb-start", 2026, 2, 1, 0, 0),
            art("jan-mid", 2026, 1, 15),
            art("dec", 2025, 12, 20),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-start", "jan-end"})
        self.assertEqual(names(plan.prune), {"jan-mid", "dec"})

    def test_combined_gfs_policy(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"build-{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(240)
        ]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(len(plan.keep) + len(plan.prune), 240)
        self.assertEqual(plan.keep[0].name, "build-239")
        self.assertIn("hourly", plan.reasons["build-237"])
        monthly = [name for name, why in plan.reasons.items() if "monthly" in why]
        self.assertEqual(len(monthly), 3)
        self.assertLessEqual(len(plan.keep), 3 + 7 + 4 + 3)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-02 01:30 +02:00 is 2026-03-01 23:30 UTC.
            art("offset", 2026, 3, 2, 1, 30, tz=plus_two),
            art("utc", 2026, 3, 1, 22, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"offset"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("naive", datetime(2026, 3, 1, 12), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("old-pinned", 2025, 1, 1, size=500, pinned=True),
            art("old", 2025, 6, 1, size=300),
            art("mid", 2026, 1, 1, size=200),
            art("new", 2026, 2, 1, size=50),
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"old-pinned", "new"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(plan.reasons["new"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"old-pinned", "new"}))

    def test_pinned_overrides_zero_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})

    def test_latest_floor_larger_than_inventory(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i}", start + timedelta(hours=7 * i), i, pinned=i % 13 == 0)
            for i in range(200)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, keep_latest=5),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = names(plan.prune)
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(pruned | names(plan.keep), names(artifacts))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = self.artifacts[0]
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)
        floor = self.artifacts[3]
        bad = RetentionPlan(keep=(), prune=(floor,), reasons={}, protected=frozenset({"new"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("a", 2026, 3, 1, 1, size=1_000),
            art("b", 2026, 3, 1, 2, size=2_500),
            art("c", 2026, 3, 1, 3, size=4_000, pinned=True),
            art("d", 2026, 3, 1, 4, size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"a", "b"})
        self.assertEqual(plan.reclaimed_bytes, 3_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art("a", 2026, 3, 1, 1, size=7), art("b", 2026, 3, 2, 1, size=9)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("a", 2026, 3, 1), art("a", 2026, 3, 2)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 3, 1, size=-5)], RetentionPolicy())

    def test_input_order_does_not_change_plan(self) -> None:
        artifacts = [art(f"x{i}", 2026, 3, 1 + i % 5, i % 24) for i in range(20)]
        policy = RetentionPolicy(hourly=2, daily=3, keep_latest=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


if __name__ == "__main__":
    unittest.main()
