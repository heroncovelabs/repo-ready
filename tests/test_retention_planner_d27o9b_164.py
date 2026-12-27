import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_164 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", at(2026, 1, 1, 10, 5), 10),
            Artifact("b", at(2026, 1, 1, 10, 50), 10),
            Artifact("c", at(2026, 1, 1, 11, 0), 10),
            Artifact("d", at(2026, 1, 1, 9, 59), 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "b"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_daily_bucket_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("late", at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("early", at(2026, 3, 2, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "early"})
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"early"})

    def test_weekly_bucket_starts_monday(self) -> None:
        artifacts = [
            Artifact("sun", at(2026, 1, 4, 23, 0), 1),  # Sunday, ISO week 1
            Artifact("sat", at(2026, 1, 3, 12, 0), 1),  # same ISO week
            Artifact("mon", at(2026, 1, 5, 0, 0), 1),  # Monday, ISO week 2
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            Artifact("jan-end", at(2026, 1, 31, 23, 59), 1),
            Artifact("jan-start", at(2026, 1, 1, 0, 0), 1),
            Artifact("feb-start", at(2026, 2, 1, 0, 0), 1),
            Artifact("dec", at(2025, 12, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-start", "jan-end"})

    def test_combined_tiers_record_reasons(self) -> None:
        start = at(2026, 6, 30, 12)  # Tuesday; one build every six hours going back
        artifacts = [Artifact(f"b{i}", start - timedelta(hours=6 * i), 1) for i in range(40)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertIn("hourly", plan.reasons["b1"])
        self.assertNotIn("b2", plan.reasons)  # same day as b0, past the hourly window
        self.assertEqual(plan.reasons["b3"], ("daily",))  # Mon 29 Jun 18:00
        self.assertEqual(plan.reasons["b7"], ("daily", "weekly"))  # Sun 28 Jun 18:00
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertTrue(plan.prune)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [Artifact(f"x{i}", at(2026, 1, 1 + i), 1) for i in range(10)]
        policy = RetentionPolicy(daily=3, weekly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(reversed(artifacts), policy)
        self.assertEqual(forward, backward)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 01:30 at +02:00 is 23:30 UTC on the previous day.
            Artifact("local", at(2026, 5, 2, 1, 30, tz=plus_two), 1),
            Artifact("utc", at(2026, 5, 1, 23, 45), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"utc"})
        self.assertEqual(names(plan.prune), {"local"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("naive", datetime(2026, 1, 1), 1)], RetentionPolicy())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            Artifact(f"build-{i}", at(2026, 1, 1) + timedelta(days=i), 100 * (i + 1))
            for i in range(5)
        ]

    def test_safety_floor_survives_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"build-4", "build-3"})
        self.assertEqual(plan.protected, frozenset({"build-4", "build-3"}))
        self.assertEqual(plan.reasons["build-4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"build-4"})

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [*self.artifacts, Artifact("release", at(2020, 1, 1), 7, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertNotIn("release", names(plan.prune))

    def test_pinned_and_tier_reasons_combine(self) -> None:
        artifacts = [Artifact("only", at(2026, 1, 1), 1, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(plan.reasons["only"], ("pinned", "latest", "daily"))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = Artifact("p", at(2026, 1, 1), 1, pinned=True)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        artifact = Artifact("p", at(2026, 1, 1), 1)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(artifact,), protected=frozenset({"p"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("new", at(2026, 1, 3), 300),
            Artifact("mid", at(2026, 1, 2), 200),
            Artifact("old", at(2026, 1, 1), 100),
            Artifact("pin", at(2025, 1, 1), 5000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 300)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [Artifact("a", at(2026, 1, 1), 42)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("a", at(2026, 1, 1), 1), Artifact("a", at(2026, 1, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("a", at(2026, 1, 1), -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
