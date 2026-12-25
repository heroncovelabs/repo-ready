import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_064 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 01:30 at +02:00 on March 2nd is 23:30 UTC on March 1st.
        local = Artifact("local", at(2026, 3, 2, 1, 30, tz=timezone(timedelta(hours=2))), 10)
        early = Artifact("early", at(2026, 3, 1, 22, 0), 10)
        plan = plan_retention([early, local], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local"})
        self.assertEqual(names(plan.prune), {"early"})
        self.assertEqual(plan.keep[0].created_at, at(2026, 3, 1, 23, 30))
        self.assertIs(plan.keep[0].created_at.tzinfo, UTC)

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("naive", datetime(2026, 3, 1), 1)], RetentionPolicy())


class TestBucketBoundaries(unittest.TestCase):
    def assert_kept(self, artifacts: list[Artifact], policy: RetentionPolicy, expected: set[str]) -> None:
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), expected)
        self.assertEqual(names(plan.prune), names(tuple(artifacts)) - expected)

    def test_hour_boundary(self) -> None:
        artifacts = [
            Artifact("h10-start", at(2026, 3, 2, 10, 0, 0), 1),
            Artifact("h10-end", at(2026, 3, 2, 10, 59, 59), 1),
            Artifact("h11-start", at(2026, 3, 2, 11, 0, 0), 1),
        ]
        self.assert_kept(artifacts, RetentionPolicy(hourly=2, keep_latest=0), {"h11-start", "h10-end"})

    def test_day_boundary(self) -> None:
        artifacts = [
            Artifact("d1-start", at(2026, 3, 1, 0, 0, 0), 1),
            Artifact("d1-end", at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("d2-start", at(2026, 3, 2, 0, 0, 0), 1),
        ]
        self.assert_kept(artifacts, RetentionPolicy(daily=2, keep_latest=0), {"d2-start", "d1-end"})

    def test_iso_week_boundary(self) -> None:
        # 2026-03-08 is a Sunday and 2026-03-09 the following Monday.
        artifacts = [
            Artifact("monday", at(2026, 3, 2, 12), 1),
            Artifact("sunday", at(2026, 3, 8, 23, 59, 59), 1),
            Artifact("next-monday", at(2026, 3, 9, 0, 0, 0), 1),
        ]
        self.assert_kept(artifacts, RetentionPolicy(weekly=2, keep_latest=0), {"next-monday", "sunday"})

    def test_month_boundary(self) -> None:
        artifacts = [
            Artifact("jan-start", at(2026, 1, 1, 0, 0, 0), 1),
            Artifact("jan-end", at(2026, 1, 31, 23, 59, 59), 1),
            Artifact("feb-start", at(2026, 2, 1, 0, 0, 0), 1),
        ]
        self.assert_kept(artifacts, RetentionPolicy(monthly=2, keep_latest=0), {"feb-start", "jan-end"})

    def test_tiers_combine(self) -> None:
        start = at(2026, 3, 1, 0)
        artifacts = [Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 1) for i in range(60)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1, keep_latest=0))
        # Newest is b059 (2026-03-15 18:00), a Sunday ending ISO week 11.
        self.assertEqual(plan.reasons["b059"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b058"], ("hourly",))
        self.assertEqual(plan.reasons["b055"], ("daily",))
        self.assertEqual(plan.reasons["b051"], ("daily",))
        # Newest of ISO week 10 is Sunday 2026-03-08 18:00.
        self.assertEqual(plan.reasons["b031"], ("weekly",))
        self.assertEqual(names(plan.keep), {"b059", "b058", "b055", "b051", "b031"})
        self.assertEqual(len(plan.prune), 55)


class TestSafetyRules(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2026, 3, 1)
        self.artifacts = [Artifact(f"b{i}", start + timedelta(days=i), 100, pinned=(i == 0)) for i in range(5)]

    def test_default_floor_keeps_latest_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b4", "b0"})
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_latest_n_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), {"b4", "b3", "b2", "b0"})
        self.assertEqual(plan.protected, frozenset({"b4", "b3", "b2", "b0"}))

    def test_pinned_overrides_policy(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b4", "b3", "b0"})
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertNotIn("b0", names(plan.prune))

    def test_zero_everything_still_keeps_pinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0"})
        self.assertEqual(names(plan.prune), {"b1", "b2", "b3", "b4"})

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = Artifact("pinned", at(2026, 3, 1), 1, pinned=True)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_rejects_pruned_protected_artifact(self) -> None:
        latest = Artifact("latest", at(2026, 3, 1), 1)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(), protected=frozenset({"latest"})))

    def test_no_plan_prunes_protected(self) -> None:
        for policy in (RetentionPolicy(), RetentionPolicy(hourly=1, keep_latest=2), RetentionPolicy(monthly=5)):
            plan = plan_retention(self.artifacts, policy)
            self.assertTrue(plan.protected.isdisjoint(names(plan.prune)))
            self.assertFalse(any(artifact.pinned for artifact in plan.prune))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("old", at(2026, 1, 5), 1_000),
            Artifact("older", at(2026, 1, 4), 2_500),
            Artifact("pinned", at(2026, 1, 3), 7_000, pinned=True),
            Artifact("new", at(2026, 1, 6), 400),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.prune), {"old", "older"})
        self.assertEqual(plan.reclaimed_bytes, 3_500)
        self.assertEqual(plan.retained_bytes, 7_400)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [Artifact(f"b{i}", at(2026, 1, 1 + i), 10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifact = Artifact("dup", at(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([artifact, artifact], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("bad", at(2026, 1, 1), -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
