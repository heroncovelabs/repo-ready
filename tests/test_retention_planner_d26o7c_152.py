import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_152 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestRetentionPolicy(unittest.TestCase):
    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_rejects_non_integer_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=True)


class TestPlanRetention(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", at(2026, 3, 1, 10, 5), 1),
            Artifact("b", at(2026, 3, 1, 10, 55), 1),
            Artifact("c", at(2026, 3, 1, 11, 0), 1),
            Artifact("d", at(2026, 3, 1, 9, 59, 59), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            Artifact("late", at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("early", at(2026, 3, 2, 0, 0, 0), 1),
            Artifact("older", at(2026, 3, 1, 12, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])
        self.assertEqual(names(plan.prune), ["older"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-01 is a Sunday and 2026-03-02 a Monday: different ISO weeks.
        artifacts = [
            Artifact("mon", at(2026, 3, 2, 0, 0), 1),
            Artifact("sun", at(2026, 3, 1, 23, 0), 1),
            Artifact("sat", at(2026, 2, 28, 12, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(plan.reasons["sun"], ("weekly",))

    def test_monthly_boundary(self) -> None:
        artifacts = [
            Artifact("apr", at(2026, 4, 1, 0, 0), 1),
            Artifact("mar-end", at(2026, 3, 31, 23, 59), 1),
            Artifact("mar-start", at(2026, 3, 1, 0, 0), 1),
            Artifact("feb", at(2026, 2, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["apr", "mar-end", "feb"])
        self.assertEqual(names(plan.prune), ["mar-start"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(120)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        )
        newest = names(plan.keep)[0]
        self.assertEqual(newest, "b119")
        self.assertEqual(plan.reasons["b119"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b118"], ("hourly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)
        self.assertTrue(all(name in plan.reasons for name in names(plan.keep)))

    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            Artifact("offset", at(2026, 3, 2, 1, 30, tz=plus_two), 1),
            Artifact("utc", at(2026, 3, 1, 23, 45), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc"])
        self.assertEqual(names(plan.prune), ["offset"])

    def test_rejects_naive_timestamps(self) -> None:
        artifacts = [Artifact("naive", datetime(2026, 3, 1), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_rejects_duplicate_names(self) -> None:
        artifacts = [Artifact("x", at(2026, 3, 1), 1), Artifact("x", at(2026, 3, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_result_is_independent_of_input_order(self) -> None:
        artifacts = [Artifact(f"b{i}", at(2026, 3, 1) + timedelta(hours=i), i) for i in range(10)]
        policy = RetentionPolicy(hourly=3, daily=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(artifacts[::-1], policy))


class TestSafetyProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2026, 3, 1)
        self.artifacts = [
            Artifact("old-release", start, 500, pinned=True),
            Artifact("b1", start + timedelta(days=1), 100),
            Artifact("b2", start + timedelta(days=2), 200),
            Artifact("b3", start + timedelta(days=3), 300),
            Artifact("b4", start + timedelta(days=4), 400),
        ]

    def test_zero_counts_still_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3", "old-release"])
        self.assertEqual(names(plan.prune), ["b2", "b1"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3", "old-release"}))
        self.assertEqual(plan.reasons["old-release"], ("pinned",))

    def test_default_floor_keeps_newest_artifact(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertIn("b4", names(plan.keep))

    def test_pinned_overrides_tier_that_would_prune_it(self) -> None:
        artifacts = [
            Artifact("newer", at(2026, 3, 1, 10, 50), 1),
            Artifact("pinned", at(2026, 3, 1, 10, 10), 1, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "pinned"])
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_artifact_count_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=99))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruning_pinned(self) -> None:
        pinned = self.artifacts[0]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruning_protected(self) -> None:
        latest = self.artifacts[-1]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"b4"})))

    def test_no_plan_prunes_protected_artifacts(self) -> None:
        for keep_latest in range(6):
            plan = plan_retention(self.artifacts, RetentionPolicy(daily=1, keep_latest=keep_latest))
            pruned = set(names(plan.prune))
            self.assertNotIn("old-release", pruned)
            self.assertFalse(pruned & plan.protected)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = at(2026, 3, 1)
        artifacts = [
            Artifact("a", start, 1_000),
            Artifact("b", start + timedelta(days=1), 2_500, pinned=True),
            Artifact("c", start + timedelta(days=2), 4_000),
            Artifact("d", start + timedelta(days=3), 8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_empty_input_reclaims_nothing(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_rejects_negative_sizes(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("a", at(2026, 3, 1), -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
