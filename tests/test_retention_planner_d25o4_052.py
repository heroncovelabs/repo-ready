import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_052 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestGfsBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", datetime(2026, 5, 1, 10, 0, tzinfo=UTC)),
            art("b", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("c", datetime(2026, 5, 1, 11, 0, tzinfo=UTC)),
            art("d", datetime(2026, 5, 1, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
            art("earlier", datetime(2026, 5, 1, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sunday", datetime(2026, 5, 3, 23, 0, tzinfo=UTC)),
            art("monday", datetime(2026, 5, 4, 1, 0, tzinfo=UTC)),
            art("saturday", datetime(2026, 5, 2, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb-start", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan-mid", datetime(2026, 1, 15, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-start", "jan-end"])
        self.assertEqual(names(plan.prune), ["jan-mid", "dec"])

    def test_periods_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 3, 31, 12, tzinfo=UTC)
        artifacts = [art(f"build-{i:03d}", start - timedelta(hours=6 * i)) for i in range(200)]
        policy = RetentionPolicy(hourly=3, daily=4, weekly=3, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["build-000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertIn("monthly", plan.reasons["build-123"])  # 2026-02-28 18:00
        self.assertNotIn("build-124", plan.reasons)  # 2026-02-28 12:00
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))
        self.assertTrue(set(names(plan.keep)).isdisjoint(names(plan.prune)))

    def test_counts_skip_empty_buckets(self) -> None:
        artifacts = [
            art("new", datetime(2026, 5, 10, tzinfo=UTC)),
            art("old", datetime(2026, 4, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-05-02 01:00 local is 2026-05-01 23:00 UTC.
            art("local-next-day", datetime(2026, 5, 2, 1, 0, tzinfo=plus_two)),
            art("utc-same-day", datetime(2026, 5, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local-next-day"])
        self.assertEqual(names(plan.prune), ["utc-same-day"])

    def test_ordering_uses_absolute_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("east", datetime(2026, 5, 1, 12, 0, tzinfo=UTC)),
            art("west", datetime(2026, 5, 1, 8, 0, tzinfo=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("naive", datetime(2026, 5, 1, 12, 0))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        self.artifacts = [
            art("old-pinned", base - timedelta(days=400), size=7, pinned=True),
            art("newest", base, size=10),
            art("second", base - timedelta(days=1), size=20),
            art("third", base - timedelta(days=2), size=30),
        ]

    def test_zero_counts_keep_pins_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["newest", "second", "old-pinned"])
        self.assertEqual(names(plan.prune), ["third"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(plan.reasons["newest"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"old-pinned", "newest", "second"}))

    def test_pinned_overrides_policy_with_zero_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertNotIn("old-pinned", names(plan.prune))

    def test_default_policy_keeps_latest_one(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertIn("newest", names(plan.keep))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = self.artifacts[0]
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        newest = self.artifacts[1]
        plan = RetentionPlan(keep=(), prune=(newest,), protected=frozenset({"newest"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_generated_plans_never_prune_protected(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"b{i}", base + timedelta(hours=5 * i), pinned=i % 7 == 0) for i in range(300)
        ]
        for floor in range(4):
            plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=floor))
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("drop-1", base - timedelta(hours=1), size=250),
            art("drop-2", base - timedelta(hours=2), size=4_096),
            art("pinned", base - timedelta(hours=3), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 250 + 4_096)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", datetime(2026, 5, 1, tzinfo=UTC), size=512)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", datetime(2026, 5, 1, tzinfo=UTC), size=-1)

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 5, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", when), art("x", when)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
