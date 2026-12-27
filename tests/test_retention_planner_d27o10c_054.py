import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_054 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("h12a", base + timedelta(minutes=5)),
            art("h12b", base + timedelta(minutes=50)),
            art("h11", base - timedelta(minutes=30)),
            art("h10", base - timedelta(minutes=90)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12b", "h11"])
        self.assertEqual(names(plan.prune), ["h12a", "h10"])
        self.assertEqual(plan.reasons["h11"], ("hourly",))

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 3, 9, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 10, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after"])
        self.assertEqual(names(plan.prune), ["before"])

    def test_weekly_buckets_use_iso_weeks(self) -> None:
        # 2026-03-08 is a Sunday, 2026-03-09 the following Monday.
        artifacts = [
            art("sun", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),
            art("sat", datetime(2026, 3, 7, 10, 0, tzinfo=UTC)),
            art("mon", datetime(2026, 3, 9, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_buckets_and_combined_reasons(self) -> None:
        artifacts = [
            art("jan", datetime(2026, 1, 31, 23, 0, tzinfo=UTC)),
            art("feb", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb-late", datetime(2026, 2, 20, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, monthly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-late", "jan", "dec"])
        self.assertEqual(plan.reasons["feb-late"], ("daily", "monthly"))
        self.assertEqual(names(plan.prune), ["feb"])

    def test_counts_skip_empty_buckets(self) -> None:
        artifacts = [
            art("d1", datetime(2026, 3, 10, tzinfo=UTC)),
            art("d5", datetime(2026, 3, 5, tzinfo=UTC)),
            art("d1-old", datetime(2026, 3, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d1", "d5"])


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-10 01:00 +02:00 is 2026-03-09 23:00 UTC.
            art("local-next-day", datetime(2026, 3, 10, 1, 0, tzinfo=plus_two)),
            art("utc-same-day", datetime(2026, 3, 9, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local-next-day"])
        self.assertEqual(names(plan.prune), ["utc-same-day"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 10))], RetentionPolicy())

    def test_mixed_zones_ordered_by_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("east", datetime(2026, 3, 10, 12, 0, tzinfo=UTC)),
            art("west", datetime(2026, 3, 10, 8, 0, tzinfo=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        self.artifacts = [art(f"a{i}", base - timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a0", "a1"])
        self.assertEqual(plan.reasons["a0"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"a0", "a1"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a0"])

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [*self.artifacts[:4], replace(self.artifacts[4], pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["a4"])
        self.assertEqual(plan.reasons["a4"], ("pinned",))
        self.assertNotIn("a4", names(plan.prune))

    def test_pinned_outside_gfs_window_is_kept(self) -> None:
        artifacts = [*self.artifacts[:3], replace(self.artifacts[3], pinned=True), self.artifacts[4]]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(names(plan.keep), ["a0", "a3"])
        self.assertEqual(plan.reasons["a0"], ("latest", "daily"))
        self.assertTrue(all(not a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = replace(self.artifacts[0], pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        bad = RetentionPlan(
            keep=(),
            prune=(self.artifacts[0],),
            reasons={},
            protected=frozenset({"a0"}),
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("neg", datetime(2026, 3, 10, tzinfo=UTC), size=-1)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([self.artifacts[0], self.artifacts[0]], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [
            art("new", base, size=1_000),
            art("mid", base - timedelta(days=1), size=2_500),
            art("old", base - timedelta(days=2), size=4_000, pinned=True),
            art("older", base - timedelta(days=3), size=7_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "older"])
        self.assertEqual(plan.reclaimed_bytes, 9_500)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(hours=i), size=50) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3, keep_latest=2))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
