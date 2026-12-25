import unittest
from datetime import UTC, datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_040 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, timestamp=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return [a.name for a in artifacts]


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

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        midnight = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [
            art("before", midnight - timedelta(seconds=1)),
            art("at", midnight),
            art("older", midnight - timedelta(hours=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["at", "before"])
        self.assertEqual(names(plan.prune), ["older"])

    def test_weekly_bucket_boundary_is_monday(self) -> None:
        sunday = datetime(2026, 3, 8, 23, 59, tzinfo=UTC)
        monday = datetime(2026, 3, 9, 0, 0, tzinfo=UTC)
        artifacts = [
            art("mon", monday),
            art("sun", sunday),
            art("sat", sunday - timedelta(days=1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            art("apr1", datetime(2026, 4, 1, tzinfo=UTC)),
            art("mar31", datetime(2026, 3, 31, 23, 59, 59, tzinfo=UTC)),
            art("mar15", datetime(2026, 3, 15, tzinfo=UTC)),
            art("feb", datetime(2026, 2, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["apr1", "mar31"])
        self.assertEqual(names(plan.prune), ["mar15", "feb"])

    def test_granularities_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"d{i:02d}", start + timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # d59 is Sunday 2026-03-01.  Days 59..57 are daily; Sunday 2026-02-22
        # (d52) closes the previous ISO week; d58 (Feb 28) and d30 (Jan 31)
        # are the newest artifacts of February and January.
        self.assertEqual(names(plan.keep), ["d59", "d58", "d57", "d52", "d30"])
        self.assertEqual(plan.reasons["d59"], ["daily", "weekly", "monthly"])
        self.assertEqual(plan.reasons["d58"], ["daily", "monthly"])
        self.assertEqual(plan.reasons["d52"], ["weekly"])
        self.assertEqual(plan.reasons["d30"], ["monthly"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)

    def test_zero_counts_prune_everything_unprotected(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, [])
        self.assertEqual(len(plan.prune), 5)


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local", datetime(2026, 3, 10, 1, 30, tzinfo=plus_two)),
            art("utc", datetime(2026, 3, 9, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_same_instant_in_different_zones_orders_by_name(self) -> None:
        instant = datetime(2026, 3, 10, 12, tzinfo=UTC)
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("b", instant.astimezone(minus_five)),
            art("a", instant),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art("old-pinned", start, pinned=True),
            art("mid", start + timedelta(days=1)),
            art("new", start + timedelta(days=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ["pinned"])
        self.assertIn("old-pinned", plan.protected)

    def test_pinned_overrides_gfs_bucket_loser(self) -> None:
        base = datetime(2026, 3, 10, 12, tzinfo=UTC)
        artifacts = [
            art("newer", base + timedelta(minutes=30)),
            art("older-pinned", base, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "older-pinned"])
        self.assertEqual(plan.prune, [])

    def test_latest_floor_with_zero_counts(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_default_policy_keeps_latest_one(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art("old", start), art("new", start + timedelta(hours=1))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_no_protected_artifact_in_prune(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"a{i:03d}", start + timedelta(hours=7 * i), pinned=i % 11 == 0)
            for i in range(200)
        ]
        policy = RetentionPolicy(hourly=4, daily=5, weekly=3, monthly=2, keep_latest=3)
        plan = plan_retention(artifacts, policy)
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)
            self.assertNotIn(artifact.name, plan.protected)
        self.assertTrue(plan.protected.issubset(names(plan.keep)))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=[], prune=[pinned])
        with self.assertRaises(AssertionError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", datetime(2026, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=[], prune=[latest], protected=frozenset({"latest"}))
        with self.assertRaises(AssertionError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art("a", start, size=1_000),
            art("b", start + timedelta(days=1), size=2_500, pinned=True),
            art("c", start + timedelta(days=2), size=4_000),
            art("d", start + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["d", "b"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        artifacts = [art("only", datetime(2026, 1, 1, tzinfo=UTC), size=42)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ([], [], 0))


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
