import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_346 import (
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


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 5, 1, 10, tzinfo=UTC)
        artifacts = [art(f"a{i}", base + timedelta(minutes=20 * i)) for i in range(6)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        # Hours 11:00 (a3..a5) and 10:00 (a0..a2): newest of each is kept.
        self.assertEqual(names(plan.keep), ["a5", "a2"])
        self.assertEqual(names(plan.prune), ["a4", "a3", "a1", "a0"])

    def test_gfs_combines_granularities(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"d{i:03}", base + timedelta(days=i)) for i in range(120)]
        plan = plan_retention(
            artifacts, RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        # 2026-04-30 (d119) is a Thursday; previous ISO week ends Sunday 2026-04-26
        # (d115); previous month ends 2026-03-31 (d089).
        self.assertEqual(names(plan.keep), ["d119", "d118", "d117", "d115", "d089"])
        self.assertEqual(plan.reasons["d119"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d115"], ("weekly",))
        self.assertEqual(plan.reasons["d089"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)

    def test_count_larger_than_history_keeps_one_per_bucket(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"d{i}", base + timedelta(days=i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10, keep_latest=0))
        self.assertEqual(names(plan.prune), [])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        before = art("before", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC))
        after = art("after", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC))
        plan = plan_retention([before, after], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_day_boundary(self) -> None:
        before = art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC))
        same = art("same", datetime(2026, 5, 1, 0, 0, 0, tzinfo=UTC))
        after = art("after", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([same, before, after], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["same"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        sunday = art("sunday", datetime(2026, 5, 3, 23, 0, tzinfo=UTC))
        monday = art("monday", datetime(2026, 5, 4, 1, 0, tzinfo=UTC))
        prior_monday = art("prior_monday", datetime(2026, 4, 27, 0, 0, tzinfo=UTC))
        plan = plan_retention(
            [sunday, monday, prior_monday], RetentionPolicy(weekly=2, keep_latest=0)
        )
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["prior_monday"])

    def test_month_boundary(self) -> None:
        end = art("end", datetime(2026, 2, 28, 23, 59, tzinfo=UTC))
        start = art("start", datetime(2026, 3, 1, 0, 0, tzinfo=UTC))
        early = art("early", datetime(2026, 2, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([end, start, early], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["start", "end"])
        self.assertEqual(names(plan.prune), ["early"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-03-01 01:00+05:00 is 2026-02-28 20:00 UTC, i.e. February.
        local = art("local", datetime(2026, 3, 1, 1, 0, tzinfo=plus_five))
        feb = art("feb", datetime(2026, 2, 28, 12, 0, tzinfo=UTC))
        march = art("march", datetime(2026, 3, 1, 6, 0, tzinfo=UTC))
        plan = plan_retention([local, feb, march], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["march", "local"])
        self.assertEqual(names(plan.prune), ["feb"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        # 2026-05-01 10:00-08:00 is 18:00 UTC, newer than 12:00 UTC.
        west = art("west", datetime(2026, 5, 1, 10, 0, tzinfo=minus_eight))
        utc = art("utc", datetime(2026, 5, 1, 12, 0, tzinfo=UTC))
        plan = plan_retention([utc, west], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])
        self.assertEqual(plan.keep[0].created_at_utc, datetime(2026, 5, 1, 18, tzinfo=UTC))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [
            art(f"b{i}", base + timedelta(hours=i), size=10 * (i + 1), pinned=(i == 0))
            for i in range(5)
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3", "b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertEqual(plan.reasons["b4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b0", "b3", "b4"}))

    def test_pinned_overrides_zero_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b0"])

    def test_pinned_kept_outside_buckets(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b4", "b0"])
        self.assertTrue(all(not a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = self.artifacts[0]
        unsafe = RetentionPlan(keep=(), prune=(pinned,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(unsafe)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = self.artifacts[-1]
        unsafe = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({latest.name}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(unsafe)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art("old", base, size=1_000),
            art("mid", base + timedelta(days=1), size=2_500),
            art("pin", base + timedelta(days=2), size=7_000, pinned=True),
            art("new", base + timedelta(days=3), size=4_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 3_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        plan = plan_retention([art("only", ts, size=500)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
