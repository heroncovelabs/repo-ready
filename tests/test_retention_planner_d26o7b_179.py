import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_179 import (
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


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-03-02 01:30 +02:00 is 2026-03-01 23:30 UTC, the same UTC day as "b".
        a = art("a", datetime(2026, 3, 2, 1, 30, tzinfo=plus_two))
        b = art("b", datetime(2026, 3, 1, 10, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 10:00 -05:00 is 15:00 UTC, newer than 12:00 UTC despite the smaller wall-clock hour.
        a = art("a", datetime(2026, 3, 1, 10, 0, tzinfo=minus_five))
        b = art("b", datetime(2026, 3, 1, 12, 0, tzinfo=UTC))
        plan = plan_retention([b, a], RetentionPolicy(keep_latest=1))
        self.assertEqual([x.name for x in plan.keep], ["a"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        a = art("a", datetime(2026, 1, 1, 10, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2026, 1, 1, 11, 0, 0, tzinfo=UTC))
        c = art("c", datetime(2026, 1, 1, 11, 30, 0, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_daily_boundary_at_midnight(self) -> None:
        a = art("a", datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2026, 1, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday of week 2.
        sunday = art("sun", datetime(2026, 1, 4, 12, tzinfo=UTC))
        monday = art("mon", datetime(2026, 1, 5, 12, tzinfo=UTC))
        tuesday = art("tue", datetime(2026, 1, 6, 12, tzinfo=UTC))
        plan = plan_retention([sunday, monday, tuesday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "tue"})

    def test_weekly_across_year_boundary(self) -> None:
        # 2025-12-29 (Mon) and 2026-01-01 (Thu) share ISO week 2026-W01.
        a = art("a", datetime(2025, 12, 29, tzinfo=UTC))
        b = art("b", datetime(2026, 1, 1, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b"})

    def test_monthly_boundary(self) -> None:
        a = art("a", datetime(2026, 1, 31, 23, 59, tzinfo=UTC))
        b = art("b", datetime(2026, 2, 1, 0, 0, tzinfo=UTC))
        c = art("c", datetime(2026, 2, 15, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})

    def test_count_limits_number_of_buckets(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"d{i}", start + timedelta(days=i)) for i in range(10)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d9", "d8", "d7"})
        self.assertEqual(len(plan.prune), 7)

    def test_granularities_combine(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"h{i}", start + timedelta(hours=6 * i)) for i in range(40)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, monthly=1, keep_latest=0))
        # Hourly keeps h39, h38; daily adds the newest of days 9 and 8 (h35, h31).
        self.assertEqual(names(plan.keep), {"h39", "h38", "h35", "h31"})
        self.assertEqual(plan.reasons["h39"], ("hourly", "daily", "monthly"))
        self.assertEqual(plan.reasons["h31"], ("daily",))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [art(f"a{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_pinned_kept_with_zero_counts_and_floor(self) -> None:
        artifacts = self.artifacts + [art("old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        a = art("a", datetime(2026, 1, 1, 1, tzinfo=UTC), pinned=True)
        b = art("b", datetime(2026, 1, 1, 2, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(plan.prune, ())

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_rejects_pruned_protected_artifact(self) -> None:
        latest = art("l", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"})))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", start + timedelta(hours=7 * i), pinned=i % 4 == 0) for i in range(60)]
        for keep_latest in range(4):
            plan = plan_retention(artifacts, RetentionPolicy(hourly=1, daily=1, keep_latest=keep_latest))
            self.assertTrue(all(not a.pinned for a in plan.prune))
            self.assertFalse(plan.protected & names(plan.prune))
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        # Pruned a0..a2 with sizes 10 + 20 + 30.
        self.assertEqual(plan.reclaimed_bytes, 60)

    def test_pinned_bytes_not_reclaimed(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art("big", start, size=1_000_000, pinned=True),
            art("small", start + timedelta(days=1), size=5),
            art("new", start + timedelta(days=2), size=7),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        plan = plan_retention([art("a", ts, size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
