import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_179 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 12), 1)

    def test_offset_timestamps_bucketed_in_utc(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        eastern = timezone(timedelta(hours=-5))
        artifacts = [
            art("late-local", datetime(2026, 3, 1, 23, 30, tzinfo=eastern)),
            art("early-utc", datetime(2026, 3, 2, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        # Both fall on 2026-03-02 UTC, so only the newest is kept.
        self.assertEqual(names(plan.keep), {"late-local"})
        self.assertEqual(names(plan.prune), {"early-utc"})

    def test_ordering_uses_utc_instant(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("a", datetime(2026, 3, 1, 11, 0, tzinfo=plus_two)),  # 09:00 UTC
            art("b", datetime(2026, 3, 1, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"b"})


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 5, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("h12-00", base),
            art("h12-59", base.replace(minute=59, second=59)),
            art("h13-00", base.replace(hour=13)),
            art("h11-30", base.replace(hour=11, minute=30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h13-00", "h12-59"})
        self.assertEqual(names(plan.prune), {"h12-00", "h11-30"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 10, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 5, 11, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sunday", datetime(2026, 5, 10, 23, 0, tzinfo=UTC)),
            art("monday", datetime(2026, 5, 11, 1, 0, tzinfo=UTC)),
            art("saturday", datetime(2026, 5, 9, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})
        self.assertEqual(names(plan.prune), {"saturday"})

    def test_weekly_iso_year_boundary(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            art("dec31", datetime(2026, 12, 31, 12, tzinfo=UTC)),
            art("jan01", datetime(2027, 1, 1, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan01"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb01", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan15", datetime(2026, 1, 15, tzinfo=UTC)),
            art("dec20", datetime(2025, 12, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb01", "jan31"})
        self.assertEqual(names(plan.prune), {"jan15", "dec20"})

    def test_granularities_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"d{i:02d}", start + timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # Newest is d59 = 2026-03-01 (Sun); d58 = 2026-02-28 closes February.
        self.assertEqual(plan.reasons["d59"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["d57"], ("daily",))
        self.assertEqual(plan.reasons["d52"], ("weekly",))  # Sun 2026-02-22
        self.assertEqual(names(plan.keep), {"d59", "d58", "d57", "d52"})
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(hours=i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b5"})

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("old-pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pin"})
        self.assertEqual(plan.reasons["old-pin"], ("pinned",))
        self.assertEqual(plan.protected_names, frozenset({"old-pin"}))

    def test_pinned_kept_alongside_bucket_picks(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[2] = art("b2", artifacts[2].created_at, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b5", "b2"})

    def test_verify_rejects_pruned_pinned(self) -> None:
        pinned = art("pin", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        newer = art("new", datetime(2026, 1, 2, tzinfo=UTC))
        bad = RetentionPlan(keep=(newer,), prune=(pinned,))
        with self.assertRaises(ValueError):
            verify_plan(bad, [pinned, newer], RetentionPolicy(keep_latest=1))

    def test_verify_rejects_pruned_latest(self) -> None:
        bad = RetentionPlan(keep=tuple(self.artifacts[:-1]), prune=(self.artifacts[-1],))
        with self.assertRaises(ValueError):
            verify_plan(bad, self.artifacts, RetentionPolicy(keep_latest=1))

    def test_verify_rejects_incomplete_or_overlapping_plan(self) -> None:
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=()), self.artifacts, RetentionPolicy(keep_latest=0))
        a = self.artifacts[0]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(a,), prune=(a,)), [a], RetentionPolicy(keep_latest=0))

    def test_generated_plan_never_prunes_protected(self) -> None:
        artifacts = self.artifacts + [art("pin", datetime(2025, 6, 1, tzinfo=UTC), pinned=True)]
        policy = RetentionPolicy(keep_latest=3)
        plan = plan_retention(artifacts, policy)
        self.assertFalse(names(plan.prune) & {"pin", "b5", "b4", "b3"})
        verify_plan(plan, artifacts, policy)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art("a", start, size=1_000),
            art("b", start + timedelta(hours=1), size=2_500),
            art("c", start + timedelta(hours=2), size=4_000, pinned=True),
            art("d", start + timedelta(hours=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"a", "b"})
        self.assertEqual(plan.reclaimed_bytes, 3_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        plan = plan_retention([art("only", ts, size=999)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan_retention([], RetentionPolicy()).reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), -1)


if __name__ == "__main__":
    unittest.main()
