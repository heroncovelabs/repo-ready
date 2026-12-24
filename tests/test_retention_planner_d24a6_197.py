import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_197 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(items: tuple[Artifact, ...]) -> set[str]:
    return {item.name for item in items}


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", datetime(2026, 5, 1, 10, 0, tzinfo=UTC)),
            art("b", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("c", datetime(2026, 5, 1, 11, 0, tzinfo=UTC)),
            art("d", datetime(2026, 5, 1, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "b"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_daily_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("late", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
            art("older", datetime(2026, 5, 1, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"early", "late"})
        self.assertEqual(plan.reasons["late"], ("daily",))

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-05-03 is a Sunday; 2026-05-04 starts a new ISO week.
        artifacts = [
            art("mon", datetime(2026, 5, 4, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2026, 5, 3, 23, 0, tzinfo=UTC)),
            art("sat", datetime(2026, 5, 2, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jun1", datetime(2026, 6, 1, 0, 0, tzinfo=UTC)),
            art("may31", datetime(2026, 5, 31, 23, 59, tzinfo=UTC)),
            art("may1", datetime(2026, 5, 1, 0, 0, tzinfo=UTC)),
            art("apr", datetime(2026, 4, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jun1", "may31"})
        self.assertEqual(names(plan.prune), {"may1", "apr"})

    def test_combined_policy_records_all_reasons(self) -> None:
        base = datetime(2026, 5, 10, 12, tzinfo=UTC)
        artifacts = [art(f"h{i}", base - timedelta(hours=i)) for i in range(72)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=3, daily=3, weekly=1, monthly=1, keep_latest=1)
        )
        self.assertEqual(plan.reasons["h0"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(names(plan.keep), {"h0", "h1", "h2", "h13", "h37"})
        self.assertEqual(len(plan.keep) + len(plan.prune), 72)


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 01:30 local on May 2 is 23:30 UTC on May 1.
            art("local", datetime(2026, 5, 2, 1, 30, tzinfo=plus_two)),
            art("utc", datetime(2026, 5, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_ordering_compares_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("wall-later", datetime(2026, 5, 1, 12, 0, tzinfo=UTC)),
            art("instant-later", datetime(2026, 5, 1, 8, 0, tzinfo=minus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"instant-later"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 5, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", base - timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b0", "b1"})
        self.assertEqual(plan.reasons["b1"], ("latest",))

    def test_pinned_kept_even_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("old-pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pin"})
        self.assertEqual(plan.reasons["old-pin"], ("pinned",))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        pinned = art("pin", datetime(2026, 4, 30, 1, tzinfo=UTC), pinned=True)
        plan = plan_retention(self.artifacts + [pinned], RetentionPolicy(daily=1, keep_latest=0))
        self.assertIn("pin", names(plan.keep))
        self.assertNotIn("pin", names(plan.prune))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        pinned = art("pin", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=tuple(self.artifacts), prune=(pinned,))
        with self.assertRaises(AssertionError):
            verify_plan(bad, self.artifacts + [pinned], RetentionPolicy(keep_latest=0))

    def test_verify_plan_rejects_pruned_latest(self) -> None:
        bad = RetentionPlan(keep=tuple(self.artifacts[1:]), prune=(self.artifacts[0],))
        with self.assertRaises(AssertionError):
            verify_plan(bad, self.artifacts, RetentionPolicy(keep_latest=1))

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(self.artifacts + [self.artifacts[0]], RetentionPolicy())


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [
            art("new", base, size=1_000),
            art("mid", base - timedelta(days=1), size=2_500),
            art("old", base - timedelta(days=2), size=4_000, pinned=True),
            art("oldest", base - timedelta(days=3), size=7_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"mid", "oldest"})
        self.assertEqual(plan.reclaimed_bytes, 9_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", base - timedelta(days=i), size=50) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))
