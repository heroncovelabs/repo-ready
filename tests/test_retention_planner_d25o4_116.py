import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_116 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    UnsafePlanError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, 12))], RetentionPolicy())

    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        late = art("late", datetime(2026, 3, 11, 1, 30, tzinfo=plus_two))
        early = art("early", datetime(2026, 3, 10, 8, 0, tzinfo=UTC))
        plan = plan_retention([late, early], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_orders_by_instant_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        newer = art("newer", datetime(2026, 3, 10, 9, 0, tzinfo=minus_five))  # 14:00 UTC
        older = art("older", datetime(2026, 3, 10, 12, 0, tzinfo=UTC))
        plan = plan_retention([older, newer], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["newer"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
        artifacts = [
            art("h10a", base),
            art("h10b", base + timedelta(minutes=59, seconds=59)),
            art("h11", base + timedelta(hours=1)),
            art("h09", base - timedelta(seconds=1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a", "h09"])

    def test_daily_boundary_at_midnight(self) -> None:
        midnight = datetime(2026, 5, 2, tzinfo=UTC)
        artifacts = [art("before", midnight - timedelta(microseconds=1)), art("at", midnight)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["at", "before"])
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["at"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday; 2026-01-05 starts ISO week 2.
        sunday = art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC))
        saturday = art("sat", datetime(2026, 1, 3, 23, 0, tzinfo=UTC))
        monday = art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC))
        plan = plan_retention([sunday, saturday, monday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_boundary_across_year(self) -> None:
        artifacts = [
            art("dec-early", datetime(2025, 12, 1, tzinfo=UTC)),
            art("dec-late", datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 1, tzinfo=UTC)),
            art("nov", datetime(2025, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan", "dec-late"])
        self.assertEqual(plan.reasons["jan"], ("monthly",))

    def test_tiers_combine_and_record_reasons(self) -> None:
        now = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
        artifacts = [art(f"d{i}", now - timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["d0"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d2"], ("daily",))
        # 2026-06-15 is a Monday, so d1 (Sunday) is the newest of the previous ISO week.
        self.assertEqual(plan.reasons["d1"], ("daily", "weekly"))
        # The newest May artifact is 2026-05-31, i.e. d15.
        self.assertEqual(plan.reasons["d15"], ("monthly",))
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2", "d15"])
        self.assertEqual(len(plan.prune), 56)

    def test_count_larger_than_history_keeps_everything(self) -> None:
        now = datetime(2026, 6, 15, tzinfo=UTC)
        artifacts = [art(f"a{i}", now - timedelta(days=i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10, keep_latest=0))
        self.assertEqual(plan.prune, ())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        now = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
        self.artifacts = [art(f"a{i}", now - timedelta(hours=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a0", "a1"])
        self.assertEqual(plan.reasons["a0"], ("latest",))

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a0"])

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[4] = art("a4", artifacts[4].created_at, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["a4"])
        self.assertEqual(plan.reasons["a4"], ("pinned",))
        self.assertEqual(names(plan.protected), ["a4"])

    def test_pinned_artifact_outside_tier_window_is_kept(self) -> None:
        old = art("old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)
        plan = plan_retention([*self.artifacts, old], RetentionPolicy(hourly=1, keep_latest=1))
        self.assertIn("old", names(plan.keep))
        self.assertNotIn("old", names(plan.prune))

    def test_verify_plan_rejects_pruning_pinned(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        artifacts = [*self.artifacts, pinned]
        bad = RetentionPlan(keep=tuple(self.artifacts), prune=(pinned,))
        with self.assertRaisesRegex(UnsafePlanError, "p"):
            verify_plan(bad, artifacts, RetentionPolicy(keep_latest=0))

    def test_verify_plan_rejects_pruning_latest(self) -> None:
        bad = RetentionPlan(keep=tuple(self.artifacts[1:]), prune=(self.artifacts[0],))
        with self.assertRaisesRegex(UnsafePlanError, "a0"):
            verify_plan(bad, self.artifacts, RetentionPolicy(keep_latest=1))

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        now = datetime(2026, 6, 15, tzinfo=UTC)
        artifacts = [art(f"x{i}", now - timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(100)]
        for floor in range(4):
            policy = RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, keep_latest=floor)
            plan = plan_retention(artifacts, policy)
            pruned = names(plan.prune)
            self.assertFalse(any(a.pinned for a in plan.prune))
            for name in [f"x{i}" for i in range(floor)]:
                self.assertNotIn(name, pruned)

    def test_rejects_invalid_policy_and_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        dup = [art("a", datetime(2026, 1, 1, tzinfo=UTC)), art("a", datetime(2026, 1, 2, tzinfo=UTC))]
        with self.assertRaises(ValueError):
            plan_retention(dup, RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        now = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
        artifacts = [
            art("new", now, size=1_000),
            art("mid", now - timedelta(hours=1), size=2_000, pinned=True),
            art("old", now - timedelta(hours=2), size=4_000),
            art("older", now - timedelta(hours=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["old", "older"])
        self.assertEqual(plan.reclaimed_bytes, 12_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", datetime(2026, 1, 1, tzinfo=UTC), size=500)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
