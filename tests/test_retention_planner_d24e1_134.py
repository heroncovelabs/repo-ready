import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_134 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def artifact(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(items: tuple[Artifact, ...]) -> list[str]:
    return [item.name for item in items]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            artifact("a", datetime(2026, 1, 1, 12))

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        eastern = timezone(timedelta(hours=-5))
        late_local = artifact("late-local", datetime(2026, 3, 1, 23, 30, tzinfo=eastern))
        early_utc = artifact("early-utc", datetime(2026, 3, 2, 1, 0, tzinfo=UTC))
        plan = plan_retention([early_utc, late_local], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late-local"])
        self.assertEqual(names(plan.prune), ["early-utc"])

    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            artifact("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            artifact("h11-00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
            artifact("h11-30", datetime(2026, 5, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-30", "h10-59"])
        self.assertEqual(names(plan.prune), ["h11-00"])

    def test_daily_boundary_at_midnight(self) -> None:
        items = [
            artifact("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            artifact("after", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-05-03 is a Sunday and 2026-05-04 a Monday.
        items = [
            artifact("sunday", datetime(2026, 5, 3, 12, tzinfo=UTC)),
            artifact("monday", datetime(2026, 5, 4, 12, tzinfo=UTC)),
            artifact("tuesday", datetime(2026, 5, 5, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tuesday", "sunday"])
        self.assertEqual(names(plan.prune), ["monday"])

    def test_monthly_boundary_and_count(self) -> None:
        items = [
            artifact("jan-31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            artifact("feb-01", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            artifact("feb-15", datetime(2026, 2, 15, tzinfo=UTC)),
            artifact("mar-01", datetime(2026, 3, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar-01", "feb-15"])
        self.assertEqual(names(plan.prune), ["feb-01", "jan-31"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 6, 30, 23, tzinfo=UTC)
        items = [artifact(f"a{i:02d}", start - timedelta(hours=6 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(items, policy)
        self.assertEqual(plan.reasons["a00"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a01"], ("hourly",))
        self.assertEqual(plan.reasons["a04"], ("daily",))
        # a08 is Sunday 2026-06-28, the first artifact of the previous ISO week.
        self.assertEqual(plan.reasons["a08"], ("daily", "weekly"))
        self.assertEqual(names(plan.keep), ["a00", "a01", "a04", "a08"])
        self.assertEqual(len(plan.prune), 36)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_pinned_and_floor(self) -> None:
        start = datetime(2026, 7, 1, tzinfo=UTC)
        items = [artifact(f"b{i}", start - timedelta(days=i), pinned=(i == 4)) for i in range(6)]
        plan = plan_retention(items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b0", "b1", "b4"])
        self.assertEqual(plan.protected, frozenset({"b0", "b1", "b4"}))
        self.assertEqual(plan.reasons["b4"], ("pinned",))

    def test_pinned_overrides_tier_pruning(self) -> None:
        items = [
            artifact("new", datetime(2026, 8, 1, 12, tzinfo=UTC)),
            artifact("old-pinned", datetime(2026, 8, 1, 11, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_inventory(self) -> None:
        items = [artifact("only", datetime(2026, 8, 1, tzinfo=UTC))]
        plan = plan_retention(items, RetentionPolicy(keep_latest=5))
        self.assertEqual(names(plan.keep), ["only"])

    def test_duplicate_names_rejected(self) -> None:
        moment = datetime(2026, 8, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([artifact("x", moment), artifact("x", moment)], RetentionPolicy())

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        pinned = artifact("p", datetime(2026, 8, 1, tzinfo=UTC), pinned=True)
        floor = artifact("f", datetime(2026, 8, 2, tzinfo=UTC))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        start = datetime(2026, 9, 1, tzinfo=UTC)
        items = [
            artifact("c0", start, size=1_000),
            artifact("c1", start - timedelta(days=1), size=2_000, pinned=True),
            artifact("c2", start - timedelta(days=2), size=3_000),
            artifact("c3", start - timedelta(days=3), size=4_500),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c2", "c3"])
        self.assertEqual(plan.reclaimed_bytes, 7_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([artifact("d0", datetime(2026, 9, 1, tzinfo=UTC), size=50)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
