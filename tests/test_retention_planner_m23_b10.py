import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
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


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC the next day.
        eastern = timezone(timedelta(hours=-5))
        late_local = art("late", datetime(2026, 3, 1, 23, 30, tzinfo=eastern))
        same_utc_day = art("early", datetime(2026, 3, 2, 1, 0, tzinfo=UTC))
        plan = plan_retention([late_local, same_utc_day], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_keep_is_ordered_newest_first(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        items = [art(f"d{i}", base + timedelta(days=i)) for i in range(3)]
        plan = plan_retention(items, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual([a.name for a in plan.keep], ["d2", "d1", "d0"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        items = [
            art("h10a", datetime(2026, 1, 1, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2026, 1, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11", datetime(2026, 1, 1, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a"})

    def test_daily_boundary_at_midnight(self) -> None:
        items = [
            art("before", datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 1, 2, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        items = [
            art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC)),  # ISO week 1
            art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),  # ISO week 2
            art("tue", datetime(2026, 1, 6, 0, 0, tzinfo=UTC)),  # ISO week 2
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tue", "sun"})
        self.assertEqual(names(plan.prune), {"mon"})

    def test_monthly_boundary_across_year(self) -> None:
        items = [
            art("dec", datetime(2025, 12, 31, 23, 59, tzinfo=UTC)),
            art("jan1", datetime(2026, 1, 1, 0, 0, tzinfo=UTC)),
            art("jan2", datetime(2026, 1, 15, tzinfo=UTC)),
            art("nov", datetime(2025, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan2", "dec"})
        self.assertEqual(names(plan.prune), {"jan1", "nov"})

    def test_combined_periods_share_artifacts(self) -> None:
        base = datetime(2026, 6, 30, 12, tzinfo=UTC)
        items = [art(f"d{i}", base - timedelta(days=i)) for i in range(60)]
        plan = plan_retention(
            items, RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        self.assertEqual(plan.reasons["d0"], ("hourly", "daily", "weekly", "monthly"))
        # 2026-06-30 is a Tuesday; the previous ISO week's newest is Sunday 06-28.
        self.assertEqual(names(plan.keep), {"d0", "d1", "d2", "d30"})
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
        base = datetime(2026, 2, 1, tzinfo=UTC)
        self.items = [art(f"a{i}", base + timedelta(hours=i)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a4"})

    def test_pinned_override_with_zero_counts(self) -> None:
        old = art("old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)
        plan = plan_retention([*self.items, old], RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertIn("old", plan.protected)
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_pinned_override_outside_buckets(self) -> None:
        pinned = art("a0", self.items[0].created_at, pinned=True)
        plan = plan_retention([pinned, *self.items[1:]], RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a4", "a0"})

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)
        floor = art("f", datetime(2026, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        items = [art(f"x{i}", base + timedelta(hours=7 * i), pinned=i % 4 == 0) for i in range(80)]
        for keep_latest in (0, 1, 5):
            plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=keep_latest))
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 4, 1, tzinfo=UTC)
        items = [
            art("new", base + timedelta(hours=3), size=1_000),
            art("pin", base + timedelta(hours=2), size=5_000, pinned=True),
            art("mid", base + timedelta(hours=1), size=250),
            art("old", base, size=750),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        ts = datetime(2026, 4, 1, tzinfo=UTC)
        plan = plan_retention([art("only", ts, size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", datetime(2026, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
