import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_085 import (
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


def names(items: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in items}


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


class TestTimezones(unittest.TestCase):
    def test_offsets_normalized_to_utc_buckets(self) -> None:
        # 23:30 at -05:00 is 04:30 UTC on the next day.
        est = timezone(timedelta(hours=-5))
        late_local = art("late", datetime(2026, 3, 1, 23, 30, tzinfo=est))
        same_utc_day = art("early", datetime(2026, 3, 2, 1, 0, tzinfo=UTC))
        plan = plan_retention(
            [late_local, same_utc_day], RetentionPolicy(daily=2, keep_latest=0)
        )
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        plus9 = timezone(timedelta(hours=9))
        # 10:00+09:00 is 01:00 UTC, older than 02:00 UTC.
        older = art("older", datetime(2026, 3, 1, 10, 0, tzinfo=plus9))
        newer = art("newer", datetime(2026, 3, 1, 2, 0, tzinfo=UTC))
        plan = plan_retention([older, newer], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"newer"})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        base = datetime(2026, 5, 1, 10, tzinfo=UTC)
        items = [
            art("h10-00", base),
            art("h10-59", base + timedelta(minutes=59, seconds=59)),
            art("h11-00", base + timedelta(hours=1)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h10-59", "h11-00"})
        self.assertEqual(names(plan.prune), {"h10-00"})

    def test_daily_boundary_at_midnight(self) -> None:
        items = [
            art("d1-early", datetime(2026, 5, 1, 0, 0, tzinfo=UTC)),
            art("d1-late", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2-midnight", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d1-late", "d2-midnight"})

    def test_weekly_boundary_uses_iso_monday(self) -> None:
        # 2026-05-03 is a Sunday, 2026-05-04 a Monday.
        items = [
            art("sat", datetime(2026, 5, 2, 12, tzinfo=UTC)),
            art("sun", datetime(2026, 5, 3, 12, tzinfo=UTC)),
            art("mon", datetime(2026, 5, 4, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})
        self.assertEqual(plan.reasons["sun"], ("weekly",))

    def test_monthly_boundary(self) -> None:
        items = [
            art("jan-first", datetime(2026, 1, 1, tzinfo=UTC)),
            art("jan-last", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb-first", datetime(2026, 2, 1, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan-last", "feb-first"})
        self.assertEqual(names(plan.prune), {"jan-first", "dec"})

    def test_combined_gfs_schedule(self) -> None:
        base = datetime(2026, 6, 30, 23, tzinfo=UTC)
        items = [art(f"a{i:03d}", base - timedelta(hours=6 * i)) for i in range(200)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(items, policy)
        kept = plan.reasons
        self.assertEqual(sum("hourly" in r for r in kept.values()), 2)
        self.assertEqual(sum("daily" in r for r in kept.values()), 3)
        self.assertEqual(sum("weekly" in r for r in kept.values()), 2)
        self.assertEqual(sum("monthly" in r for r in kept.values()), 2)
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertTrue(names(plan.keep).isdisjoint(names(plan.prune)))

    def test_fewer_buckets_than_count_keeps_one_per_bucket(self) -> None:
        base = datetime(2026, 6, 1, tzinfo=UTC)
        items = [art(f"x{i}", base + timedelta(minutes=i)) for i in range(3)]
        plan = plan_retention(items, RetentionPolicy(daily=7, keep_latest=0))
        self.assertEqual(names(plan.keep), {"x2"})


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        self.items = [art(f"b{i}", base + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b3", "b4"})
        self.assertEqual(plan.protected, frozenset({"b3", "b4"}))

    def test_zero_everything_prunes_all_unpinned(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())

    def test_pinned_override_with_zero_counts(self) -> None:
        items = list(self.items)
        items[0] = art("b0", items[0].created_at, size=10, pinned=True)
        plan = plan_retention(items, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0"})
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertIn("b0", plan.protected)

    def test_pinned_and_latest_never_in_prune(self) -> None:
        items = [art(a.name, a.created_at, a.size_bytes, pinned=a.name == "b1") for a in self.items]
        plan = plan_retention(items, RetentionPolicy(daily=1, keep_latest=1))
        self.assertTrue(names(plan.prune).isdisjoint({"b1", "b4"}))
        self.assertTrue(plan.protected.issubset(names(plan.keep)))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        latest = art("n", datetime(2026, 1, 2, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(latest,), prune=(pinned,)), RetentionPolicy(keep_latest=0))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(pinned,), prune=(latest,)), RetentionPolicy(keep_latest=1))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        items = [art(f"c{i}", base + timedelta(days=i), size=1000 * (i + 1)) for i in range(4)]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        # c3 kept; c0..c2 pruned: 1000 + 2000 + 3000.
        self.assertEqual(plan.reclaimed_bytes, 6000)

    def test_pinned_bytes_not_reclaimed(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        items = [
            art("big-pinned", base, size=10**9, pinned=True),
            art("small", base + timedelta(days=1), size=5),
            art("newest", base + timedelta(days=2), size=7),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"small"})
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
