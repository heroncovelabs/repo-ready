import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_140 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("naive", datetime(2026, 1, 1, 12))

    def test_offsets_normalised_to_utc_for_bucketing(self) -> None:
        # 2026-01-01T23:30-02:00 is 2026-01-02T01:30Z, same UTC day as "b".
        minus_two = timezone(timedelta(hours=-2))
        a = art("a", datetime(2026, 1, 1, 23, 30, tzinfo=minus_two))
        b = art("b", datetime(2026, 1, 2, 3, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_ordering_uses_utc_instant_not_wall_clock(self) -> None:
        tokyo = timezone(timedelta(hours=9))
        # Wall clock 10:00+09:00 is 01:00Z, earlier than 05:00Z.
        early = art("early", datetime(2026, 3, 1, 10, 0, tzinfo=tokyo))
        late = art("late", datetime(2026, 3, 1, 5, 0, tzinfo=UTC))
        plan = plan_retention([early, late], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["late"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        arts = [
            art("h10-00", datetime(2026, 5, 1, 10, 0, tzinfo=UTC)),
            art("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11-00", datetime(2026, 5, 1, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-00", "h10-59"])
        self.assertEqual(names(plan.prune), ["h10-00"])

    def test_daily_boundary_at_midnight(self) -> None:
        arts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight"])
        plan = plan_retention(arts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "before"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        arts = [
            art("sun", datetime(2026, 5, 3, 23, 0, tzinfo=UTC)),  # Sunday, ISO week 18
            art("sat", datetime(2026, 5, 2, 12, 0, tzinfo=UTC)),  # Saturday, ISO week 18
            art("mon", datetime(2026, 5, 4, 0, 0, tzinfo=UTC)),  # Monday, ISO week 19
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=4, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_boundary_and_count_limit(self) -> None:
        arts = [
            art("jan-end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb-start", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb-mid", datetime(2026, 2, 15, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb-mid"])
        self.assertEqual(names(plan.prune), ["feb-start", "jan-end"])

    def test_granularities_combine(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        # Every 6 hours from 2026-01-01T00:00Z to 2026-03-01T18:00Z.
        arts = [art(f"a{i:03d}", start + timedelta(hours=6 * i)) for i in range(240)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(arts, policy)
        self.assertEqual(plan.reasons["a239"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a238"], ("hourly",))
        # Newest of 2026-02-28 (18:00Z) is the second daily and monthly bucket.
        self.assertEqual(plan.reasons["a235"], ("daily", "monthly"))
        self.assertEqual(len(plan.keep), 5)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(arts))
        self.assertFalse(set(names(plan.keep)) & set(names(plan.prune)))

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        self.arts = [
            art(f"build-{i}", start + timedelta(days=i), size=10 * (i + 1), pinned=(i == 0))
            for i in range(5)
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.arts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["build-4", "build-3", "build-0"])
        self.assertEqual(plan.reasons["build-0"], ("pinned",))
        self.assertEqual(plan.reasons["build-4"], ("latest",))
        self.assertEqual(plan.protected_names, {"build-0", "build-3", "build-4"})

    def test_pinned_overrides_policy_that_would_prune(self) -> None:
        plan = plan_retention(self.arts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertIn("build-0", names(plan.keep))
        self.assertNotIn("build-0", names(plan.prune))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["build-4", "build-0"])

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        bad = RetentionPlan(keep=(), prune=(self.arts[0],), reasons={})
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        bad = RetentionPlan(keep=(), prune=(self.arts[4],), reasons={"build-4": ("latest",)})
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([self.arts[1], self.arts[1]], RetentionPolicy())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        arts = [
            art(f"build-{i}", start + timedelta(days=i), size=10 * (i + 1), pinned=(i == 0))
            for i in range(5)
        ]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=2))
        # Pruned: build-1 (20) and build-2 (30).
        self.assertEqual(names(plan.prune), ["build-2", "build-1"])
        self.assertEqual(plan.reclaimed_bytes, 50)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", datetime(2026, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
