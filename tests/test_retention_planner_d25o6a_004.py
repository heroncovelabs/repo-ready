import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_004 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, 12))], RetentionPolicy())

    def test_offsets_normalized_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-01-02 01:30 at +02:00 is 2026-01-01 23:30 UTC, same day as "b".
        artifacts = [
            art("a", datetime(2026, 1, 2, 1, 30, tzinfo=plus_two)),
            art("b", datetime(2026, 1, 1, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["b"])
        self.assertEqual(plan.keep[0].created_at.tzinfo, UTC)
        self.assertEqual(plan.keep[0].created_at, datetime(2026, 1, 1, 23, 30, tzinfo=UTC))

    def test_order_is_newest_first(self) -> None:
        base = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", base + timedelta(hours=i)) for i in range(4)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=4, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a3", "a2", "a1", "a0"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10_early", datetime(2026, 5, 1, 10, 0, tzinfo=UTC)),
            art("h10_late", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11", datetime(2026, 5, 1, 11, 0, tzinfo=UTC)),
            art("h09", datetime(2026, 5, 1, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10_late"])
        self.assertEqual(names(plan.prune), ["h10_early", "h09"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_weekly_uses_iso_weeks(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 5, 3, 12, tzinfo=UTC)),  # Sunday, ISO week 18
            art("mon", datetime(2026, 5, 4, 12, tzinfo=UTC)),  # Monday, ISO week 19
            art("tue", datetime(2026, 5, 5, 12, tzinfo=UTC)),  # Tuesday, ISO week 19
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue", "sun"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_monthly_boundary_and_limit(self) -> None:
        artifacts = [
            art("jan_end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb_start", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb_mid", datetime(2026, 2, 15, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb_mid"])
        self.assertEqual(names(plan.prune), ["feb_start", "jan_end"])

    def test_granularities_combine_and_record_reasons(self) -> None:
        base = datetime(2026, 6, 30, 12, tzinfo=UTC)
        artifacts = [art(f"d{i}", base - timedelta(days=i)) for i in range(40)]
        policy = RetentionPolicy(hourly=1, daily=2, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # d0 is Tue 6/30; d2 (Sun 6/28) is newest of the previous ISO week;
        # d30 (5/31) is newest of May.
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2", "d30"])
        self.assertEqual(plan.reasons["d0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d1"], ("daily",))
        self.assertEqual(plan.reasons["d2"], ("weekly",))
        self.assertEqual(plan.reasons["d30"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 7, 1, tzinfo=UTC)
        self.artifacts = [
            art("old_pinned", base - timedelta(days=400), pinned=True),
            art("old", base - timedelta(days=300)),
            art("mid", base - timedelta(days=10)),
            art("new", base),
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["new", "mid", "old_pinned"])
        self.assertEqual(names(plan.prune), ["old"])
        self.assertEqual(plan.protected, frozenset({"new", "mid", "old_pinned"}))
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))

    def test_zero_floor_and_counts_keep_only_pinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old_pinned"])

    def test_default_policy_keeps_latest_one(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new", "old_pinned"])

    def test_pinned_overrides_bucket_selection(self) -> None:
        artifacts = [
            art("early_pinned", datetime(2026, 8, 1, 1, tzinfo=UTC), pinned=True),
            art("late", datetime(2026, 8, 1, 22, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "early_pinned"])
        self.assertEqual(plan.prune, ())

    def test_pruned_never_contains_protected(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"a{i}", base + timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(60)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, weekly=1, keep_latest=3))
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)
            self.assertNotIn(artifact.name, plan.protected)
        self.assertTrue({"a59", "a58", "a57"} <= set(names(plan.keep)))

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)
        floor = art("f", datetime(2026, 1, 1, tzinfo=UTC))
        bad_floor = RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad_floor)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 9, 1, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("p1", base - timedelta(days=1), size=250),
            art("p2", base - timedelta(days=2), size=750),
            art("pin", base - timedelta(days=3), size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["p1", "p2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", datetime(2026, 1, 1, tzinfo=UTC))], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy())

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when), art("a", when)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
