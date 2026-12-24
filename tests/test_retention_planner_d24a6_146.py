import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_146 import (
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

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        eastern = timezone(timedelta(hours=-5))
        late = art("late", datetime(2026, 3, 1, 23, 30, tzinfo=eastern))
        early = art("early", datetime(2026, 3, 2, 1, 0, tzinfo=UTC))
        plan = plan_retention([early, late], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_ordering_uses_absolute_time(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        a = art("a", datetime(2026, 3, 1, 13, 0, tzinfo=plus_two))  # 11:00 UTC
        b = art("b", datetime(2026, 3, 1, 12, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["b"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10_59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11_00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
            art("h11_30", datetime(2026, 5, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11_30", "h10_59"])
        self.assertEqual(names(plan.prune), ["h11_00"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d1_end", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2_start", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
            art("d0", datetime(2026, 4, 30, 8, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2_start", "d1_end"])
        self.assertEqual(names(plan.prune), ["d0"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday (week 2).
        artifacts = [
            art("sun", datetime(2026, 1, 4, 23, tzinfo=UTC)),
            art("mon", datetime(2026, 1, 5, 1, tzinfo=UTC)),
            art("tue", datetime(2026, 1, 6, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue", "sun"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb15", datetime(2026, 2, 15, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb15", "jan31"])
        self.assertEqual(names(plan.prune), ["feb1", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 6, 30, 12, tzinfo=UTC)
        artifacts = [art(f"b{i}", start - timedelta(hours=6 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b0"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b1"], ("hourly",))
        # b2 (06-30 00:00) still belongs to 06-30, so b3 (06-29 18:00) heads the next day.
        self.assertNotIn("b2", plan.reasons)
        self.assertEqual(plan.reasons["b3"], ("daily",))
        # b7 (Sunday 06-28 18:00) is also the newest artifact of the previous ISO week.
        self.assertEqual(plan.reasons["b7"], ("daily", "weekly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(set(names(plan.keep)) & set(names(plan.prune)))

    def test_zero_counts_with_no_floor_prunes_everything(self) -> None:
        artifacts = [art(f"a{i}", datetime(2026, 1, 1 + i, tzinfo=UTC)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 3)

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts + timedelta(hours=1))], RetentionPolicy())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 10, tzinfo=UTC)
        self.artifacts = [
            art(f"a{i}", start - timedelta(days=i), size=10 * (i + 1), pinned=(i == 7))
            for i in range(10)
        ]

    def test_pinned_and_floor_survive_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a0", "a1", "a7"])
        self.assertEqual(plan.reasons["a7"], ("pinned",))
        self.assertEqual(plan.reasons["a0"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"a0", "a1", "a7"}))

    def test_pinned_overrides_tier_pruning(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a0", "a1", "a2", "a7"])
        self.assertNotIn("a7", names(plan.prune))

    def test_default_policy_keeps_latest_one(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertIn("a0", names(plan.keep))

    def test_verify_rejects_plan_that_prunes_protected(self) -> None:
        bad = RetentionPlan(keep=(), prune=tuple(self.artifacts))
        with self.assertRaisesRegex(AssertionError, "a0.*a7"):
            verify_plan(bad, self.artifacts, RetentionPolicy(keep_latest=1))

    def test_verify_accepts_generated_plans(self) -> None:
        for count in range(4):
            policy = RetentionPolicy(hourly=count, daily=count, weekly=count, monthly=count, keep_latest=count)
            plan = plan_retention(self.artifacts, policy)
            verify_plan(plan, self.artifacts, policy)
            self.assertTrue(plan.protected.isdisjoint(names(plan.prune)))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 1, 10, tzinfo=UTC)
        artifacts = [
            art("new", start, size=1_000),
            art("mid", start - timedelta(days=1), size=2_500),
            art("old", start - timedelta(days=2), size=4_000, pinned=True),
            art("older", start - timedelta(days=3), size=7_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "older"])
        self.assertEqual(plan.reclaimed_bytes, 9_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", datetime(2026, 1, 1, tzinfo=UTC), size=123)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
