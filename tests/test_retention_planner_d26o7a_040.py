import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_040 import (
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


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", datetime(2026, 1, 1, 10, 5, tzinfo=UTC)),
            art("b", datetime(2026, 1, 1, 10, 50, tzinfo=UTC)),
            art("c", datetime(2026, 1, 1, 11, 0, tzinfo=UTC)),
            art("d", datetime(2026, 1, 1, 9, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 1, 2, 0, 0, 0, tzinfo=UTC)),
            art("earlier", datetime(2026, 1, 1, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-01-04 is a Sunday; 2026-01-05 starts a new ISO week.
        artifacts = [
            art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2026, 1, 5, 1, 0, tzinfo=UTC)),
            art("sat", datetime(2026, 1, 3, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon"])
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb-start", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan-mid", datetime(2026, 1, 15, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-start", "jan-end", "dec"])
        self.assertEqual(names(plan.prune), ["jan-mid"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [art(f"d{i}", start + timedelta(hours=6 * i)) for i in range(20)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=1, monthly=1, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        newest = "d19"
        self.assertEqual(plan.reasons[newest], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d18"], ("hourly",))
        # Days 3/4 and 3/3 each keep their newest build (18:00).
        self.assertEqual(plan.reasons["d15"], ("daily",))
        self.assertEqual(plan.reasons["d11"], ("daily",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 20)

    def test_zero_counts_prune_everything_unprotected(self) -> None:
        artifacts = [art(f"x{i}", datetime(2026, 1, 1, i, tzinfo=UTC)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["x2", "x1", "x0"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-01-02 03:00+05:00 is 2026-01-01 22:00 UTC, same UTC day as "utc".
        artifacts = [
            art("offset", datetime(2026, 1, 2, 3, 0, tzinfo=plus_five)),
            art("utc", datetime(2026, 1, 1, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc"])
        self.assertEqual(names(plan.prune), ["offset"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 5, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_latest_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.reasons["b4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_default_policy_keeps_latest_one(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b4"])

    def test_pinned_override_with_zero_counts(self) -> None:
        self.artifacts[0] = replace(self.artifacts[0], pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertNotIn("b0", names(plan.prune))

    def test_pinned_and_tier_reasons_accumulate(self) -> None:
        self.artifacts[4] = replace(self.artifacts[4], pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(plan.reasons["b4"], ("pinned", "latest", "daily"))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        pinned = replace(self.artifacts[0], pinned=True)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(self.artifacts[1],), protected=frozenset({"b1"})))
        verify_plan(RetentionPlan(keep=(), prune=(self.artifacts[1],)))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [
            art("a", start, size=1_000),
            art("b", start + timedelta(days=1), size=2_000, pinned=True),
            art("c", start + timedelta(days=2), size=4_000),
            art("d", start + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", datetime(2026, 1, 1, tzinfo=UTC), size=123)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", ts), art("dup", ts + timedelta(hours=1))], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("neg", datetime(2026, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy())

    def test_input_order_does_not_matter(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"n{i}", start + timedelta(hours=7 * i)) for i in range(10)]
        policy = RetentionPolicy(hourly=2, daily=2, keep_latest=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy))


if __name__ == "__main__":
    unittest.main()
