import random
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_164 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("build-1", datetime(2024, 1, 1), 10)

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 00:30 at +02:00 is 22:30 UTC on the previous day, sharing a UTC day with b.
        a = art("a", at(2024, 1, 1, 0, 30, tz=timezone(timedelta(hours=2))))
        b = art("b", at(2023, 12, 31, 23, 0))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b"})
        self.assertEqual(names(plan.prune), {"a"})

    def test_same_instant_in_different_zones_orders_by_name(self) -> None:
        a = art("a", at(2024, 1, 1, 12))
        b = art("b", at(2024, 1, 1, 7, tz=timezone(timedelta(hours=-5))))
        plan = plan_retention([b, a], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"a"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-early", at(2024, 3, 5, 10, 0, 0)),
            art("h10-late", at(2024, 3, 5, 10, 59, 59)),
            art("h11", at(2024, 3, 5, 11, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10-late"})
        self.assertEqual(names(plan.prune), {"h10-early"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d4", at(2024, 3, 4, 23, 59, 59)),
            art("d5", at(2024, 3, 5, 0, 0, 0)),
            art("d5-noon", at(2024, 3, 5, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d5-noon", "d4"})

    def test_weekly_uses_iso_weeks(self) -> None:
        artifacts = [
            art("sun", at(2024, 1, 7, 23, 59)),  # ISO 2024-W01
            art("mon", at(2024, 1, 8, 0, 0)),  # ISO 2024-W02
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})

    def test_weekly_across_year_boundary(self) -> None:
        # 2024-12-30 and 2025-01-01 both fall in ISO 2025-W01.
        artifacts = [art("dec30", at(2024, 12, 30, 9)), art("jan1", at(2025, 1, 1, 9))]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan1"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan", at(2024, 1, 31, 23, 59, 59)),
            art("feb-1", at(2024, 2, 1, 0, 0, 0)),
            art("feb-29", at(2024, 2, 29, 12)),
            art("dec", at(2023, 12, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-29", "jan"})
        self.assertEqual(names(plan.prune), {"feb-1", "dec"})

    def test_combined_tiers_union(self) -> None:
        start = at(2024, 5, 1)
        artifacts = [art(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(120)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0))
        # Newest build b119 is 2024-05-30 18:00 UTC (a Thursday).
        # hourly: b119, b118; daily: b119, b115 (May 29), b111 (May 28);
        # weekly: b119, b103 (Sun May 26 18:00); monthly: only May exists, so b119.
        self.assertEqual(names(plan.keep), {"b119", "b118", "b115", "b111", "b103"})
        self.assertEqual(plan.reasons["b119"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b103"], ("weekly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_input_order_does_not_matter(self) -> None:
        start = at(2024, 5, 1)
        artifacts = [art(f"b{i:03d}", start + timedelta(hours=5 * i)) for i in range(50)]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1)
        expected = plan_retention(artifacts, policy)
        shuffled = artifacts[:]
        random.Random(7).shuffle(shuffled)
        self.assertEqual(plan_retention(shuffled, policy), expected)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2024, 1, 1)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i), size=1000 + i) for i in range(6)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b5"})

    def test_pinned_kept_even_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("release-1.0", at(2020, 6, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release-1.0"})
        self.assertEqual(plan.reasons["release-1.0"], ("pinned",))
        self.assertIn("release-1.0", plan.protected)

    def test_pinned_overrides_bucket_loser(self) -> None:
        # Both share an hour; only the newest wins the bucket, but the pin keeps the older one.
        old = art("old", at(2024, 1, 1, 10, 5), pinned=True)
        new = art("new", at(2024, 1, 1, 10, 50))
        plan = plan_retention([old, new], RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"old", "new"})
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_inventory(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=50))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", at(2024, 1, 1), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("latest", at(2024, 1, 1))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))

    def test_generated_plans_never_prune_protected(self) -> None:
        rng = random.Random(42)
        start = at(2023, 1, 1)
        for _ in range(50):
            artifacts = [
                art(f"a{i}", start + timedelta(minutes=rng.randrange(0, 60 * 24 * 400)), pinned=rng.random() < 0.1)
                for i in range(40)
            ]
            policy = RetentionPolicy(*(rng.randrange(0, 4) for _ in range(5)))
            plan = plan_retention(artifacts, policy)
            verify_plan(plan)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertFalse(names(plan.prune) & plan.protected)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            Artifact("x", at(2024, 1, 1), -5)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", at(2024, 1, 1)), art("dup", at(2024, 1, 2))], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2024, 1, 3), size=500),
            art("drop-1", at(2024, 1, 2), size=1_500),
            art("drop-2", at(2024, 1, 1), size=2_048),
            art("pin", at(2023, 1, 1), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop-1", "drop-2"})
        self.assertEqual(plan.reclaimed_bytes, 3_548)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
