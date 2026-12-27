import random
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_128 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, 12))], RetentionPolicy())

    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        # 23:30 at -02:00 is 01:30 UTC on the next day, so the two share a UTC day.
        minus_two = timezone(timedelta(hours=-2))
        artifacts = [
            art("late-local", datetime(2026, 3, 1, 23, 30, tzinfo=minus_two)),
            art("early-utc", datetime(2026, 3, 2, 0, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late-local"})
        self.assertEqual(names(plan.prune), {"early-utc"})
        self.assertEqual(plan.reasons["late-local"], ("daily",))


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11-00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
            art("h11-30", datetime(2026, 5, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-30", "h10-59"})
        self.assertEqual(names(plan.prune), {"h11-00"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_weekly_boundary_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday: different ISO weeks.
        artifacts = [
            art("sun", datetime(2026, 1, 4, 22, tzinfo=UTC)),
            art("sat", datetime(2026, 1, 3, 22, tzinfo=UTC)),
            art("mon", datetime(2026, 1, 5, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("jan-15", datetime(2026, 1, 15, tzinfo=UTC)),
            art("feb-01", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 31, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-01", "jan-31"})
        self.assertEqual(names(plan.prune), {"jan-15", "dec"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 6, 30, 23, tzinfo=UTC)
        artifacts = [art(f"b{i:03d}", start - timedelta(hours=12 * i)) for i in range(200)]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(sum("hourly" in r for r in plan.reasons.values()), 3)
        self.assertEqual(sum("daily" in r for r in plan.reasons.values()), 7)
        self.assertEqual(sum("weekly" in r for r in plan.reasons.values()), 4)
        self.assertEqual(sum("monthly" in r for r in plan.reasons.values()), 3)
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)

    def test_result_independent_of_input_order(self) -> None:
        start = datetime(2026, 6, 30, 23, tzinfo=UTC)
        artifacts = [art(f"b{i:02d}", start - timedelta(hours=5 * i)) for i in range(60)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1)
        expected = plan_retention(artifacts, policy)
        shuffled = artifacts[:]
        random.Random(7).shuffle(shuffled)
        self.assertEqual(plan_retention(shuffled, policy), expected)


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 4, 10, 12, tzinfo=UTC)
        self.artifacts = [
            art("newest", start, 10),
            art("second", start - timedelta(days=1), 20),
            art("old-pinned", start - timedelta(days=90), 30, pinned=True),
            art("oldest", start - timedelta(days=200), 40),
        ]

    def test_zero_counts_still_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"newest", "old-pinned"})
        self.assertEqual(plan.reasons["newest"], ("latest",))
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"newest", "old-pinned"}))

    def test_latest_floor_size(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"newest", "second", "old-pinned"})
        self.assertEqual(names(plan.prune), {"oldest"})

    def test_pinned_overrides_bucket_selection(self) -> None:
        artifacts = [
            art("keep-by-bucket", datetime(2026, 4, 10, 12, 45, tzinfo=UTC)),
            art("pinned-same-hour", datetime(2026, 4, 10, 12, 5, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"keep-by-bucket", "pinned-same-hour"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        pinned = self.artifacts[2]
        newest = self.artifacts[0]
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(newest,), protected=frozenset({"newest"})))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        rng = random.Random(42)
        start = datetime(2026, 12, 1, tzinfo=UTC)
        for _ in range(50):
            artifacts = [
                art(f"a{i}", start - timedelta(minutes=rng.randrange(200_000)), pinned=rng.random() < 0.1)
                for i in range(40)
            ]
            policy = RetentionPolicy(
                hourly=rng.randrange(4),
                daily=rng.randrange(4),
                weekly=rng.randrange(4),
                monthly=rng.randrange(4),
                keep_latest=rng.randrange(4),
            )
            plan = plan_retention(artifacts, policy)
            self.assertFalse(any(a.pinned or a.name in plan.protected for a in plan.prune))
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 4, 10, 12, tzinfo=UTC)
        artifacts = [
            art("newest", start, 1_000),
            art("mid", start - timedelta(days=1), 2_500),
            art("pinned", start - timedelta(days=2), 9_999, pinned=True),
            art("old", start - timedelta(days=3), 4_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.prune), {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art("only", datetime(2026, 1, 1, tzinfo=UTC), 512)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts + timedelta(hours=1))], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2026, 1, 1, tzinfo=UTC), -5)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
