import random
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_128 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12, 0))

    def test_offsets_normalised_to_utc_for_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-01-02 01:30+02:00 is 2026-01-01 23:30 UTC: same UTC day as "late".
        artifacts = [
            art("late", datetime(2026, 1, 1, 23, 45, tzinfo=UTC)),
            art("offset", datetime(2026, 1, 2, 1, 30, tzinfo=plus_two)),
            art("prev", datetime(2025, 12, 31, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "prev"])
        self.assertEqual(names(plan.prune), ["offset"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("utc", datetime(2026, 3, 1, 10, 0, tzinfo=UTC)),
            art("eastern", datetime(2026, 3, 1, 6, 0, tzinfo=minus_five)),  # 11:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["eastern"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10_end", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h10_start", datetime(2026, 5, 1, 10, 0, 0, tzinfo=UTC)),
            art("h09_end", datetime(2026, 5, 1, 9, 59, 59, tzinfo=UTC)),
            art("h08", datetime(2026, 5, 1, 8, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h10_end", "h09_end"])
        self.assertEqual(names(plan.prune), ["h10_start", "h08"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d2_midnight", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
            art("d1_last", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("d1_first", datetime(2026, 5, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2_midnight", "d1_last"])

    def test_weekly_uses_iso_weeks_across_year_end(self) -> None:
        # 2026-01-01 (Thu) and 2025-12-29 (Mon) are both in ISO week 2026-W01;
        # 2025-12-28 (Sun) is in 2025-W52.
        artifacts = [
            art("thu", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
            art("mon", datetime(2025, 12, 29, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2025, 12, 28, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["thu", "sun"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("mar1", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb28", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar1", "feb28"])

    def test_combined_gfs_reasons(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        artifacts = [art(f"b{i:03d}", start - timedelta(hours=6 * i)) for i in range(200)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b000"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b001"], ("hourly",))
        self.assertEqual(sum("daily" in r for r in plan.reasons.values()), 3)
        self.assertEqual(sum("weekly" in r for r in plan.reasons.values()), 2)
        self.assertEqual(sum("monthly" in r for r in plan.reasons.values()), 2)
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [
            art("new", start + timedelta(days=3)),
            art("mid", start + timedelta(days=2)),
            art("old_pinned", start, pinned=True),
        ]

    def test_zero_counts_still_keep_pinned_and_latest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["new", "old_pinned"])
        self.assertEqual(names(plan.prune), ["mid"])
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))
        self.assertEqual(plan.reasons["new"], ("latest",))

    def test_pinned_overrides_zero_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old_pinned"])

    def test_floor_larger_than_inventory_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_never_prunes_pinned_or_floor_randomised(self) -> None:
        rng = random.Random(1234)
        base = datetime(2026, 1, 1, tzinfo=UTC)
        for _ in range(50):
            artifacts = [
                art(
                    f"a{i}",
                    base + timedelta(minutes=rng.randrange(0, 60 * 24 * 120)),
                    size=rng.randrange(0, 1000),
                    pinned=rng.random() < 0.1,
                )
                for i in range(rng.randrange(0, 40))
            ]
            policy = RetentionPolicy(
                hourly=rng.randrange(0, 4),
                daily=rng.randrange(0, 4),
                weekly=rng.randrange(0, 4),
                monthly=rng.randrange(0, 4),
                keep_latest=rng.randrange(0, 4),
            )
            plan = plan_retention(artifacts, policy)
            newest = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
            protected = {a.name for a in newest[: policy.keep_latest]}
            protected |= {a.name for a in artifacts if a.pinned}
            self.assertFalse(protected & set(names(plan.prune)))
            self.assertEqual(set(names(plan.keep)) | set(names(plan.prune)), {a.name for a in artifacts})

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            art("neg", datetime(2026, 1, 1, tzinfo=UTC), size=-1)
        dup = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", dup), art("x", dup + timedelta(hours=1))], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 4, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("keep_latest", base, size=1_000),
            art("same_day_a", base - timedelta(hours=1), size=250),
            art("same_day_b", base - timedelta(hours=2), size=750, pinned=True),
            art("prev_day", base - timedelta(days=1), size=4_000),
            art("old", base - timedelta(days=5), size=123),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=1))
        self.assertEqual(names(plan.prune), ["same_day_a", "old"])
        self.assertEqual(plan.reclaimed_bytes, 373)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
