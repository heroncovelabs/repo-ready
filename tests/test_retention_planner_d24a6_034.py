import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_034 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    _verify,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", datetime(2026, 1, 1, 10, 5, tzinfo=UTC)),
            art("b", datetime(2026, 1, 1, 10, 50, tzinfo=UTC)),
            art("c", datetime(2026, 1, 1, 11, 10, tzinfo=UTC)),
            art("d", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d", "c"})
        self.assertEqual(names(plan.prune), {"a", "b"})
        self.assertEqual(plan.reasons["c"], ("hourly",))

    def test_tiers_combine(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(90)]
        policy = RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        kept = names(plan.keep)
        for i in range(83, 90):
            self.assertIn(f"d{i:03d}", kept)
        monthly = {n for n, why in plan.reasons.items() if "monthly" in why}
        # Newest of March (day 89 = Mar 31), February (day 58) and January (day 30).
        self.assertEqual(monthly, {"d089", "d058", "d030"})
        weekly = {n for n, why in plan.reasons.items() if "weekly" in why}
        self.assertEqual(len(weekly), 4)
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)
        self.assertFalse(kept & names(plan.prune))

    def test_input_order_does_not_matter(self) -> None:
        start = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", start + timedelta(hours=7 * i)) for i in range(20)]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(reversed(artifacts), policy)
        self.assertEqual(forward, backward)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("late", datetime(2026, 5, 2, 1, 30, tzinfo=plus_two)),
            art("evening", datetime(2026, 5, 1, 20, 0, tzinfo=UTC)),
            art("prev", datetime(2026, 4, 30, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "prev"})
        self.assertEqual(names(plan.prune), {"evening"})

    def test_ordering_uses_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("wall_later", datetime(2026, 5, 1, 12, 0, tzinfo=UTC)),
            art("instant_later", datetime(2026, 5, 1, 8, 0, tzinfo=minus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"instant_later"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2026, 1, 1))], RetentionPolicy())


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            art("before", datetime(2026, 1, 1, 9, 59, 59, 999999, tzinfo=UTC)),
            art("on", datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "on"})

    def test_iso_week_boundary(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday of week 2.
        artifacts = [
            art("sun", datetime(2026, 1, 4, 23, 59, tzinfo=UTC)),
            art("sat", datetime(2026, 1, 3, 12, 0, tzinfo=UTC)),
            art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_iso_week_spans_year_end(self) -> None:
        # 2025-12-29 (Mon) through 2026-01-04 (Sun) are all ISO week 2026-W01.
        artifacts = [
            art("dec", datetime(2025, 12, 29, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan_end", datetime(2026, 1, 31, 23, 59, 59, tzinfo=UTC)),
            art("feb_start", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan_mid", datetime(2026, 1, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb_start", "jan_end"})

    def test_count_limits_buckets_with_artifacts(self) -> None:
        # Gaps are skipped: buckets are counted only when they hold artifacts.
        artifacts = [
            art("d1", datetime(2026, 1, 1, tzinfo=UTC)),
            art("d5", datetime(2026, 1, 5, tzinfo=UTC)),
            art("d9", datetime(2026, 1, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d9", "d5"})


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_floor_keeps_one(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b5"})

    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [*self.artifacts, art("old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertNotIn("old", names(plan.prune))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("newer", datetime(2026, 1, 1, 10, 50, tzinfo=UTC)),
            art("older", datetime(2026, 1, 1, 10, 10, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newer", "older"})
        self.assertEqual(plan.prune, ())

    def test_pinned_and_latest_never_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"p{i}", start + timedelta(hours=5 * i), pinned=i % 7 == 0) for i in range(200)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=4, daily=3, weekly=2, monthly=1, keep_latest=5),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = names(plan.prune)
            self.assertFalse(any(a.pinned for a in plan.prune))
            newest = sorted(artifacts, key=lambda a: a.created_at)[-policy.keep_latest :]
            if policy.keep_latest:
                self.assertFalse(names(tuple(newest)) & pruned)

    def test_verify_rejects_protected_in_prune(self) -> None:
        pinned = art("pin", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        floor = art("floor", datetime(2026, 1, 2, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            _verify(RetentionPlan(keep=(), prune=(pinned,)), set())
        with self.assertRaises(RetentionSafetyError):
            _verify(RetentionPlan(keep=(), prune=(floor,)), {"floor"})


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]
        artifacts.append(art("pin", start - timedelta(days=1), size=5000, pinned=True))
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        # b0..b3 pruned: 10 + 20 + 30 + 40; pinned and floor bytes are not reclaimed.
        self.assertEqual(plan.reclaimed_bytes, 100)
        total = sum(a.size_bytes for a in artifacts)
        self.assertEqual(plan.reclaimed_bytes + sum(a.size_bytes for a in plan.keep), total)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", start + timedelta(days=i), size=1 << 20) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=True)

    def test_invalid_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2026, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy())

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts + timedelta(hours=1))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
