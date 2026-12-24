import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_134 import (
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


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 12, 24, 10, 0))

    def test_offsets_normalised_to_utc_before_bucketing(self) -> None:
        # 23:30 at -05:00 is 04:30 UTC on the next day, sharing a day with "b".
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("a", datetime(2026, 12, 24, 23, 30, tzinfo=minus_five)),
            art("b", datetime(2026, 12, 25, 6, 0, tzinfo=UTC)),
            art("c", datetime(2026, 12, 24, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b", "c"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_ordering_uses_utc_instant(self) -> None:
        tokyo = timezone(timedelta(hours=9))
        artifacts = [
            art("tokyo", datetime(2026, 12, 25, 8, 0, tzinfo=tokyo)),  # 23:00 UTC on the 24th
            art("utc", datetime(2026, 12, 24, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["tokyo"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", datetime(2026, 12, 24, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2026, 12, 24, 10, 59, 59, tzinfo=UTC)),
            art("h11", datetime(2026, 12, 24, 11, 0, tzinfo=UTC)),
            art("h09", datetime(2026, 12, 24, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a", "h09"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 12, 24, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 12, 25, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("mon", datetime(2026, 12, 28, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2026, 12, 27, 23, 59, tzinfo=UTC)),
            art("thu", datetime(2026, 12, 24, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["thu"])

    def test_monthly_boundary_across_year(self) -> None:
        artifacts = [
            art("jan", datetime(2027, 1, 1, 0, 0, tzinfo=UTC)),
            art("dec-late", datetime(2026, 12, 31, 23, 59, tzinfo=UTC)),
            art("dec-early", datetime(2026, 12, 1, 0, 0, tzinfo=UTC)),
            art("nov", datetime(2026, 11, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan", "dec-late"])
        self.assertEqual(names(plan.prune), ["dec-early", "nov"])

    def test_periods_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
        artifacts = [art(f"d{i}", start - timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["d0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d2"], ("daily",))
        # Thursday 24th: previous ISO week's newest artifact is Sunday the 20th.
        self.assertEqual(plan.reasons["d4"], ("weekly",))
        # Newest artifacts in November and October.
        self.assertEqual(plan.reasons["d24"], ("monthly",))
        self.assertEqual(plan.reasons["d54"], ("monthly",))
        self.assertEqual(len(plan.keep), 6)
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 12, 24, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
        self.artifacts = [
            art(f"b{i}", start - timedelta(hours=i), pinned=(i == 7)) for i in range(10)
        ]

    def test_zero_counts_keep_latest_floor_and_pins(self) -> None:
        policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, keep_latest=2)
        plan = plan_retention(self.artifacts, policy)
        self.assertEqual(names(plan.keep), ["b0", "b1", "b7"])
        self.assertEqual(plan.reasons["b0"], ("latest",))
        self.assertEqual(plan.reasons["b7"], ("pinned",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b0", "b7"])

    def test_pinned_overrides_bucket_pruning(self) -> None:
        ts = datetime(2026, 12, 24, 10, 0, tzinfo=UTC)
        artifacts = [
            art("newer", ts + timedelta(minutes=30)),
            art("older-pinned", ts, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "older-pinned"])
        self.assertEqual(plan.prune, ())

    def test_never_prunes_protected(self) -> None:
        for latest in range(4):
            plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=latest))
            pruned = set(names(plan.prune))
            self.assertNotIn("b7", pruned)
            self.assertFalse(pruned & {f"b{i}" for i in range(latest)})

    def test_verify_rejects_plan_pruning_protected(self) -> None:
        pinned = self.artifacts[7]
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={})
        with self.assertRaises(RetentionSafetyError):
            _verify(bad, protected={pinned.name})


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        start = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
        artifacts = [
            art("keep", start, size=1_000),
            art("pin", start - timedelta(days=1), size=5_000, pinned=True),
            art("drop1", start - timedelta(days=2), size=250),
            art("drop2", start - timedelta(days=3), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        ts = datetime(2026, 12, 24, tzinfo=UTC)
        plan = plan_retention([art("only", ts, size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 12, 24, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
