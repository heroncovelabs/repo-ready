import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_028 import (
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

    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30+02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("late-utc", datetime(2026, 3, 11, 1, 30, tzinfo=plus_two)),
            art("early-utc", datetime(2026, 3, 10, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late-utc"})
        self.assertEqual(names(plan.prune), {"early-utc"})

    def test_newest_is_determined_in_utc(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("a", datetime(2026, 3, 10, 12, 0, tzinfo=UTC)),
            art("b", datetime(2026, 3, 10, 8, 0, tzinfo=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"b"})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h10-00", datetime(2026, 5, 1, 10, 0, 0, tzinfo=UTC)),
            art("h11-00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-00", "h10-59"})
        self.assertEqual(plan.reasons["h10-59"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
            art("morning", datetime(2026, 5, 1, 6, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after", "before"})
        self.assertEqual(names(plan.prune), {"morning"})

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 the following Monday.
        artifacts = [
            art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC)),
            art("thu", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"thu"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan-end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("jan-start", datetime(2026, 1, 1, 0, 0, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb", "jan-end"})
        self.assertEqual(names(plan.prune), {"jan-start", "dec"})

    def test_tiers_combine(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        artifacts = [art(f"b{i:03d}", start - timedelta(hours=6 * i)) for i in range(200)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=0)
        )
        self.assertEqual(plan.reasons["b000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b001"], ("hourly",))
        self.assertIn("daily", plan.reasons["b004"])
        self.assertIn("monthly", plan.reasons["b120"])  # last build of May
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertEqual(names(plan.keep) & names(plan.prune), set())

    def test_tier_count_limits_buckets(self) -> None:
        artifacts = [art(f"d{i}", datetime(2026, 7, 10 - i, tzinfo=UTC)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d0", "d1", "d2"})


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 8, 1, tzinfo=UTC)
        self.artifacts = [
            art(f"a{i}", base - timedelta(days=i), size=10 * (i + 1), pinned=(i == 4))
            for i in range(6)
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a0", "a1", "a4"})
        self.assertEqual(plan.reasons["a4"], ("pinned",))
        self.assertEqual(plan.reasons["a0"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"a0", "a1", "a4"}))

    def test_pinned_overrides_zero_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"a4"})
        self.assertNotIn("a4", names(plan.prune))

    def test_pinned_kept_beyond_tier_window(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a0", "a4"})
        self.assertEqual(plan.reasons["a4"], ("pinned",))

    def test_never_prunes_protected(self) -> None:
        for latest in range(8):
            plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=latest))
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)
            self.assertEqual(len(plan.keep), min(latest, 6) + (0 if latest > 4 else 1))

    def test_verify_plan_rejects_protected_prune(self) -> None:
        pinned = self.artifacts[4]
        bad = RetentionPlan(
            keep=(), prune=(pinned,), reasons={}, protected=frozenset(), reclaimed_bytes=0
        )
        with self.assertRaises(RuntimeError):
            verify_plan(bad)
        floor = self.artifacts[0]
        bad = RetentionPlan(
            keep=(), prune=(floor,), reasons={}, protected=frozenset({"a0"}), reclaimed_bytes=0
        )
        with self.assertRaises(RuntimeError):
            verify_plan(bad)


class TestReclaim(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        base = datetime(2026, 9, 1, tzinfo=UTC)
        artifacts = [
            art("keep-new", base, size=1_000),
            art("old-1", base - timedelta(days=1), size=2_048),
            art("old-2", base - timedelta(days=2), size=4_096),
            art("pinned-old", base - timedelta(days=3), size=8_192, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"old-1", "old-2"})
        self.assertEqual(plan.reclaimed_bytes, 2_048 + 4_096)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        base = datetime(2026, 9, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", base - timedelta(hours=i), size=50) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_rejects_bad_input(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts)], RetentionPolicy(daily=-1))
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
