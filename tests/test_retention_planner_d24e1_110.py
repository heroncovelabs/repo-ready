import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_110 import (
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
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 2026-01-02 01:30 at +05:00 is 2026-01-01 20:30 UTC: same UTC day as "b".
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("a", datetime(2026, 1, 2, 1, 30, tzinfo=plus_five)),
            art("b", datetime(2026, 1, 1, 10, 0, tzinfo=UTC)),
            art("c", datetime(2025, 12, 31, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        later = art("later", datetime(2026, 3, 1, 1, 0, tzinfo=minus_eight))  # 09:00 UTC
        earlier = art("earlier", datetime(2026, 3, 1, 8, 0, tzinfo=UTC))
        plan = plan_retention([earlier, later], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["later"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11-00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
            art("h11-30", datetime(2026, 5, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-30", "h10-59"])
        self.assertEqual(names(plan.prune), ["h11-00"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 5, 3, 23, 0, tzinfo=UTC)),  # ISO week 18
            art("mon", datetime(2026, 5, 4, 0, 0, tzinfo=UTC)),  # ISO week 19
            art("tue", datetime(2026, 5, 5, 12, 0, tzinfo=UTC)),  # ISO week 19
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue", "sun"])
        self.assertEqual(names(plan.prune), ["mon"])
        self.assertEqual(plan.reasons["sun"], ("weekly",))

    def test_monthly_boundary_across_year(self) -> None:
        artifacts = [
            art("dec", datetime(2025, 12, 31, 23, 59, tzinfo=UTC)),
            art("jan-1", datetime(2026, 1, 1, 0, 0, tzinfo=UTC)),
            art("jan-2", datetime(2026, 1, 15, 0, 0, tzinfo=UTC)),
            art("nov", datetime(2025, 11, 30, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan-2", "dec"])
        self.assertEqual(names(plan.prune), ["jan-1", "nov"])

    def test_periods_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        artifacts = [art(f"a{i}", start - timedelta(hours=6 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["a0"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a1"], ("hourly",))
        self.assertEqual(plan.reasons["a4"], ("daily",))  # 2026-06-29 23:00
        self.assertEqual(plan.reasons["a8"], ("daily", "weekly"))  # Sunday 2026-06-28 23:00
        self.assertEqual(names(plan.keep), ["a0", "a1", "a4", "a8"])
        self.assertEqual(len(plan.prune), 36)


class TestPinnedAndSafetyFloor(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", base + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]
        self.artifacts[0] = art("b0", base, size=10, pinned=True)

    def test_zero_counts_still_keep_pinned_and_latest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4", "b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertEqual(plan.reasons["b5"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b0", "b4", "b5"}))

    def test_pinned_overrides_period_pruning(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b5", "b0"])
        self.assertNotIn("b0", names(plan.prune))

    def test_no_pinned_or_protected_artifact_is_pruned(self) -> None:
        for keep_latest in range(8):
            plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=keep_latest))
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(len(plan.keep), min(6, keep_latest + 1))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = self.artifacts[0]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        latest = self.artifacts[5]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"b5"})))

    def test_invalid_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            art("x", datetime(2026, 1, 1, tzinfo=UTC), size=-1)
        dup = art("b1", datetime(2026, 2, 1, tzinfo=UTC))
        with self.assertRaises(ValueError):
            plan_retention([*self.artifacts, dup], RetentionPolicy())


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        base = datetime(2026, 4, 1, 12, tzinfo=UTC)
        artifacts = [
            art("new", base, size=1_000),
            art("mid", base - timedelta(days=1), size=2_500),
            art("old", base - timedelta(days=2), size=4_000, pinned=True),
            art("older", base - timedelta(days=3), size=7_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "older"])
        self.assertEqual(plan.reclaimed_bytes, 9_500)
        self.assertEqual(plan.retained_bytes, 5_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        base = datetime(2026, 4, 1, tzinfo=UTC)
        artifacts = [art(f"d{i}", base - timedelta(days=i), size=50) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
