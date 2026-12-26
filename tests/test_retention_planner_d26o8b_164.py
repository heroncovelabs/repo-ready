import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_164 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, 12))], RetentionPolicy())

    def test_offsets_are_normalized_to_utc(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day, so it shares a day with "b".
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("a", datetime(2026, 3, 1, 23, 30, tzinfo=minus_five)),
            art("b", datetime(2026, 3, 2, 1, 0, tzinfo=UTC)),
            art("c", datetime(2026, 3, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_ordering_uses_utc_instant(self) -> None:
        plus_ten = timezone(timedelta(hours=10))
        artifacts = [
            art("east", datetime(2026, 3, 2, 8, 0, tzinfo=plus_ten)),  # 22:00 UTC on Mar 1
            art("utc", datetime(2026, 3, 1, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"utc"})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10_59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11_00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
            art("h11_30", datetime(2026, 5, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11_30", "h10_59"})
        self.assertEqual(names(plan.prune), {"h11_00"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "midnight"})

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-05-03 is a Sunday and 2026-05-04 a Monday: different ISO weeks.
        artifacts = [
            art("sun", datetime(2026, 5, 3, 12, tzinfo=UTC)),
            art("mon", datetime(2026, 5, 4, 12, tzinfo=UTC)),
            art("tue", datetime(2026, 5, 5, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tue", "sun"})
        self.assertEqual(names(plan.prune), {"mon"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb01", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb15", datetime(2026, 2, 15, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb15", "jan31"})
        self.assertEqual(names(plan.prune), {"feb01", "dec"})

    def test_tiers_combine(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        # Daily artifacts from 2026-01-01 (d00) to 2026-02-28 (d58).
        artifacts = [art(f"d{i:02d}", start + timedelta(days=i)) for i in range(59)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, monthly=2, keep_latest=0))
        # Newest three days plus the newest artifact of February and January.
        self.assertEqual(names(plan.keep), {"d58", "d57", "d56", "d30"})
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["d30"], ("monthly",))
        self.assertEqual(len(plan.prune), 55)

    def test_keep_and_prune_are_newest_first(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual([a.name for a in plan.keep], ["a4", "a3"])
        self.assertEqual([a.name for a in plan.prune], ["a2", "a1", "a0"])


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [art(f"a{i}", start + timedelta(days=i)) for i in range(6)]

    def test_latest_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a5", "a4"})
        self.assertEqual(plan.protected, frozenset({"a5", "a4"}))
        self.assertEqual(plan.reasons["a5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a5"})

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_pinned_override_outside_tiers(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[0] = art("a0", artifacts[0].created_at, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=1))
        self.assertEqual(names(plan.keep), {"a5", "a4", "a0"})
        self.assertNotIn("a0", names(plan.prune))

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_invalid_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=True)

    def test_duplicate_name_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts + timedelta(hours=1))], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2026, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


class TestVerifyPlan(unittest.TestCase):
    def test_rejects_pinned_in_prune(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        plan = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset(), reasons={})
        with self.assertRaisesRegex(ValueError, "pinned"):
            verify_plan(plan)

    def test_rejects_protected_in_prune(self) -> None:
        latest = art("l", datetime(2026, 1, 1, tzinfo=UTC))
        plan = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"}), reasons={})
        with self.assertRaisesRegex(ValueError, "protected"):
            verify_plan(plan)

    def test_rejects_kept_and_pruned(self) -> None:
        both = art("b", datetime(2026, 1, 1, tzinfo=UTC))
        plan = RetentionPlan(keep=(both,), prune=(both,), protected=frozenset(), reasons={})
        with self.assertRaisesRegex(ValueError, "both"):
            verify_plan(plan)

    def test_generated_plans_never_prune_pinned_or_protected(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"a{i:03d}", start + timedelta(hours=7 * i), pinned=i % 17 == 0) for i in range(200)
        ]
        for counts in ((0, 0, 0, 0), (24, 7, 4, 3), (1, 1, 1, 1)):
            for floor in (0, 1, 5):
                policy = RetentionPolicy(*counts, keep_latest=floor)
                plan = plan_retention(artifacts, policy)
                verify_plan(plan)
                pruned = names(plan.prune)
                self.assertFalse(pruned & plan.protected)
                self.assertFalse(any(a.pinned for a in plan.prune))
                self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art("a0", start, size=1_000),
            art("a1", start + timedelta(days=1), size=2_500, pinned=True),
            art("a2", start + timedelta(days=2), size=4_000),
            art("a3", start + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"a0", "a2"})
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(days=i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
