import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_090 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_rejects_duplicate_names(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc_buckets(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        est = timezone(timedelta(hours=-5))
        late_local = art("late", datetime(2026, 3, 1, 23, 30, tzinfo=est))
        early_utc = art("early", datetime(2026, 3, 2, 1, 0, tzinfo=UTC))
        plan = plan_retention([late_local, early_utc], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_ordering_uses_absolute_time(self) -> None:
        plus9 = timezone(timedelta(hours=9))
        a = art("a", datetime(2026, 3, 2, 8, 0, tzinfo=plus9))  # 23:00 UTC on 1 March
        b = art("b", datetime(2026, 3, 1, 22, 0, tzinfo=UTC))
        plan = plan_retention([b, a], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["a"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 5, 1, 10, tzinfo=UTC)
        artifacts = [
            art("10:00", base),
            art("10:59", base + timedelta(minutes=59, seconds=59)),
            art("11:00", base + timedelta(hours=1)),
            art("12:15", base + timedelta(hours=2, minutes=15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["12:15", "11:00"])
        self.assertEqual(names(plan.prune), ["10:59", "10:00"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "before"])

    def test_weekly_uses_iso_weeks(self) -> None:
        artifacts = [
            art("sunday", datetime(2026, 5, 3, 12, tzinfo=UTC)),
            art("monday", datetime(2026, 5, 4, 0, tzinfo=UTC)),
            art("tuesday", datetime(2026, 5, 5, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tuesday", "sunday"])
        self.assertEqual(names(plan.prune), ["monday"])

    def test_monthly_boundary_and_limit(self) -> None:
        artifacts = [
            art("jan", datetime(2026, 1, 31, 23, tzinfo=UTC)),
            art("feb-1", datetime(2026, 2, 1, 0, tzinfo=UTC)),
            art("feb-28", datetime(2026, 2, 28, 0, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb-28"])
        self.assertEqual(names(plan.prune), ["feb-1", "jan"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        base = datetime(2026, 6, 30, 12, tzinfo=UTC)
        artifacts = [art(f"d{i}", base - timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # Daily: 30, 29, 28 June. Weekly: ISO week of 30 June (Tue) and the prior
        # week's Sunday 28 June. Monthly: 30 June and 31 May.
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2", "d30"])
        self.assertEqual(plan.reasons["d0"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d2"], ("daily", "weekly"))
        self.assertEqual(plan.reasons["d30"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", base + timedelta(days=i)) for i in range(5)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.reasons["b4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b4"])

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [*self.artifacts[1:], replace(self.artifacts[0], pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertNotIn("b0", names(plan.prune))

    def test_pinned_and_latest_combine(self) -> None:
        artifacts = [*self.artifacts[1:], replace(self.artifacts[0], pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(names(plan.keep), ["b4", "b0"])
        self.assertEqual(plan.reasons["b4"], ("latest", "daily"))

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset(), reasons={})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_rejects_pruned_protected_artifact(self) -> None:
        latest = art("l", datetime(2026, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"}), reasons={})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_generated_plans_never_prune_protected(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", base + timedelta(hours=7 * i), pinned=i % 9 == 0) for i in range(200)]
        for latest in range(4):
            plan = plan_retention(artifacts, RetentionPolicy(hourly=1, weekly=1, keep_latest=latest))
            verify_plan(plan)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art("new", base + timedelta(days=3), size=1_000),
            art("mid", base + timedelta(days=2), size=250),
            art("pin", base + timedelta(days=1), size=4_000, pinned=True),
            art("old", base, size=75),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 325)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        plan = plan_retention([art("only", ts, size=500)], RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
