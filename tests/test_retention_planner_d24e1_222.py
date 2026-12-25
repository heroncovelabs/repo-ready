import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_222 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: list[Artifact]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12, 0))

    def test_offset_timestamps_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30+02:00 is 23:30 UTC on the previous day.
        early = art("early", datetime(2026, 3, 2, 1, 30, tzinfo=plus_two))
        late = art("late", datetime(2026, 3, 1, 22, 0, tzinfo=UTC))
        newest = art("newest", datetime(2026, 3, 2, 10, 0, tzinfo=UTC))
        plan = plan_retention([early, late, newest], RetentionPolicy(daily=2, keep_latest=0))
        # Mar 2 -> newest, Mar 1 -> early (23:30 UTC is newer than 22:00 UTC).
        self.assertEqual(names(plan.keep), ["newest", "early"])
        self.assertEqual(names(plan.prune), ["late"])

    def test_same_instant_in_different_zones_orders_consistently(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        a = art("a", datetime(2026, 5, 1, 7, 0, tzinfo=minus_five))
        b = art("b", datetime(2026, 5, 1, 12, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        before = art("before", datetime(2026, 1, 1, 9, 59, 59, tzinfo=UTC))
        after = art("after", datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC))
        same_hour = art("same", datetime(2026, 1, 1, 10, 30, tzinfo=UTC))
        plan = plan_retention([before, after, same_hour], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["same", "before"])
        self.assertEqual(names(plan.prune), ["after"])

    def test_daily_boundary_at_midnight(self) -> None:
        last = art("last", datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC))
        first = art("first", datetime(2026, 1, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([last, first], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["first"])
        plan = plan_retention([last, first], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["first", "last"])

    def test_weekly_uses_iso_weeks(self) -> None:
        sunday = art("sunday", datetime(2026, 1, 4, 12, 0, tzinfo=UTC))  # ISO week 1
        monday = art("monday", datetime(2026, 1, 5, 0, 0, tzinfo=UTC))  # ISO week 2
        tuesday = art("tuesday", datetime(2026, 1, 6, 0, 0, tzinfo=UTC))
        plan = plan_retention([sunday, monday, tuesday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tuesday", "sunday"])
        self.assertEqual(names(plan.prune), ["monday"])

    def test_monthly_boundary(self) -> None:
        jan = art("jan", datetime(2026, 1, 31, 23, 59, tzinfo=UTC))
        feb = art("feb", datetime(2026, 2, 1, 0, 0, tzinfo=UTC))
        feb_late = art("feb-late", datetime(2026, 2, 20, tzinfo=UTC))
        plan = plan_retention([jan, feb, feb_late], RetentionPolicy(monthly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-late", "jan"])
        self.assertEqual(names(plan.prune), ["feb"])

    def test_combined_tiers_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        # Every 6 hours for 100 days: January through April 2026.
        artifacts = [art(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(400)]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(len(plan.keep) + len(plan.prune), 400)
        newest = plan.keep[0]
        self.assertEqual(newest.name, "b399")
        self.assertEqual(plan.reasons["b399"], ["latest", "hourly", "daily", "weekly", "monthly"])
        counts = {tier: sum(tier in why for why in plan.reasons.values()) for tier in ("hourly", "daily", "weekly", "monthly")}
        self.assertEqual(counts, {"hourly": 3, "daily": 7, "weekly": 4, "monthly": 3})

    def test_result_independent_of_input_order(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", start + timedelta(hours=5 * i)) for i in range(30)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=1, keep_latest=0)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(names(forward.keep), names(backward.keep))
        self.assertEqual(names(forward.prune), names(backward.prune))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 2, 1, tzinfo=UTC)
        self.artifacts = [art(f"a{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons, {"a4": ["latest"], "a3": ["latest"]})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a4"])

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("release", datetime(2025, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ["pinned"])
        self.assertNotIn("release", names(plan.prune))

    def test_pinned_kept_when_outside_every_bucket(self) -> None:
        old = art("old", datetime(2020, 7, 4, tzinfo=UTC), pinned=True)
        plan = plan_retention(self.artifacts + [old], RetentionPolicy(daily=1, monthly=1, keep_latest=1))
        self.assertIn("old", names(plan.keep))
        self.assertTrue(all(not a.pinned for a in plan.prune))

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=[], prune=[pinned]))

    def test_verify_rejects_pruned_protected_artifact(self) -> None:
        artifact = art("floor", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=[], prune=[artifact], protected=frozenset({"floor"})))

    def test_verify_rejects_artifact_in_both_sets(self) -> None:
        artifact = art("both", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=[artifact], prune=[artifact]))

    def test_invalid_policy_and_duplicates_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([self.artifacts[0], self.artifacts[0]], RetentionPolicy())


class TestBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        start = datetime(2026, 2, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]
        artifacts.append(art("pinned", start - timedelta(days=30), size=1000, pinned=True))
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=1))
        # Kept: a4 (50), a3 (40), pinned (1000); pruned: a2, a1, a0.
        self.assertEqual(names(plan.prune), ["a2", "a1", "a0"])
        self.assertEqual(plan.reclaimed_bytes, 30 + 20 + 10)
        self.assertEqual(plan.kept_bytes, 50 + 40 + 1000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifact = art("only", datetime(2026, 1, 1, tzinfo=UTC), size=512)
        plan = plan_retention([artifact], RetentionPolicy())
        self.assertEqual(plan.prune, [])
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", datetime(2026, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
