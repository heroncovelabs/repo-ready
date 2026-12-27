import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_152 import (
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
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12, 0))

    def test_offset_timestamp_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifact = art("a", datetime(2026, 1, 1, 1, 30, tzinfo=plus_two))
        self.assertEqual(artifact.created_at, datetime(2025, 12, 31, 23, 30, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_daily_buckets_use_utc_day_not_local_day(self) -> None:
        # Both are 2026-01-02 locally (+05:00) but fall on different UTC days.
        local = timezone(timedelta(hours=5))
        early = art("early", datetime(2026, 1, 2, 1, 0, tzinfo=local))  # 2026-01-01 20:00Z
        late = art("late", datetime(2026, 1, 2, 9, 0, tzinfo=local))  # 2026-01-02 04:00Z
        plan = plan_retention([early, late], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"early", "late"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        a = art("a", datetime(2026, 3, 1, 9, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2026, 3, 1, 10, 0, 0, tzinfo=UTC))
        c = art("c", datetime(2026, 3, 1, 10, 30, 0, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_daily_boundary_at_midnight(self) -> None:
        a = art("a", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2026, 3, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})

    def test_weekly_boundary_sunday_to_monday(self) -> None:
        sunday = art("sun", datetime(2026, 3, 1, 23, 0, tzinfo=UTC))
        monday = art("mon", datetime(2026, 3, 2, 1, 0, tzinfo=UTC))
        tuesday = art("tue", datetime(2026, 3, 3, 1, 0, tzinfo=UTC))
        plan = plan_retention([sunday, monday, tuesday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "tue"})

    def test_weekly_uses_iso_week_across_year_end(self) -> None:
        # 2025-12-29 (Mon) and 2026-01-01 (Thu) share ISO week 2026-W01.
        a = art("a", datetime(2025, 12, 29, 8, 0, tzinfo=UTC))
        b = art("b", datetime(2026, 1, 1, 8, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b"})

    def test_monthly_boundary(self) -> None:
        jan = art("jan", datetime(2026, 1, 31, 23, 59, tzinfo=UTC))
        feb1 = art("feb1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC))
        feb2 = art("feb2", datetime(2026, 2, 15, 0, 0, tzinfo=UTC))
        plan = plan_retention([jan, feb1, feb2], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan", "feb2"})

    def test_count_limits_number_of_buckets(self) -> None:
        start = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [art(f"d{i}", start + timedelta(days=i)) for i in range(10)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d9", "d8", "d7"})
        self.assertEqual(len(plan.prune), 7)


class TestGfsCombination(unittest.TestCase):
    def test_tiers_combine_and_record_reasons(self) -> None:
        now = datetime(2026, 6, 30, 12, 0, tzinfo=UTC)
        artifacts = [art(f"h{i}", now - timedelta(hours=6 * i)) for i in range(400)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=1)
        plan = plan_retention(artifacts, policy)

        self.assertIn("latest", plan.reasons["h0"])
        self.assertEqual(set(plan.reasons["h0"]), {"latest", "hourly", "daily", "weekly", "monthly"})
        self.assertEqual(plan.reasons["h1"], ("hourly",))
        monthly = {name for name, why in plan.reasons.items() if "monthly" in why}
        self.assertEqual(len(monthly), 3)
        self.assertEqual(len(plan.keep) + len(plan.prune), 400)
        self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_input_order_does_not_matter(self) -> None:
        now = datetime(2026, 6, 30, tzinfo=UTC)
        artifacts = [art(f"a{i}", now - timedelta(hours=5 * i)) for i in range(50)]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("release", datetime(2025, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_overrides_bucket_pruning(self) -> None:
        # b0 and the pinned artifact share a day bucket; the newer one wins the bucket.
        pinned = art("pin", datetime(2026, 1, 1, 6, 0, tzinfo=UTC), pinned=True)
        plan = plan_retention(self.artifacts + [pinned], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b5", "pin"})

    def test_latest_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b5"})

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("pin", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        artifact = self.artifacts[0]
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(artifact,), protected=frozenset({artifact.name})))

    def test_verify_plan_rejects_overlap(self) -> None:
        artifact = self.artifacts[0]
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(artifact,), prune=(artifact,)))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]
        artifacts.append(art("pin", start - timedelta(days=30), size=5000, pinned=True))
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=1))
        # b5 (60) and b4 (50) kept, pinned kept; b0..b3 pruned = 10+20+30+40.
        self.assertEqual(names(plan.prune), {"b0", "b1", "b2", "b3"})
        self.assertEqual(plan.reclaimed_bytes, 100)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        plan = plan_retention([art("a", ts, size=999)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
