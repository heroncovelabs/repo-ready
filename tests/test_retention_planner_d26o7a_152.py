import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_152 import (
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
            art("a", datetime(2026, 1, 1, 12))

    def test_offset_timestamp_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifact = art("a", datetime(2026, 1, 1, 1, 30, tzinfo=plus_two))
        self.assertEqual(artifact.created_at, datetime(2025, 12, 31, 23, 30, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_daily_buckets_use_utc_dates(self) -> None:
        # 01:30 at +02:00 is 23:30 UTC on the previous day, so these fall in
        # different UTC days even though their local dates match.
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("local-early", datetime(2026, 1, 1, 1, 30, tzinfo=plus_two)),
            art("local-late", datetime(2026, 1, 1, 3, 0, tzinfo=plus_two)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local-early", "local-late"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-00", datetime(2026, 3, 1, 10, 0, tzinfo=UTC)),
            art("h10-59", datetime(2026, 3, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11-00", datetime(2026, 3, 1, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-00", "h10-59"})
        self.assertEqual(names(plan.prune), {"h10-00"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d1-late", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2-midnight", datetime(2026, 3, 2, 0, 0, tzinfo=UTC)),
            art("d2-noon", datetime(2026, 3, 2, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d2-noon", "d1-late"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),  # Sunday, ISO week 10
            art("mon", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),  # Monday, ISO week 11
            art("tue", datetime(2026, 3, 10, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tue", "sun"})
        self.assertEqual(names(plan.prune), {"mon"})

    def test_weekly_bucket_spans_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) are both in ISO week 2026-W53.
        artifacts = [
            art("dec31", datetime(2026, 12, 31, tzinfo=UTC)),
            art("jan1", datetime(2027, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan1"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb-start", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb-mid", datetime(2026, 2, 15, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-mid", "jan-end"})
        self.assertEqual(names(plan.prune), {"feb-start", "dec"})

    def test_combined_gfs_policy(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i:03d}", start + timedelta(hours=6 * i)) for i in range(240)]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(len(plan.keep) + len(plan.prune), 240)
        newest = artifacts[-1].name
        self.assertEqual(
            plan.reasons[newest], ("hourly", "daily", "weekly", "monthly")
        )
        self.assertEqual(sum("hourly" in r for r in plan.reasons.values()), 3)
        self.assertEqual(sum("daily" in r for r in plan.reasons.values()), 7)
        self.assertEqual(sum("weekly" in r for r in plan.reasons.values()), 4)
        self.assertEqual(sum("monthly" in r for r in plan.reasons.values()), 3)
        self.assertEqual(names(plan.keep), set(plan.reasons))

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i)) for i in range(10)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), {"b9", "b8", "b7"})
        self.assertEqual(plan.protected, frozenset({"b9", "b8", "b7"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b9"})

    def test_pinned_overrides_zero_counts(self) -> None:
        self.artifacts[0] = art("b0", self.artifacts[0].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0"})
        self.assertEqual(plan.reasons["b0"], ("pinned",))

    def test_pinned_kept_outside_retention_window(self) -> None:
        self.artifacts[2] = art("b2", self.artifacts[2].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=2, keep_latest=1))
        self.assertEqual(names(plan.keep), {"b9", "b8", "b2"})
        self.assertNotIn("b2", names(plan.prune))

    def test_floor_larger_than_inventory(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=50))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(self.artifacts + [self.artifacts[0]], RetentionPolicy())

    def test_verify_rejects_pruned_pinned(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_rejects_pruned_protected(self) -> None:
        latest = art("l", datetime(2026, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"}))
        with self.assertRaises(ValueError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art("old", start, size=1_000),
            art("older-pinned", start - timedelta(days=1), size=5_000, pinned=True),
            art("oldest", start - timedelta(days=2), size=250),
            art("new", start + timedelta(days=1), size=7),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"old", "oldest"})
        self.assertEqual(plan.reclaimed_bytes, 1_250)

    def test_zero_size_artifacts(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"z{i}", start + timedelta(hours=i), size=0) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(len(plan.prune), 2)
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("neg", datetime(2026, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
