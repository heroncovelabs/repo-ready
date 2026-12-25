import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_297 import (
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


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12, 0))

    def test_offsets_normalised_to_utc_before_bucketing(self) -> None:
        # 2026-01-01 23:30 at -05:00 is 2026-01-02 04:30 UTC, the same day as "b".
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("a", datetime(2026, 1, 1, 23, 30, tzinfo=minus_five)),
            art("b", datetime(2026, 1, 2, 1, 0, tzinfo=UTC)),
            art("c", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        plus_ten = timezone(timedelta(hours=10))
        artifacts = [
            art("east", datetime(2026, 3, 1, 15, 0, tzinfo=plus_ten)),  # 05:00 UTC
            art("utc", datetime(2026, 3, 1, 6, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"utc"})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-end", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h10-start", datetime(2026, 5, 1, 10, 0, 0, tzinfo=UTC)),
            art("h11-start", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-start", "h10-end"})
        self.assertEqual(names(plan.prune), {"h10-start"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"midnight"})
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "midnight"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC)),  # ISO week 1
            art("sat", datetime(2026, 1, 3, 9, 0, tzinfo=UTC)),  # ISO week 1
            art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),  # ISO week 2
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_weekly_spans_year_end(self) -> None:
        # 2024-12-30 and 2025-01-02 fall in ISO week 2025-W01.
        artifacts = [
            art("dec30", datetime(2024, 12, 30, tzinfo=UTC)),
            art("jan02", datetime(2025, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan02"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("jan01", datetime(2026, 1, 1, 0, 0, tzinfo=UTC)),
            art("feb01", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("dec15", datetime(2025, 12, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb01", "jan31"})
        self.assertEqual(names(plan.prune), {"jan01", "dec15"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        artifacts = [art(f"b{i:03d}", start - timedelta(hours=6 * i)) for i in range(200)]
        policy = RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b001"], ("hourly",))
        self.assertEqual(plan.reasons["b004"], ("daily",))  # 2026-06-29 23:00
        self.assertIn("monthly", plan.reasons["b120"])  # 2026-05-31 23:00
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_counts_are_distinct_buckets_not_artifacts(self) -> None:
        base = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
        artifacts = [art(f"x{i}", base - timedelta(minutes=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=10, keep_latest=0))
        # x0 is in the 12:00 hour; x1..x4 are in the 11:00 hour.
        self.assertEqual(names(plan.keep), {"x0", "x1"})

    def test_input_order_does_not_matter(self) -> None:
        base = datetime(2026, 7, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", base - timedelta(hours=5 * i)) for i in range(20)]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 8, 1, tzinfo=UTC)
        self.artifacts = [art(f"x{i}", base - timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"x0", "x1"})
        self.assertEqual(plan.protected, frozenset({"x0", "x1"}))
        self.assertEqual(plan.reasons["x0"], ("latest",))

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"x0"})

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("old-release", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-release"})
        self.assertEqual(plan.reasons["old-release"], ("pinned",))
        self.assertIn("old-release", plan.protected)

    def test_newest_pinned_also_fills_floor_and_tier_slot(self) -> None:
        artifacts = [
            art("pinned", datetime(2026, 8, 2, tzinfo=UTC), pinned=True),
            *self.artifacts,
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(plan.reasons["pinned"], ("pinned", "latest", "daily"))
        self.assertEqual(names(plan.keep), {"pinned"})
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)

    def test_no_protected_artifact_ever_pruned(self) -> None:
        base = datetime(2026, 8, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", base - timedelta(hours=7 * i), pinned=i % 9 == 0) for i in range(100)]
        for keep_latest in (0, 1, 5):
            plan = plan_retention(artifacts, RetentionPolicy(daily=2, weekly=1, keep_latest=keep_latest))
            self.assertFalse(plan.protected & names(plan.prune))
            self.assertTrue({a.name for a in artifacts if a.pinned} <= names(plan.keep))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("l", datetime(2026, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        base = datetime(2026, 8, 1, tzinfo=UTC)
        sizes = [1_000, 2_000, 4_000, 8_000, 16_000]
        artifacts = [art(f"x{i}", base - timedelta(days=i), size=s) for i, s in enumerate(sizes)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(plan.reclaimed_bytes, 4_000 + 8_000 + 16_000)
        self.assertEqual(plan.kept_bytes, 3_000)

    def test_pinned_bytes_are_not_reclaimed(self) -> None:
        artifacts = [
            art("big-pinned", datetime(2026, 1, 1, tzinfo=UTC), size=10**9, pinned=True),
            art("small", datetime(2026, 1, 2, tzinfo=UTC), size=5),
            art("newest", datetime(2026, 1, 3, tzinfo=UTC), size=7),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", datetime(2026, 1, 1, tzinfo=UTC), size=42)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(field_name), self.assertRaises(ValueError):
                RetentionPolicy(**{field_name: -1})

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
