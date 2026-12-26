import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_116 import (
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
            art("a", datetime(2026, 1, 1, 12, 0))

    def test_offset_timestamps_bucketed_in_utc(self) -> None:
        # 23:30 at -02:00 is 01:30 UTC on the next day, so it shares a day with "b".
        minus_two = timezone(timedelta(hours=-2))
        artifacts = [
            art("a", datetime(2026, 3, 1, 23, 30, tzinfo=minus_two)),
            art("b", datetime(2026, 3, 2, 0, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("late-wall", datetime(2026, 3, 1, 14, 0, tzinfo=plus_five)),  # 09:00 UTC
            art("early-wall", datetime(2026, 3, 1, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"early-wall"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-start", datetime(2026, 5, 1, 10, 0, 0, tzinfo=UTC)),
            art("h10-end", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11-start", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-start", "h10-end"})
        self.assertEqual(names(plan.prune), {"h10-start"})

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("d1-last", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("d1-first", datetime(2026, 5, 1, 0, 0, 1, tzinfo=UTC)),
            art("d2-first", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d2-first", "d1-last"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-05-03 is a Sunday, 2026-05-04 a Monday.
        artifacts = [
            art("sun", datetime(2026, 5, 3, 23, 0, tzinfo=UTC)),
            art("sat", datetime(2026, 5, 2, 12, 0, tzinfo=UTC)),
            art("mon", datetime(2026, 5, 4, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_weekly_spans_year_boundary(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) are both in ISO week 2026-W53.
        artifacts = [
            art("dec31", datetime(2026, 12, 31, 12, 0, tzinfo=UTC)),
            art("jan01", datetime(2027, 1, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan01"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("apr-end", datetime(2026, 4, 30, 23, 59, tzinfo=UTC)),
            art("apr-mid", datetime(2026, 4, 15, tzinfo=UTC)),
            art("may-start", datetime(2026, 5, 1, 0, 0, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"may-start", "apr-end"})
        self.assertEqual(names(plan.prune), {"apr-mid", "mar"})

    def test_periods_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 5, 10, 12, 0, tzinfo=UTC)
        artifacts = [art(f"b{i}", start - timedelta(hours=6 * i)) for i in range(12)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, keep_latest=0))
        # Hourly keeps b0, b1; daily keeps newest per day: b0 (05-10), b3 (05-09), b7 (05-08).
        self.assertEqual(names(plan.keep), {"b0", "b1", "b3", "b7"})
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily"))
        self.assertEqual(plan.reasons["b7"], ("daily",))
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start - timedelta(days=i), pinned=(i == 7)) for i in range(10)]

    def test_pinned_kept_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b7"})
        self.assertEqual(plan.reasons["b7"], ("pinned",))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0", "b1", "b7"})

    def test_safety_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), {"b0", "b1", "b2", "b7"})
        self.assertEqual(plan.protected, frozenset({"b0", "b1", "b2", "b7"}))

    def test_default_policy_keeps_latest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertIn("b0", names(plan.keep))

    def test_floor_larger_than_input_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=50))
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_ever_pruned(self) -> None:
        for keep_latest in range(4):
            for daily in range(4):
                plan = plan_retention(self.artifacts, RetentionPolicy(daily=daily, keep_latest=keep_latest))
                self.assertFalse(names(plan.prune) & plan.protected)
                self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = self.artifacts[7]
        tampered = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset(), reasons={})
        with self.assertRaises(ValueError):
            verify_plan(tampered)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = self.artifacts[0]
        tampered = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"b0"}), reasons={})
        with self.assertRaises(ValueError):
            verify_plan(tampered)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_prune_set(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [
            art("new", start, size=1_000),
            art("mid", start - timedelta(days=1), size=2_500),
            art("old", start - timedelta(days=2), size=4_000),
            art("pin", start - timedelta(days=3), size=8_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("only", datetime(2026, 6, 1, tzinfo=UTC), size=123)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
