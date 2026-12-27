import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_102 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestPeriods(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
        artifacts = [
            art("a", base),
            art("b", base + timedelta(minutes=30)),
            art("c", base + timedelta(hours=1)),
            art("d", base + timedelta(hours=1, minutes=45)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d", "b"])
        self.assertEqual(names(plan.prune), ["c", "a"])

    def test_daily_count_limits_buckets(self) -> None:
        artifacts = [art(f"d{i}", datetime(2024, 5, i, 12, tzinfo=UTC)) for i in range(1, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d5", "d4", "d3"])
        self.assertEqual(names(plan.prune), ["d2", "d1"])

    def test_periods_combine_and_record_reasons(self) -> None:
        artifacts = [
            art("jan", datetime(2024, 1, 15, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 15, tzinfo=UTC)),
            art("mar1", datetime(2024, 3, 1, tzinfo=UTC)),
            art("mar20", datetime(2024, 3, 20, tzinfo=UTC)),
        ]
        policy = RetentionPolicy(daily=1, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), ["mar20", "mar1", "feb"])
        self.assertEqual(names(plan.prune), ["jan"])
        self.assertEqual(plan.reasons["mar20"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["mar1"], ("weekly",))
        self.assertEqual(plan.reasons["feb"], ("monthly",))


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [
            art("late", datetime(2024, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2024, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])

    def test_iso_week_starts_on_monday(self) -> None:
        artifacts = [
            art("sun", datetime(2024, 5, 5, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 5, 6, 1, 0, tzinfo=UTC)),
            art("tue", datetime(2024, 5, 7, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue", "sun"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_iso_week_spans_new_year(self) -> None:
        artifacts = [
            art("dec30", datetime(2024, 12, 30, tzinfo=UTC)),
            art("jan2", datetime(2025, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan2"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("apr30", datetime(2024, 4, 30, 23, 59, tzinfo=UTC)),
            art("may1", datetime(2024, 5, 1, 0, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["may1", "apr30"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            # 2024-05-02 02:00 +05:00 is 2024-05-01 21:00 UTC.
            art("local", datetime(2024, 5, 2, 2, 0, tzinfo=plus_five)),
            art("utc", datetime(2024, 5, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc"])
        self.assertEqual(names(plan.prune), ["local"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2024, 5, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2024, 5, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", base + timedelta(days=i)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b4"])

    def test_pinned_override_with_zero_counts(self) -> None:
        self.artifacts[0] = art("b0", self.artifacts[0].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertNotIn("b0", names(plan.prune))

    def test_pinned_artifact_also_fills_its_bucket(self) -> None:
        self.artifacts[4] = art("b4", self.artifacts[4].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b4", "b3"])

    def test_verify_plan_rejects_protected_prune(self) -> None:
        pinned = art("p", datetime(2024, 5, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        plain = art("x", datetime(2024, 5, 1, tzinfo=UTC))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(plain,), protected=frozenset({"x"})))

    def test_no_protected_artifact_pruned(self) -> None:
        self.artifacts[1] = art("b1", self.artifacts[1].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)
            self.assertNotIn(artifact.name, plan.protected)


class TestBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        base = datetime(2024, 5, 1, tzinfo=UTC)
        artifacts = [
            art("a", base, size=1_000),
            art("b", base + timedelta(days=1), size=2_500, pinned=True),
            art("c", base + timedelta(days=2), size=4_000),
            art("d", base + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)
        self.assertEqual(plan.retained_bytes, 10_500)

    def test_nothing_to_reclaim(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2024, 5, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 5, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
