import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_070 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *ts: int, size: int = 100, pinned: bool = False, tz=UTC) -> Artifact:
    return Artifact(name, datetime(*ts, tzinfo=tz), size, pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_normalizes_offset_to_utc(self) -> None:
        artifact = art("a", 2026, 1, 2, 3, 0, tz=timezone(timedelta(hours=5)))
        self.assertEqual(artifact.created_at, datetime(2026, 1, 1, 22, 0, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_daily_buckets_use_utc_day(self) -> None:
        plus5 = timezone(timedelta(hours=5))
        # Both are 2 January locally but fall on 1 January and 2 January in UTC.
        early = art("early", 2026, 1, 2, 3, 0, tz=plus5)
        late = art("late", 2026, 1, 2, 6, 0, tz=plus5)
        plan = plan_retention([early, late], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "early"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10a", 2026, 3, 1, 10, 0),
            art("h10b", 2026, 3, 1, 10, 59),
            art("h11", 2026, 3, 1, 11, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [art("before", 2026, 3, 1, 23, 59, 59), art("after", 2026, 3, 2, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sat", 2026, 3, 7, 12),
            art("sun", 2026, 3, 8, 12),
            art("mon", 2026, 3, 9, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_weekly_spans_year_end(self) -> None:
        # 2026-01-01 belongs to ISO week 1 of 2026, together with 2025-12-29.
        artifacts = [art("dec29", 2025, 12, 29), art("jan01", 2026, 1, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan01"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan", 2026, 1, 31, 23, 59),
            art("feb", 2026, 2, 1, 0, 0),
            art("feb2", 2026, 2, 15),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb2"])
        self.assertEqual(names(plan.prune), ["feb", "jan"])

    def test_counts_limit_buckets_and_combine(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        # One artifact per day from 1 January to 28 February 2026.
        artifacts = [
            Artifact(f"d{i:02d}", start + timedelta(days=i), 10) for i in range(59)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, monthly=2, keep_latest=0))
        # Newest three days, plus the newest artifact of February (already kept) and January.
        self.assertEqual(names(plan.keep), ["d58", "d57", "d56", "d30"])
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["d30"], ("monthly",))
        self.assertEqual(len(plan.prune), 55)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, i + 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [
            art("old-release", 2025, 6, 1, pinned=True),
            art("new", 2026, 1, 2),
            art("mid", 2026, 1, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-release"])
        self.assertEqual(plan.reasons["old-release"], ("pinned",))
        self.assertEqual(names(plan.prune), ["new", "mid"])

    def test_pinned_kept_when_outside_buckets(self) -> None:
        artifacts = [
            art("p", 2026, 1, 1, 0, pinned=True),
            art("q", 2026, 1, 1, 1),
            art("r", 2026, 1, 1, 2),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(names(plan.keep), ["r", "p"])
        self.assertEqual(names(plan.prune), ["q"])

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        newest = art("n", 2026, 1, 2)
        with self.assertRaisesRegex(ValueError, "p"):
            verify_plan(RetentionPlan(keep=(newest,), prune=(pinned,)), RetentionPolicy())

    def test_verify_plan_rejects_pruned_latest(self) -> None:
        older = art("o", 2026, 1, 1)
        newest = art("n", 2026, 1, 2)
        with self.assertRaisesRegex(ValueError, "n"):
            verify_plan(RetentionPlan(keep=(older,), prune=(newest,)), RetentionPolicy())

    def test_plan_never_prunes_protected(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=7 * i), 1, pinned=i % 13 == 0)
            for i in range(200)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=2, keep_latest=3))
        pruned = set(names(plan.prune))
        self.assertFalse(any(a.pinned for a in plan.prune))
        self.assertTrue({"b199", "b198", "b197"}.isdisjoint(pruned))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("a", 2026, 1, 1, size=1_000),
            art("b", 2026, 1, 2, size=2_500, pinned=True),
            art("c", 2026, 1, 3, size=4_000),
            art("d", 2026, 1, 4, size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("a", 2026, 1, 1, size=50)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan_retention([], RetentionPolicy()).reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            art("a", 2026, 1, 1, size=-1)

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
