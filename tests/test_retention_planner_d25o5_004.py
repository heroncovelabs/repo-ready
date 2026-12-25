import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_004 import (
    REASON_DAILY,
    REASON_HOURLY,
    REASON_LATEST,
    REASON_MONTHLY,
    REASON_PINNED,
    REASON_WEEKLY,
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when), art("a", when + timedelta(hours=1))], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_offsets_normalized_to_utc_buckets(self) -> None:
        # 2026-03-02 01:30+05:00 is 2026-03-01 20:30 UTC, the same UTC day as "b".
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("a", datetime(2026, 3, 2, 1, 30, tzinfo=plus_five)),
            art("b", datetime(2026, 3, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("utc", datetime(2026, 5, 1, 10, 0, tzinfo=UTC)),
            art("pst", datetime(2026, 5, 1, 3, 0, tzinfo=minus_eight)),  # 11:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["pst"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", datetime(2026, 1, 1, 10, 0, tzinfo=UTC)),
            art("h10b", datetime(2026, 1, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11", datetime(2026, 1, 1, 11, 0, tzinfo=UTC)),
            art("h09", datetime(2026, 1, 1, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a", "h09"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 1, 2, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(plan.reasons["before"], (REASON_DAILY,))

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-01-04 is a Sunday; 2026-01-05 is the following Monday.
        artifacts = [
            art("sat", datetime(2026, 1, 3, 12, tzinfo=UTC)),
            art("sun", datetime(2026, 1, 4, 23, 59, tzinfo=UTC)),
            art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_weekly_spans_year_end(self) -> None:
        # 2025-12-29 (Mon) through 2026-01-04 (Sun) form ISO week 2026-W01.
        artifacts = [
            art("dec30", datetime(2025, 12, 30, tzinfo=UTC)),
            art("jan02", datetime(2026, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan02"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb01", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan15", datetime(2026, 1, 15, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 31, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb01", "jan31"])
        self.assertEqual(names(plan.prune), ["jan15", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        artifacts = [art(f"d{i}", start - timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(
            plan.reasons["d0"],
            (REASON_HOURLY, REASON_DAILY, REASON_WEEKLY, REASON_MONTHLY),
        )
        # 2026-06-30 is a Tuesday, so the previous ISO week ends on Sunday 06-28 (d2).
        self.assertEqual(plan.reasons["d2"], (REASON_DAILY, REASON_WEEKLY))
        self.assertEqual(plan.reasons["d30"], (REASON_MONTHLY,))
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2", "d30"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        start = datetime(2026, 1, 10, tzinfo=UTC)
        artifacts = [art(f"a{i}", start - timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a0", "a1"])
        self.assertEqual(plan.reasons["a1"], (REASON_LATEST,))

    def test_default_policy_keeps_newest(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        plan = plan_retention([art("old", when), art("new", when + timedelta(days=1))], RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_kept_with_zero_counts(self) -> None:
        start = datetime(2026, 1, 10, tzinfo=UTC)
        artifacts = [art(f"a{i}", start - timedelta(days=i), pinned=(i == 3)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["a3"])
        self.assertEqual(plan.reasons["a3"], (REASON_PINNED,))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("newest", datetime(2026, 1, 1, 18, tzinfo=UTC)),
            art("pinned", datetime(2026, 1, 1, 9, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newest", "pinned"])
        self.assertEqual(plan.prune, ())
        self.assertTrue(plan.is_protected(artifacts[1]))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 12, 1, tzinfo=UTC)
        artifacts = [
            art(f"a{i}", start - timedelta(hours=7 * i), pinned=(i % 9 == 0)) for i in range(200)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=5),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=3),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & {a.name for a in artifacts if a.pinned})
            self.assertFalse(pruned & set(names(plan.keep[: policy.keep_latest])))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        bad = art("bad", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(bad,)))

    def test_verify_plan_rejects_pruned_latest(self) -> None:
        bad = art("bad", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(bad,), reasons={"bad": (REASON_LATEST,)}))


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 1, 10, tzinfo=UTC)
        artifacts = [
            art("a0", start, size=1_000),
            art("a1", start - timedelta(days=1), size=2_000),
            art("a2", start - timedelta(days=2), size=4_000, pinned=True),
            art("a3", start - timedelta(days=3), size=8_000),
            art("a4", start - timedelta(days=4), size=16_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["a1", "a3", "a4"])
        self.assertEqual(plan.reclaimed_bytes, 26_000)
        self.assertEqual(plan.retained_bytes, 5_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        start = datetime(2026, 1, 10, tzinfo=UTC)
        artifacts = [art(f"a{i}", start - timedelta(days=i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 30)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
