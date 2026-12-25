import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_008 import (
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


def names(items: tuple[Artifact, ...]) -> list[str]:
    return [item.name for item in items]


class TestArtifactValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 12), 1)

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), -1)

    def test_rejects_negative_policy_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_rejects_duplicate_names(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        late = art("late", datetime(2026, 3, 11, 1, 30, tzinfo=plus_two))
        early = art("early", datetime(2026, 3, 10, 22, 0, tzinfo=UTC))
        plan = plan_retention([late, early], RetentionPolicy(daily=2, keep_latest=0))
        # Both fall on 2026-03-10 UTC, so only the newest is kept for one daily bucket.
        self.assertEqual(names(plan.keep), ["late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        a = art("a", datetime(2026, 3, 10, 20, 0, tzinfo=minus_five))  # 01:00 UTC on 11th
        b = art("b", datetime(2026, 3, 11, 0, 30, tzinfo=UTC))
        plan = plan_retention([b, a], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["a"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        base = datetime(2026, 5, 1, 9, 0, tzinfo=UTC)
        artifacts = [
            art("h9-start", base),
            art("h9-end", base + timedelta(minutes=59, seconds=59)),
            art("h10-start", base + timedelta(hours=1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h10-start", "h9-end"])
        self.assertEqual(names(plan.prune), ["h9-start"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
            art("older", datetime(2026, 5, 1, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight"])
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "before"])

    def test_weekly_boundary_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday (ISO week 2).
        artifacts = [
            art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),
            art("thu", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["thu"])

    def test_weekly_bucket_spans_year_end(self) -> None:
        # 2025-12-29 (Mon) through 2026-01-04 (Sun) are all ISO week 2026-W01.
        artifacts = [
            art("dec29", datetime(2025, 12, 29, tzinfo=UTC)),
            art("jan2", datetime(2026, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan2"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan15", datetime(2026, 1, 15, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])
        self.assertEqual(names(plan.prune), ["jan15", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        # Tuesday 2026-06-02 23:00 UTC, then every 6 hours back in time.
        start = datetime(2026, 6, 2, 23, 0, tzinfo=UTC)
        artifacts = [art(f"b{i}", start - timedelta(hours=6 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b1"], ("hourly",))
        self.assertEqual(plan.reasons["b4"], ("daily",))  # 2026-06-01 23:00
        # Sunday 2026-05-31 23:00: newest of its day, ISO week and month.
        self.assertEqual(plan.reasons["b8"], ("daily", "weekly", "monthly"))
        self.assertEqual(names(plan.keep), ["b0", "b1", "b4", "b8"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(set(names(plan.keep)) & set(names(plan.prune)))


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 4, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start - timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b0", "b1"])
        self.assertEqual(plan.protected, frozenset({"b0", "b1"}))
        self.assertEqual(plan.reasons["b0"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b0"])

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = self.artifacts[:4] + [art("old-pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pin"])
        self.assertEqual(plan.reasons["old-pin"], ("pinned",))
        self.assertIn("old-pin", plan.protected)

    def test_pinned_kept_even_when_bucket_taken_by_newer(self) -> None:
        ts = datetime(2026, 4, 1, 12, tzinfo=UTC)
        artifacts = [art("new", ts), art("pin", ts - timedelta(minutes=5), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "pin"])
        self.assertEqual(plan.prune, ())

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("pin", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", datetime(2026, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_plans_never_prune_protected(self) -> None:
        artifacts = [*self.artifacts, art("pin", datetime(2025, 1, 1, tzinfo=UTC), pinned=True)]
        for keep_latest in range(4):
            plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=keep_latest))
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertNotIn("pin", pruned)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 4, 1, tzinfo=UTC)
        artifacts = [
            art("b0", start, size=1_000),
            art("b1", start - timedelta(days=1), size=2_000),
            art("b2", start - timedelta(days=2), size=3_000, pinned=True),
            art("b3", start - timedelta(days=3), size=4_000),
            art("b4", start - timedelta(days=4), size=5_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["b1", "b3", "b4"])
        self.assertEqual(plan.reclaimed_bytes, 11_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        start = datetime(2026, 4, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", start - timedelta(days=i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=7))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
