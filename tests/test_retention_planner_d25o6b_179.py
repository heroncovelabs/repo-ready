import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_179 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-a", datetime(2026, 5, 1, 10, 5, tzinfo=UTC)),
            art("h10-b", datetime(2026, 5, 1, 10, 55, tzinfo=UTC)),
            art("h11-a", datetime(2026, 5, 1, 11, 0, tzinfo=UTC)),
            art("h09-a", datetime(2026, 5, 1, 9, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-a", "h10-b"})
        self.assertEqual(names(plan.prune), {"h10-a", "h09-a"})

    def test_daily_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("late", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "early"})
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"early"})

    def test_weekly_boundary_follows_iso_weeks(self) -> None:
        # 2026-05-03 is a Sunday, 2026-05-04 a Monday: different ISO weeks.
        artifacts = [
            art("mon", datetime(2026, 5, 4, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2026, 5, 3, 23, 0, tzinfo=UTC)),
            art("thu", datetime(2026, 4, 30, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(plan.reasons["sun"], ("weekly",))

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("may1", datetime(2026, 5, 1, 0, 0, tzinfo=UTC)),
            art("apr30", datetime(2026, 4, 30, 23, 59, tzinfo=UTC)),
            art("apr01", datetime(2026, 4, 1, 0, 0, tzinfo=UTC)),
            art("mar15", datetime(2026, 3, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"may1", "apr30"})
        self.assertEqual(names(plan.prune), {"apr01", "mar15"})

    def test_periods_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"d{i:02d}", start + timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # Newest is 2026-03-01 (Sunday): days 03-01, 02-28, 02-27; weeks of
        # 03-01 and 02-22; months March and February.
        self.assertEqual(names(plan.keep), {"d59", "d58", "d57", "d52"})
        self.assertEqual(plan.reasons["d59"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus2 = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local", datetime(2026, 5, 2, 1, 30, tzinfo=plus2)),
            art("utc", datetime(2026, 5, 1, 22, 0, tzinfo=UTC)),
            art("next", datetime(2026, 5, 2, 0, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"next", "local"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_ordering_uses_absolute_time(self) -> None:
        minus5 = timezone(timedelta(hours=-5))
        artifacts = [
            art("ny", datetime(2026, 5, 1, 8, 0, tzinfo=minus5)),  # 13:00 UTC
            art("utc", datetime(2026, 5, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"ny"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 5, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 5, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(hours=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b4", "b3"})
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [*self.artifacts, art("old-release", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-release"})
        self.assertIn("old-release", plan.protected)
        self.assertEqual(plan.reasons["old-release"], ("pinned",))

    def test_pinned_never_pruned_with_floor(self) -> None:
        pinned = art("pinned", datetime(2026, 4, 1, tzinfo=UTC), pinned=True)
        plan = plan_retention([*self.artifacts, pinned], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"b4", "pinned"})
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(plan.reclaimed_bytes, 10 + 20 + 30)

    def test_reclaimed_bytes_exclude_pinned(self) -> None:
        artifacts = [*self.artifacts, art("big", datetime(2026, 1, 1, tzinfo=UTC), size=10**9, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 10 + 20 + 30 + 40 + 50)

    def test_nothing_to_reclaim(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan_retention([], RetentionPolicy()).reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", datetime(2026, 5, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = self.artifacts[-1]
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({latest.name}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(field=field_name), self.assertRaises(ValueError):
                RetentionPolicy(**{field_name: -1})

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 5, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when), art("a", when)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 5, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
