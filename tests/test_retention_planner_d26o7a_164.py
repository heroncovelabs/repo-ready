import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_164 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    _verify,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestGfsCounts(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-a", datetime(2026, 5, 1, 10, 5, tzinfo=UTC)),
            art("h10-b", datetime(2026, 5, 1, 10, 50, tzinfo=UTC)),
            art("h11-a", datetime(2026, 5, 1, 11, 15, tzinfo=UTC)),
            art("h12-a", datetime(2026, 5, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h12-a", "h11-a"})
        self.assertEqual(names(plan.prune), {"h10-a", "h10-b"})

    def test_daily_weekly_monthly_combine(self) -> None:
        start = datetime(2026, 1, 1, 12, tzinfo=UTC)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(120)]
        plan = plan_retention(
            artifacts, RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=0)
        )
        # Newest is 2026-04-30 (Thursday).
        reasons = plan.reasons
        daily = {n for n, why in reasons.items() if "daily" in why}
        weekly = {n for n, why in reasons.items() if "weekly" in why}
        monthly = {n for n, why in reasons.items() if "monthly" in why}
        self.assertEqual(daily, {f"d{i:03d}" for i in range(113, 120)})
        # Newest of each of the last four ISO weeks: Thu Apr 30, then Sundays.
        self.assertEqual(weekly, {"d119", "d115", "d108", "d101"})
        # Last day of each of the last three months: Apr 30, Mar 31, Feb 28.
        self.assertEqual(monthly, {"d119", "d089", "d058"})
        self.assertEqual(len(plan.keep), len(daily | weekly | monthly))
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)

    def test_counts_larger_than_history_keep_everything(self) -> None:
        start = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=30, keep_latest=0))
        self.assertEqual(plan.prune, ())
        self.assertEqual(len(plan.keep), 5)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [
            art("before", datetime(2026, 6, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 6, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_hour_boundary(self) -> None:
        artifacts = [
            art("end", datetime(2026, 6, 1, 9, 59, 59, 999999, tzinfo=UTC)),
            art("start", datetime(2026, 6, 1, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"end", "start"})

    def test_iso_week_starts_monday(self) -> None:
        artifacts = [
            art("sunday", datetime(2026, 6, 7, 23, 0, tzinfo=UTC)),
            art("monday", datetime(2026, 6, 8, 1, 0, tzinfo=UTC)),
            art("tuesday", datetime(2026, 6, 9, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tuesday"})
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tuesday", "sunday"})

    def test_iso_week_spans_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            art("dec31", datetime(2026, 12, 31, 12, tzinfo=UTC)),
            art("jan01", datetime(2027, 1, 1, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan01"})
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan01", "dec31"})


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-06-02 01:00+02:00 is 2026-06-01 23:00 UTC.
            art("local-next-day", datetime(2026, 6, 2, 1, 0, tzinfo=plus_two)),
            art("utc-same-day", datetime(2026, 6, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local-next-day"})
        self.assertEqual(names(plan.prune), {"utc-same-day"})

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("wall-earlier", datetime(2026, 6, 1, 10, 0, tzinfo=minus_five)),
            art("wall-later", datetime(2026, 6, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"wall-earlier"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 6, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 2, 1, tzinfo=UTC)
        self.artifacts = [
            art(f"b{i}", start + timedelta(hours=i), size=10 * (i + 1), pinned=(i == 0))
            for i in range(6)
        ]

    def test_zero_counts_still_keep_pinned_and_latest(self) -> None:
        policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, keep_latest=2)
        plan = plan_retention(self.artifacts, policy)
        self.assertEqual(names(plan.keep), {"b0", "b5", "b4"})
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertEqual(plan.reasons["b5"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b0", "b4", "b5"}))

    def test_pinned_overrides_zero_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0"})
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_pinned_kept_outside_gfs_window(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0", "b5"})
        self.assertEqual(plan.reasons["b5"], ("hourly",))

    def test_verify_rejects_plan_deleting_protected(self) -> None:
        pinned = self.artifacts[0]
        bad = RetentionPlan(keep=(), prune=(pinned,))
        with self.assertRaises(RetentionSafetyError):
            _verify(bad)
        floor = self.artifacts[5]
        bad = RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"b5"}))
        with self.assertRaises(RetentionSafetyError):
            _verify(bad)

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", when), art("x", when)], RetentionPolicy())


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 2, 1, tzinfo=UTC)
        artifacts = [
            art(f"b{i}", start + timedelta(hours=i), size=10 * (i + 1), pinned=(i == 0))
            for i in range(6)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        # Pruned: b1..b3 with sizes 20 + 30 + 40.
        self.assertEqual(plan.reclaimed_bytes, 90)
        self.assertEqual(plan.kept_bytes, 10 + 50 + 60)
        self.assertEqual(plan.reclaimed_bytes + plan.kept_bytes, 210)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        when = datetime(2026, 2, 1, tzinfo=UTC)
        plan = plan_retention([art("only", when, size=500)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.kept_bytes, 500)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_negative_size_rejected(self) -> None:
        when = datetime(2026, 2, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("neg", when, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
