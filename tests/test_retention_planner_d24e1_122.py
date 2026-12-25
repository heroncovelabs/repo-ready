import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_122 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestPolicy(unittest.TestCase):
    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_rejects_non_integer_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(weekly=1.5)  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 3, 1, 10, 5),
            art("b", 2026, 3, 1, 10, 45),
            art("c", 2026, 3, 1, 11, 0),
            art("d", 2026, 3, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "b"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_daily_weekly_monthly_tiers_combine(self) -> None:
        start = datetime(2026, 1, 1, 12, tzinfo=UTC)
        artifacts = [Artifact(f"d{i:03d}", start + timedelta(days=i), 10) for i in range(90)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0))
        kept = names(plan.keep)
        # Newest is 2026-03-31 (Tuesday); daily keeps 31, 30, 29 March.
        self.assertTrue({"d089", "d088", "d087"} <= kept)
        # Weekly: current ISO week newest is d089, previous week newest is Sunday 29 March (d087).
        self.assertEqual(plan.reasons["d087"], ("daily", "weekly"))
        # Monthly: newest of March (d089), February (28 Feb = d058), January (31 Jan = d030).
        self.assertEqual(plan.reasons["d058"], ("monthly",))
        self.assertEqual(plan.reasons["d030"], ("monthly",))
        self.assertEqual(kept, {"d089", "d088", "d087", "d058", "d030"})
        self.assertEqual(len(plan.prune), 85)

    def test_tier_counts_distinct_buckets_not_artifacts(self) -> None:
        artifacts = [
            art("old", 2026, 1, 10),
            art("new1", 2026, 3, 5),
            art("new2", 2026, 3, 20),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"new2", "old"})

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", 2026, 1, 1), art("x", 2026, 1, 2)], RetentionPolicy())

    def test_order_independent(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, 1 + i) for i in range(10)]
        policy = RetentionPolicy(daily=2, weekly=2)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [art("before", 2026, 5, 1, 23, 59, 59), art("after", 2026, 5, 2, 0, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_same_day_collapses(self) -> None:
        artifacts = [art("early", 2026, 5, 2, 0, 0, 0), art("late", 2026, 5, 2, 23, 59, 59)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late"})

    def test_hour_boundary(self) -> None:
        artifacts = [art("a", 2026, 5, 2, 10, 59, 59), art("b", 2026, 5, 2, 11, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        # 2026-05-03 is a Sunday; 2026-05-04 is the Monday starting the next ISO week.
        artifacts = [
            art("mon_prev", 2026, 4, 27, 8),
            art("sun", 2026, 5, 3, 23, 30),
            art("mon", 2026, 5, 4, 0, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})

    def test_iso_week_spanning_new_year(self) -> None:
        # 2026-12-28 (Mon) and 2027-01-03 (Sun) share ISO week 2026-W53.
        artifacts = [art("dec", 2026, 12, 28), art("jan", 2027, 1, 3)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})

    def test_month_boundary(self) -> None:
        artifacts = [art("feb", 2026, 2, 28, 23, 59), art("mar", 2026, 3, 1, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb", "mar"})


class TestTimezones(unittest.TestCase):
    def test_offsets_normalised_to_utc_buckets(self) -> None:
        plus5 = timezone(timedelta(hours=5))
        # 01:00+05:00 on 1 January is 20:00 UTC on 31 December.
        shifted = art("shifted", 2026, 1, 1, 1, tz=plus5)
        december = art("december", 2025, 12, 31, 10)
        january = art("january", 2026, 1, 1, 6)
        plan = plan_retention([shifted, december, january], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"january", "shifted"})

    def test_equivalent_instants_order_by_utc(self) -> None:
        minus8 = timezone(timedelta(hours=-8))
        local = art("local", 2026, 6, 1, 20, tz=minus8)  # 2026-06-02T04:00Z
        utc = art("utc", 2026, 6, 2, 3)
        plan = plan_retention([local, utc], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"local"})

    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("naive", datetime(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_policy_keeps_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, 1 + i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_floor_keeps_newest(self) -> None:
        artifacts = [art("old", 2026, 1, 1), art("new", 2026, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_pinned_kept_with_zero_policy(self) -> None:
        artifacts = [
            art("pinned_old", 2025, 1, 1, pinned=True),
            art("mid", 2026, 1, 1),
            art("new", 2026, 2, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"pinned_old"})
        self.assertEqual(plan.reasons["pinned_old"], ("pinned",))

    def test_pinned_overrides_tier_pruning(self) -> None:
        artifacts = [
            art("pinned", 2026, 3, 1, 9, pinned=True),
            art("newer_same_day", 2026, 3, 1, 18),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"pinned", "newer_same_day"})
        self.assertEqual(plan.prune, ())

    def test_protected_never_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"a{i:02d}", start + timedelta(hours=7 * i), 5, pinned=i % 9 == 0) for i in range(60)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, weekly=1, keep_latest=3))
        pruned = names(plan.prune)
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(a.pinned for a in plan.prune))
        self.assertTrue({"a59", "a58", "a57"} <= plan.protected)

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("latest", 2026, 1, 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 4, 3, size=1_000),
            art("drop1", 2026, 4, 2, size=250),
            art("drop2", 2026, 4, 1, size=750),
            art("pinned", 2026, 3, 1, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("a", 2026, 4, 1, size=500), art("b", 2026, 4, 2, size=500)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("bad", 2026, 1, 1, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
