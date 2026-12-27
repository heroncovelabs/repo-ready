import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_191 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *parts: int, size: int = 100, pinned: bool = False, tz=UTC) -> Artifact:
    return Artifact(name, datetime(*parts, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_offsets_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on Jan 1, the same UTC day as "late".
        early = art("shifted", 2026, 1, 2, 1, 30, tz=plus_two)
        late = art("late", 2026, 1, 1, 23, 45)
        older = art("older", 2025, 12, 31, 12, 0)
        plan = plan_retention([early, late, older], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "older"})
        self.assertEqual(names(plan.prune), {"shifted"})

    def test_order_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        newest = art("newest", 2026, 3, 1, 20, 0, tz=minus_five)  # 01:00 UTC Mar 2
        other = art("other", 2026, 3, 2, 0, 30)
        plan = plan_retention([other, newest], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"newest"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            art("h10_59", 2026, 5, 1, 10, 59, 59),
            art("h11_00", 2026, 5, 1, 11, 0, 0),
            art("h11_30", 2026, 5, 1, 11, 30),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11_30", "h10_59"})
        self.assertEqual(plan.reasons["h11_30"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        items = [
            art("d1_end", 2026, 5, 1, 23, 59, 59),
            art("d2_start", 2026, 5, 2, 0, 0, 0),
            art("d2_noon", 2026, 5, 2, 12, 0),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d2_noon", "d1_end"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        items = [
            art("sun", 2026, 5, 3, 23, 0),  # Sunday, ISO week 18
            art("mon", 2026, 5, 4, 1, 0),  # Monday, ISO week 19
            art("tue", 2026, 5, 5, 1, 0),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tue", "sun"})

    def test_monthly_boundary(self) -> None:
        items = [
            art("jan_end", 2026, 1, 31, 23, 59),
            art("feb_start", 2026, 2, 1, 0, 0),
            art("feb_mid", 2026, 2, 15, 0, 0),
            art("dec", 2025, 12, 10, 0, 0),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb_mid", "jan_end"})
        self.assertEqual(names(plan.prune), {"feb_start", "dec"})

    def test_combined_gfs_counts(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        items = [Artifact(f"b{i}", start - timedelta(hours=6 * i), 10) for i in range(200)]
        policy = RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(items, policy)
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b1"], ("hourly",))
        self.assertEqual(plan.reasons["b4"], ("daily",))
        self.assertIn("monthly", plan.reasons["b120"])  # 2026-05-31 23:00
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertTrue(names(plan.keep).isdisjoint(names(plan.prune)))

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", 2026, 1, 1), art("x", 2026, 1, 2)], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_pinned_kept_when_all_counts_zero(self) -> None:
        items = [
            art("new", 2026, 4, 3),
            art("mid", 2026, 4, 2),
            art("old_pinned", 2020, 1, 1, pinned=True),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old_pinned"})
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))

    def test_pinned_overrides_bucket_loser(self) -> None:
        items = [
            art("winner", 2026, 4, 2, 18),
            art("loser_pinned", 2026, 4, 2, 6, pinned=True),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"winner", "loser_pinned"})
        self.assertEqual(plan.prune, ())

    def test_latest_floor_when_counts_zero(self) -> None:
        items = [art(f"a{i}", 2026, 4, i) for i in range(1, 6)]
        plan = plan_retention(items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a5", "a4"})
        self.assertEqual(plan.protected, frozenset({"a5", "a4"}))
        self.assertEqual(plan.reasons["a5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention([art("a", 2026, 1, 1), art("b", 2026, 1, 2)], RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b"})

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_no_pinned_or_protected_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        items = [
            Artifact(f"x{i}", start + timedelta(hours=5 * i), i, pinned=i % 7 == 0)
            for i in range(150)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, keep_latest=1),
        ):
            plan = plan_retention(items, policy)
            pruned = names(plan.prune)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertTrue(plan.protected.isdisjoint(pruned))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        bad = RetentionPlan(keep=(), prune=(art("p", 2026, 1, 1, pinned=True),))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        item = art("floor", 2026, 1, 1)
        bad = RetentionPlan(keep=(), prune=(item,), protected=frozenset({"floor"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        items = [
            art("keep_new", 2026, 7, 3, size=1000),
            art("drop_a", 2026, 7, 2, size=250),
            art("drop_b", 2026, 7, 1, size=750),
            art("pinned", 2026, 6, 1, size=5000, pinned=True),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop_a", "drop_b"})
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.retained_bytes, 6000)

    def test_pinning_reduces_reclaimed_bytes(self) -> None:
        items = [art("new", 2026, 7, 3, size=10), art("old", 2026, 7, 1, size=90)]
        before = plan_retention(items, RetentionPolicy())
        after = plan_retention([items[0], replace(items[1], pinned=True)], RetentionPolicy())
        self.assertEqual(before.reclaimed_bytes, 90)
        self.assertEqual(after.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
