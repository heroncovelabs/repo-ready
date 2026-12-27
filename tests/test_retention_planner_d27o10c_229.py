import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_229 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=100, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


class TimezoneTests(unittest.TestCase):
    def test_aware_non_utc_timestamp_is_normalised_to_utc(self):
        plus2 = timezone(timedelta(hours=2))
        a = art("a", datetime(2024, 3, 15, 14, 0, tzinfo=plus2))
        self.assertEqual(a.created_at, datetime(2024, 3, 15, 12, 0, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 3, 15, 12, 0))

    def test_daily_bucket_uses_utc_day_not_local_day(self):
        # 23:30 UTC on Mar 15 is Mar 16 in UTC+2 but must bucket as Mar 15.
        plus2 = timezone(timedelta(hours=2))
        late = art("late", datetime(2024, 3, 15, 23, 30, tzinfo=UTC))
        early = art("early", datetime(2024, 3, 15, 1, 0, tzinfo=plus2))  # = Mar 14 23:00 UTC
        plan = plan_retention([late, early], RetentionPolicy(daily=1, latest_floor=0))
        self.assertEqual(plan.keep, ("late",))
        self.assertEqual(plan.prune, ("early",))


class BucketBoundaryTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        a = art("a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC))
        b = art("b", datetime(2024, 3, 15, 10, 59, 59, tzinfo=UTC))
        c = art("c", datetime(2024, 3, 15, 11, 0, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("c", "b"))
        self.assertEqual(plan.prune, ("a",))

    def test_hour_boundary_is_exclusive_at_next_hour(self):
        a = art("a", datetime(2024, 3, 15, 10, 59, 59, 999999, tzinfo=UTC))
        b = art("b", datetime(2024, 3, 15, 11, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("b", "a"))

    def test_hourly_limit_one_keeps_only_newest_hour(self):
        a = art("a", datetime(2024, 3, 15, 10, 0, tzinfo=UTC))
        b = art("b", datetime(2024, 3, 15, 11, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=1, latest_floor=0))
        self.assertEqual(plan.keep, ("b",))

    def test_day_boundary_at_midnight_utc(self):
        a = art("a", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 3, 15, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, latest_floor=0))
        self.assertEqual(plan.keep, ("b", "a"))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, latest_floor=0))
        self.assertEqual(plan.keep, ("b",))

    def test_weekly_uses_iso_week_across_year_boundary(self):
        # 2024-12-29 is ISO week 2024-W52 (Sunday); 2024-12-30 starts W01 of 2025.
        sun = art("sun", datetime(2024, 12, 29, 12, tzinfo=UTC))
        mon = art("mon", datetime(2024, 12, 30, 12, tzinfo=UTC))
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("mon", "sun"))
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=1, latest_floor=0))
        self.assertEqual(plan.keep, ("mon",))

    def test_monthly_boundary_between_months(self):
        jan = art("jan", datetime(2024, 1, 31, 23, 59, tzinfo=UTC))
        feb = art("feb", datetime(2024, 2, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([jan, feb], RetentionPolicy(monthly=1, latest_floor=0))
        self.assertEqual(plan.keep, ("feb",))
        plan = plan_retention([jan, feb], RetentionPolicy(monthly=2, latest_floor=0))
        self.assertEqual(plan.keep, ("feb", "jan"))

    def test_granularities_combine_as_union(self):
        # a0=Mar15, a1=Mar5, a2=Feb24, a3=Feb14, a4=Feb4, a5=Jan25 (2024 is leap-year)
        arts = [art(f"a{i}", BASE - timedelta(days=10 * i)) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, monthly=3, latest_floor=0))
        self.assertEqual(plan.keep, ("a0", "a1", "a2", "a5"))
        self.assertEqual(plan.prune, ("a3", "a4"))
        self.assertEqual(plan.reasons["a0"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["a2"], ("monthly",))


class ClassificationTests(unittest.TestCase):
    def test_zero_counts_with_floor_keep_latest_n(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=2))
        self.assertEqual(plan.keep, ("a0", "a1"))
        self.assertEqual(plan.prune, ("a2", "a3", "a4"))
        self.assertEqual(plan.reasons["a0"], ("latest",))

    def test_zero_counts_and_zero_floor_prunes_everything_unpinned(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ("a", "b"))

    def test_floor_protects_even_when_all_counts_zero(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=1))
        self.assertIn("a", plan.keep)
        self.assertNotIn("a", plan.prune)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3, latest_floor=2))
        self.assertEqual(plan, RetentionPlan(keep=(), prune=(), reclaimed_bytes=0, reasons={}))

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(latest_floor=-1)

    def test_invalid_artifact_rejected(self):
        with self.assertRaises(ValueError):
            Artifact(name="", created_at=BASE, size_bytes=1)
        with self.assertRaises(ValueError):
            Artifact(name="a", created_at=BASE, size_bytes=-1)


class PinnedTests(unittest.TestCase):
    def test_pinned_kept_with_zero_counts_and_zero_floor(self):
        arts = [
            art("old", BASE - timedelta(days=400), pinned=True),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=0))
        self.assertEqual(plan.keep, ("old",))
        self.assertEqual(plan.prune, ("new",))
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_pinned_artifact_not_counted_against_bucket_limits_in_prune(self):
        pinned = art("pin", BASE - timedelta(days=1), pinned=True)
        newer = art("newer", BASE)
        plan = plan_retention([pinned, newer], RetentionPolicy(daily=1, latest_floor=0))
        self.assertEqual(set(plan.keep), {"pin", "newer"})
        self.assertEqual(plan.prune, ())

    def test_pin_overrides_every_policy_limit(self):
        arts = [replace(art(f"a{i}", BASE - timedelta(hours=i)), pinned=True) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, latest_floor=0))
        self.assertEqual(len(plan.keep), 6)
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_pinned_reason_recorded_alongside_bucket_reason(self):
        arts = [art("a", BASE, pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_floor=1))
        self.assertEqual(plan.reasons["a"], ("pinned", "latest", "daily"))


class ReclaimTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_only_pruned(self):
        arts = [
            art("keep", BASE, size=1000),
            art("prune1", BASE - timedelta(days=1), size=250),
            art("prune2", BASE - timedelta(days=2), size=750),
            art("pinned", BASE - timedelta(days=3), size=5000, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=1))
        self.assertEqual(plan.keep, ("keep", "pinned"))
        self.assertEqual(plan.prune, ("prune1", "prune2"))
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_reclaimed_zero_when_nothing_pruned(self):
        arts = [art("a", BASE, size=10)]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_size_artifacts_contribute_nothing(self):
        arts = [art("a", BASE, size=0), art("b", BASE - timedelta(days=9), size=0)]
        plan = plan_retention(arts, RetentionPolicy(latest_floor=1))
        self.assertEqual(plan.prune, ("b",))
        self.assertEqual(plan.reclaimed_bytes, 0)


class SafetyTests(unittest.TestCase):
    def test_no_protected_artifact_in_prune_across_mixed_inputs(self):
        arts = []
        for i in range(200):
            arts.append(art(f"a{i:03d}", BASE - timedelta(hours=7 * i + 1), size=i + 1,
                            pinned=(i % 37 == 0)))
        policy = RetentionPolicy(hourly=5, daily=4, weekly=3, monthly=2, latest_floor=3)
        plan = plan_retention(arts, policy)
        protected = {a.name for a in arts if a.pinned} | {a.name for a in arts[:3]}
        self.assertFalse(protected & set(plan.prune))
        self.assertEqual(set(plan.keep) | set(plan.prune), {a.name for a in arts})
        self.assertEqual(plan.reclaimed_bytes, sum(a.size_bytes for a in arts if a.name in plan.prune))

    def test_verify_plan_rejects_pinned_in_prune(self):
        pinned = art("p", BASE, pinned=True)
        bad = RetentionPlan(keep=(), prune=("p",), reclaimed_bytes=100)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [pinned], RetentionPolicy(latest_floor=0))

    def test_verify_plan_rejects_floor_artifact_in_prune(self):
        a = art("a", BASE)
        bad = RetentionPlan(keep=(), prune=("a",), reclaimed_bytes=100)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [a], RetentionPolicy(latest_floor=1))

    def test_verify_plan_rejects_wrong_reclaimed_bytes(self):
        a = art("a", BASE, size=10)
        b = art("b", BASE - timedelta(days=5), size=10)
        bad = RetentionPlan(keep=("a",), prune=("b",), reclaimed_bytes=999)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [a, b], RetentionPolicy(latest_floor=1))

    def test_verify_plan_rejects_incomplete_partition(self):
        a = art("a", BASE)
        b = art("b", BASE - timedelta(days=5))
        bad = RetentionPlan(keep=("a",), prune=(), reclaimed_bytes=0)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [a, b], RetentionPolicy(latest_floor=1))


if __name__ == "__main__":
    unittest.main()
