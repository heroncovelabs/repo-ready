import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_214 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, timestamp=ts, size_bytes=size, pinned=pinned)


class TimezoneTests(unittest.TestCase):
    def test_aware_non_utc_timestamp_normalised_to_utc(self):
        plus2 = timezone(timedelta(hours=2))
        a = art("a", datetime(2024, 3, 15, 14, 0, tzinfo=plus2))
        self.assertEqual(a.timestamp, datetime(2024, 3, 15, 12, 0, tzinfo=UTC))
        self.assertEqual(a.timestamp.utcoffset(), timedelta(0))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 3, 15, 12, 0))

    def test_hour_buckets_use_utc_not_local_time(self):
        # 23:30 UTC and 00:30 UTC next day fall in different UTC days.
        # c is 03:00 on 2024-03-16 at +05:00, i.e. 22:00 UTC on 2024-03-15,
        # so it shares a UTC day with a (no local-date bucketing).
        plus5 = timezone(timedelta(hours=5))
        a = art("a", datetime(2024, 3, 15, 23, 30, tzinfo=UTC))
        b = art("b", datetime(2024, 3, 16, 0, 30, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2))
        self.assertEqual(set(plan.keep), {"a", "b"})
        c = art("c", datetime(2024, 3, 16, 3, 0, tzinfo=plus5))  # 2024-03-15 22:00 UTC
        plan = plan_retention([a, c], RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("a",))  # c is same UTC day as a but older


class BucketTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("h10a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 15, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(set(plan.keep), {"h11", "h10b"})
        self.assertEqual(plan.prune, ("h10a",))

    def test_daily_boundary_midnight_utc(self):
        arts = [
            art("d15", datetime(2024, 3, 15, 23, 59, 59, tzinfo=UTC)),
            art("d16", datetime(2024, 3, 16, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(set(plan.keep), {"d15", "d16"})
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("d16",))

    def test_weekly_iso_week_boundary(self):
        # 2024-03-10 is a Sunday (ISO week 10), 2024-03-11 is Monday (week 11).
        arts = [
            art("sun", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 11, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(set(plan.keep), {"sun", "mon"})
        plan = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(plan.keep, ("mon",))

    def test_monthly_boundary_and_year_rollover(self):
        arts = [
            art("dec", datetime(2023, 12, 31, 23, 0, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(set(plan.keep), {"dec", "jan"})
        plan = plan_retention(arts, RetentionPolicy(monthly=1))
        self.assertEqual(plan.keep, ("jan",))

    def test_counts_are_distinct_buckets_not_artifacts(self):
        arts = [art(f"x{i}", BASE - timedelta(minutes=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1))
        self.assertEqual(plan.keep, ("x0",))
        self.assertEqual(len(plan.prune), 4)

    def test_reasons_recorded(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(daily=2, monthly=1))
        self.assertEqual(plan.reasons["a"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["b"], ("daily",))


class PinAndFloorTests(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("old_pin", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=400)),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertIn("old_pin", plan.keep)
        self.assertNotIn("old_pin", plan.prune)
        self.assertEqual(plan.reasons["old_pin"], ("pinned",))

    def test_pinned_does_not_count_toward_bucket_limit(self):
        arts = [
            art("pin", BASE - timedelta(hours=5), pinned=True),
            art("a", BASE - timedelta(hours=1)),
            art("b", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1))
        self.assertEqual(set(plan.keep), {"pin", "b"})

    def test_latest_floor_with_zero_counts(self):
        arts = [art(f"x{i}", BASE - timedelta(days=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(set(plan.keep), {"x0", "x1"})
        self.assertEqual(plan.reasons["x0"], ("latest",))

    def test_latest_floor_is_by_timestamp_not_input_order(self):
        arts = [art("old", BASE - timedelta(days=9)), art("new", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.keep, ("new",))
        self.assertEqual(plan.prune, ("old",))

    def test_floor_larger_than_population(self):
        arts = [art("a", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.keep, ("a",))
        self.assertEqual(plan.prune, ())

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(hourly=3, min_latest=2))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_counts_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=-1)

    def test_verify_plan_flags_pinned_deletion(self):
        arts = [art("p", BASE, pinned=True), art("q", BASE - timedelta(days=1))]
        bad = RetentionPlan(keep=("q",), prune=("p",), reclaimed_bytes=100)
        problems = verify_plan(bad, arts)
        self.assertTrue(any("pinned artifact marked for deletion" in p for p in problems))


class ByteReclamationTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("keep", BASE, size=1000),
            art("gone1", BASE - timedelta(days=10), size=250),
            art("gone2", BASE - timedelta(days=20), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("keep",))
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_pinned_bytes_not_reclaimed(self):
        arts = [
            art("pin", BASE - timedelta(days=30), size=5000, pinned=True),
            art("old", BASE - timedelta(days=31), size=300),
            art("new", BASE, size=10),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 300)

    def test_reclaimed_zero_when_nothing_pruned(self):
        arts = [art("a", BASE, size=42)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("a", BASE, size=-1)

    def test_no_pinned_or_protected_marked_for_deletion(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i), size=i + 1, pinned=(i % 3 == 0))
                for i in range(30)]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, min_latest=3)
        plan = plan_retention(arts, policy)
        pinned = {a.name for a in arts if a.pinned}
        latest = {a.name for a in sorted(arts, key=lambda a: a.timestamp, reverse=True)[:3]}
        self.assertFalse(set(plan.prune) & pinned)
        self.assertFalse(set(plan.prune) & latest)
        self.assertEqual(verify_plan(plan, arts), [])


if __name__ == "__main__":
    unittest.main()
