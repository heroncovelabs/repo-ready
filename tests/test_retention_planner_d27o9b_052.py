from datetime import datetime, timedelta, timezone
import unittest

from repo_ready.retention_planner_d27o9b_052 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2024, 1, 1), 1)

    def test_non_utc_offset_bucketed_in_utc(self):
        # 2024-03-15 23:30 at UTC-05:00 is 2024-03-16 04:30 UTC (next UTC day).
        est = timezone(timedelta(hours=-5))
        late_est = art("est", datetime(2024, 3, 15, 23, 30, tzinfo=est))
        earlier_utc = art("utc", datetime(2024, 3, 15, 20, 0, tzinfo=UTC))
        plan = plan_retention([late_est, earlier_utc], RetentionPolicy(daily=2))
        # Two distinct UTC days (16 and 15), so both are kept.
        self.assertEqual(plan.prune, ())

    def test_same_local_day_different_utc_day(self):
        est = timezone(timedelta(hours=-5))
        a = art("a", datetime(2024, 3, 15, 20, 0, tzinfo=UTC))  # UTC day 15
        b = art("b", datetime(2024, 3, 15, 23, 0, tzinfo=est))  # UTC day 16
        plan = plan_retention([a, b], RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("b",))
        self.assertEqual(plan.prune, ("a",))


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("h10a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC)),
            art("h09", datetime(2024, 3, 15, 9, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=5))
        self.assertEqual(plan.keep, ("h09", "h10b"))
        self.assertEqual(plan.prune, ("h10a",))

    def test_hourly_count_limits_buckets(self):
        arts = [art(f"h{h:02d}", datetime(2024, 3, 15, h, 0, tzinfo=UTC)) for h in range(5)]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(plan.keep, ("h03", "h04"))

    def test_daily_midnight_boundary(self):
        arts = [
            art("end_day1", datetime(2024, 3, 15, 23, 59, 59, tzinfo=UTC)),
            art("start_day2", datetime(2024, 3, 16, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("start_day2",))
        plan2 = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(plan2.prune, ())

    def test_weekly_iso_week_boundary_sunday_monday(self):
        # 2024-03-17 is a Sunday (ISO week 11); 2024-03-18 is Monday (week 12).
        arts = [
            art("sun", datetime(2024, 3, 17, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 18, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(plan.keep, ("mon",))
        plan2 = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(plan2.prune, ())

    def test_monthly_boundary_and_year_rollover(self):
        arts = [
            art("dec31", datetime(2023, 12, 31, 23, 0, tzinfo=UTC)),
            art("jan1", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
            art("jan31", datetime(2024, 1, 31, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(plan.keep, ("dec31", "jan31"))
        self.assertEqual(plan.prune, ("jan1",))

    def test_one_artifact_can_satisfy_several_tiers(self):
        arts = [art("only", BASE)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1))
        self.assertEqual(plan.keep, ("only",))
        self.assertEqual(plan.reasons["only"], ("daily", "hourly", "monthly", "weekly"))


class TestClassification(unittest.TestCase):
    def test_keep_and_prune_partition_all_artifacts(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=1))
        self.assertEqual(sorted(plan.keep + plan.prune), sorted(a.name for a in arts))
        self.assertFalse(set(plan.keep) & set(plan.prune))

    def test_zero_policy_prunes_everything_without_floor(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ("a", "b"))

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestProtection(unittest.TestCase):
    def test_latest_n_floor_survives_zero_counts(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=2))
        self.assertEqual(plan.keep, ("a0", "a1"))
        self.assertEqual(plan.protected, ("a0", "a1"))
        self.assertEqual(plan.reasons["a0"], ("latest_n",))

    def test_pinned_survives_zero_counts(self):
        pinned_arts = [art("old", BASE - timedelta(days=400), pinned=True), art("new", BASE)]
        plan = plan_retention(pinned_arts, RetentionPolicy())
        self.assertIn("old", plan.keep)
        self.assertEqual(plan.prune, ("new",))
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_pinned_never_in_prune_even_with_aggressive_policy(self):
        arts = [art(f"p{i}", BASE - timedelta(hours=i), pinned=(i % 2 == 0)) for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=0))
        pinned_names = {a.name for a in arts if a.pinned}
        self.assertTrue(pinned_names.isdisjoint(plan.prune))
        self.assertTrue(pinned_names.issubset(plan.keep))

    def test_latest_n_never_in_prune(self):
        arts = [art(f"a{i}", BASE - timedelta(minutes=i)) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=3))
        for name in ("a0", "a1", "a2"):
            self.assertNotIn(name, plan.prune)

    def test_latest_n_larger_than_input(self):
        arts = [art("only", BASE)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=10))
        self.assertEqual(plan.keep, ("only",))


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("keep_new", BASE, size=1000),
            art("prune1", BASE - timedelta(days=10), size=250),
            art("prune2", BASE - timedelta(days=20), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.prune, ("prune1", "prune2"))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.kept_bytes, 1000)

    def test_pinned_bytes_not_reclaimed(self):
        arts = [
            art("pinned", BASE - timedelta(days=100), size=5000, pinned=True),
            art("gone", BASE - timedelta(days=200), size=300),
        ]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 300)

    def test_zero_size_and_negative_size(self):
        plan = plan_retention([art("z", BASE, size=0)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        with self.assertRaises(ValueError):
            Artifact("neg", BASE, -1)


if __name__ == "__main__":
    unittest.main()
