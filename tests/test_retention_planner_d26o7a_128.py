import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_128 import (
    REASON_DAILY,
    REASON_HOURLY,
    REASON_MIN_LATEST,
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
BASE = datetime(2024, 6, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        items = [
            art("h10a", datetime(2024, 6, 15, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2024, 6, 15, 10, 50, tzinfo=UTC)),
            art("h09", datetime(2024, 6, 15, 9, 30, tzinfo=UTC)),
            art("h08", datetime(2024, 6, 15, 8, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h10b", "h09"})
        self.assertEqual(names(plan.prune), {"h10a", "h08"})

    def test_daily_weekly_monthly_counts_apply_independently(self):
        items = [
            art("d0", datetime(2024, 6, 15, 9, tzinfo=UTC)),
            art("d1", datetime(2024, 6, 14, 9, tzinfo=UTC)),
            art("d2", datetime(2024, 6, 13, 9, tzinfo=UTC)),
            art("m", datetime(2024, 5, 20, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d0", "d1"})
        plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d0", "m"})
        plan = plan_retention(items, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"d0"})

    def test_reasons_recorded_per_tier(self):
        items = [
            art("new", datetime(2024, 6, 15, 9, tzinfo=UTC)),
            art("old", datetime(2024, 1, 3, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=0))
        self.assertEqual(plan.reasons["new"], tuple(sorted([REASON_HOURLY, REASON_DAILY, REASON_WEEKLY, REASON_MONTHLY])))
        self.assertNotIn("old", plan.reasons)
        self.assertEqual(names(plan.prune), {"old"})

    def test_classification_independent_of_input_order(self):
        items = [art(f"a{i}", BASE - timedelta(hours=i * 7)) for i in range(20)]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, min_latest=2)
        forward = plan_retention(items, policy)
        backward = plan_retention(list(reversed(items)), policy)
        self.assertEqual(forward, backward)


class TestTimezones(unittest.TestCase):
    def test_non_utc_offset_is_bucketed_in_utc(self):
        # 2024-06-15 01:30 at UTC+05:00 is 2024-06-14 20:30 UTC.
        plus5 = timezone(timedelta(hours=5))
        local = art("local", datetime(2024, 6, 15, 1, 30, tzinfo=plus5))
        utc_same_day = art("utc", datetime(2024, 6, 14, 21, 0, tzinfo=UTC))
        plan = plan_retention([local, utc_same_day], RetentionPolicy(daily=1, min_latest=0))
        # Both fall on UTC day 2024-06-14, so only the newest (21:00 UTC) survives.
        self.assertEqual(names(plan.keep), {"utc"})
        self.assertEqual(names(plan.prune), {"local"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2024, 6, 15, 12, 0))], RetentionPolicy())

    def test_naive_timestamp_rejected_even_with_zero_policy(self):
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2024, 6, 15, 12, 0))], RetentionPolicy(min_latest=0))


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self):
        items = [
            art("end", datetime(2024, 6, 15, 10, 59, 59, tzinfo=UTC)),
            art("start", datetime(2024, 6, 15, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"start", "end"})
        plan = plan_retention(items, RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"start"})

    def test_day_boundary_at_utc_midnight(self):
        items = [
            art("late", datetime(2024, 6, 15, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2024, 6, 16, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"late", "early"})

    def test_iso_week_boundary_sunday_to_monday(self):
        # 2024-06-16 is a Sunday, 2024-06-17 is the following Monday.
        items = [
            art("sun", datetime(2024, 6, 16, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 6, 17, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})
        plan = plan_retention(items, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon"})

    def test_month_boundary(self):
        items = [
            art("jun", datetime(2024, 6, 30, 23, 59, tzinfo=UTC)),
            art("jul", datetime(2024, 7, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jun", "jul"})
        plan = plan_retention(items, RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"jul"})


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_overrides_zero_counts(self):
        items = [
            art("pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("old", datetime(2020, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"pin"})
        self.assertEqual(names(plan.prune), {"old"})
        self.assertEqual(plan.reasons["pin"], (REASON_PINNED,))

    def test_pinned_does_not_consume_bucket_slots_incorrectly(self):
        items = [
            art("new", datetime(2024, 6, 15, 9, tzinfo=UTC)),
            art("pinned_old", datetime(2024, 1, 1, 9, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"new", "pinned_old"})

    def test_min_latest_floor_with_zero_counts(self):
        items = [art(f"a{i}", datetime(2024, 6, 1, i, tzinfo=UTC)) for i in range(5)]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.reasons["a4"], (REASON_MIN_LATEST,))
        self.assertEqual(names(plan.prune), {"a0", "a1", "a2"})

    def test_min_latest_zero_allows_full_prune(self):
        items = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_never_prunes_protected_or_pinned_in_random_mix(self):
        items = [
            art(f"x{i}", BASE - timedelta(hours=i * 13), size=i + 1, pinned=(i % 4 == 0))
            for i in range(40)
        ]
        for policy in (
            RetentionPolicy(min_latest=0),
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=2),
            RetentionPolicy(hourly=5, daily=5, min_latest=5),
        ):
            plan = plan_retention(items, policy)
            self.assertTrue(verify_plan(plan))
            pinned = {a.name for a in items if a.pinned}
            self.assertFalse(pinned & names(plan.prune))
            self.assertTrue(pinned <= names(plan.keep))

    def test_verify_plan_detects_pinned_pruned(self):
        pinned = art("pin", BASE, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reclaimed_bytes=10, kept_bytes=0)
        self.assertFalse(verify_plan(bad))

    def test_verify_plan_detects_protected_pruned(self):
        target = art("guard", BASE)
        bad = RetentionPlan(
            keep=(), prune=(target,), reclaimed_bytes=10, kept_bytes=0, protected=frozenset({"guard"})
        )
        self.assertFalse(verify_plan(bad))

    def test_verify_plan_accepts_valid_plan(self):
        plan = plan_retention([art("a", BASE)], RetentionPolicy(min_latest=0))
        self.assertTrue(verify_plan(plan))


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self):
        items = [
            art("keep", BASE, size=100),
            art("gone1", BASE - timedelta(days=1), size=250),
            art("gone2", BASE - timedelta(days=2), size=1000),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1250)
        self.assertEqual(plan.kept_bytes, 100)

    def test_pinned_bytes_not_reclaimed(self):
        items = [
            art("keep", BASE, size=5),
            art("pinned", BASE - timedelta(days=10), size=700, pinned=True),
            art("gone", BASE - timedelta(days=11), size=300),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 300)
        self.assertEqual(plan.kept_bytes, 705)

    def test_zero_size_and_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.reclaimed_bytes, plan.kept_bytes, plan.keep, plan.prune), (0, 0, (), ()))

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([Artifact("bad", BASE, -1)], RetentionPolicy())


class TestValidation(unittest.TestCase):
    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


if __name__ == "__main__":
    unittest.main()
