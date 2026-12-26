import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_116 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
EST = timezone(timedelta(hours=-5))


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


class TestTimezoneHandling(unittest.TestCase):
    def test_aware_non_utc_timestamp_is_bucketed_in_utc(self):
        # 2024-03-01 23:30 EST == 2024-03-02 04:30 UTC: same UTC day as 2024-03-02 01:00 UTC.
        a = art("a", datetime(2024, 3, 1, 23, 30, tzinfo=EST))
        b = art("b", datetime(2024, 3, 2, 1, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"a"})  # a is newer (04:30 UTC)
        self.assertEqual(names(plan.prune), {"b"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            Artifact(name="n", created_at=datetime(2024, 1, 1))

    def test_offset_only_difference_still_orders_by_instant(self):
        # Same wall clock, different offsets: 12:00 EST is later than 12:00 UTC.
        late = art("late", datetime(2024, 5, 1, 12, 0, tzinfo=EST))
        early = art("early", datetime(2024, 5, 1, 12, 0, tzinfo=UTC))
        plan = plan_retention([early, late], RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2024, 6, 10, 9, 0, tzinfo=UTC)
        items = [
            art("h9-00", base),
            art("h9-45", base + timedelta(minutes=45)),
            art("h10-05", base + timedelta(hours=1, minutes=5)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h9-45", "h10-05"})
        self.assertEqual(names(plan.prune), {"h9-00"})

    def test_hourly_boundary_at_exact_hour_start(self):
        # 10:00:00 belongs to hour 10, not hour 9.
        items = [
            art("h9-59", datetime(2024, 6, 10, 9, 59, 59, tzinfo=UTC)),
            art("h10-00", datetime(2024, 6, 10, 10, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h9-59", "h10-00"})
        self.assertEqual(names(plan.prune), set())

    def test_daily_day_rollover_at_utc_midnight(self):
        items = [
            art("d1-23", datetime(2024, 6, 10, 23, 59, 59, tzinfo=UTC)),
            art("d2-00", datetime(2024, 6, 11, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d1-23", "d2-00"})
        plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"d2-00"})

    def test_weekly_uses_iso_week_starting_monday(self):
        # 2024-06-09 is a Sunday (end of ISO week 23); 2024-06-10 is Monday (week 24).
        items = [
            art("sun", datetime(2024, 6, 9, 12, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 6, 10, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon"})
        plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})

    def test_monthly_boundary_month_end(self):
        items = [
            art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb01", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan31", "feb01"})
        plan = plan_retention(items, RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"feb01"})

    def test_tiers_union(self):
        base = datetime(2024, 6, 10, 12, 0, tzinfo=UTC)
        items = [
            art("now", base),
            art("same-day-earlier", base - timedelta(hours=3)),
            art("prev-day", base - timedelta(days=1)),
            art("prev-month", base - timedelta(days=40)),
        ]
        plan = plan_retention(
            items, RetentionPolicy(hourly=1, daily=2, monthly=2, min_latest=0)
        )
        self.assertEqual(names(plan.keep), {"now", "prev-day", "prev-month"})
        self.assertEqual(names(plan.prune), {"same-day-earlier"})

    def test_keep_and_prune_partition_all_artifacts(self):
        base = datetime(2024, 6, 10, 12, 0, tzinfo=UTC)
        items = [art(f"a{i}", base - timedelta(hours=i)) for i in range(30)]
        plan = plan_retention(items, RetentionPolicy(hourly=5, daily=3))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(items))
        self.assertEqual(names(plan.keep) & names(plan.prune), set())


class TestSafetyFloorAndPins(unittest.TestCase):
    def setUp(self):
        base = datetime(2024, 6, 10, 12, 0, tzinfo=UTC)
        self.base = base
        self.items = [art(f"a{i}", base - timedelta(days=i * 60)) for i in range(5)]

    def test_zero_counts_still_keep_latest_n(self):
        plan = plan_retention(self.items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a0", "a1"})
        self.assertEqual(names(plan.prune), {"a2", "a3", "a4"})

    def test_default_policy_keeps_single_latest(self):
        plan = plan_retention(self.items)
        self.assertEqual(names(plan.keep), {"a0"})

    def test_min_latest_zero_with_zero_counts_prunes_everything(self):
        plan = plan_retention(self.items, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), set())
        self.assertEqual(names(plan.prune), names(self.items))

    def test_min_latest_larger_than_population(self):
        plan = plan_retention(self.items, RetentionPolicy(min_latest=50))
        self.assertEqual(names(plan.keep), names(self.items))
        self.assertEqual(plan.prune, ())

    def test_pinned_old_artifact_survives_zero_counts(self):
        pinned = art("old-pin", self.base - timedelta(days=900), pinned=True)
        plan = plan_retention(
            self.items + [pinned], RetentionPolicy(min_latest=0)
        )
        self.assertIn("old-pin", names(plan.keep))
        self.assertNotIn("old-pin", names(plan.prune))
        self.assertIn("old-pin", names(plan.protected))

    def test_pinned_artifact_not_counted_against_tiers_but_still_kept(self):
        pinned = art("pin", self.base - timedelta(days=1), pinned=True)
        plan = plan_retention([pinned] + self.items, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"a0", "pin"})

    def test_no_pinned_or_protected_artifact_ever_pruned(self):
        items = [
            art(f"p{i}", self.base - timedelta(hours=i * 7), pinned=(i % 3 == 0))
            for i in range(40)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(min_latest=0),
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=3),
            RetentionPolicy(hourly=100, daily=100, weekly=100, monthly=100, min_latest=0),
        ):
            plan = plan_retention(items, policy)
            pruned = names(plan.prune)
            for a in items:
                if a.pinned:
                    self.assertNotIn(a.name, pruned)
            for a in plan.protected:
                self.assertNotIn(a.name, pruned)

    def test_negative_policy_value_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", self.base), art("x", self.base)])


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_is_sum_of_pruned_sizes(self):
        base = datetime(2024, 6, 10, 12, 0, tzinfo=UTC)
        items = [
            art("keep", base, size=1000),
            art("gone1", base - timedelta(days=1), size=250),
            art("gone2", base - timedelta(days=2), size=750),
            art("pinned", base - timedelta(days=3), size=9999, pinned=True),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 250 + 750)
        self.assertEqual(plan.keep_bytes, 1000 + 9999)
        self.assertEqual(plan.reclaimed_bytes + plan.keep_bytes, sum(a.size_bytes for a in items))

    def test_nothing_pruned_reclaims_zero(self):
        base = datetime(2024, 6, 10, 12, 0, tzinfo=UTC)
        items = [art("a", base, size=5)]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.keep, ())

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            Artifact(name="bad", created_at=datetime(2024, 1, 1, tzinfo=UTC), size_bytes=-1)


if __name__ == "__main__":
    unittest.main()
