import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_140 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
T0 = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, ts, size=0, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("h12a", datetime(2024, 3, 15, 12, 50, tzinfo=UTC)),
            art("h12b", datetime(2024, 3, 15, 12, 10, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 15, 11, 30, tzinfo=UTC)),
            art("h10", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["h12a", "h11"])
        self.assertEqual(plan.prune_names, ["h12b", "h10"])

    def test_daily_keeps_newest_per_day(self):
        arts = [
            art("d15", datetime(2024, 3, 15, 1, tzinfo=UTC)),
            art("d14b", datetime(2024, 3, 14, 23, tzinfo=UTC)),
            art("d14a", datetime(2024, 3, 14, 3, tzinfo=UTC)),
            art("d13", datetime(2024, 3, 13, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["d15", "d14b"])

    def test_weekly_uses_iso_weeks(self):
        # 2024-03-10 (Sunday) belongs to ISO week 10; 2024-03-11 starts week 11.
        arts = [
            art("wk11-thu", datetime(2024, 3, 14, tzinfo=UTC)),
            art("wk11-mon", datetime(2024, 3, 11, 6, tzinfo=UTC)),
            art("wk10-sun", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["wk11-thu", "wk10-sun"])
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(plan.keep_names, ["wk11-thu"])

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("m3", datetime(2024, 3, 2, tzinfo=UTC)),
            art("m2b", datetime(2024, 2, 29, 23, tzinfo=UTC)),
            art("m2a", datetime(2024, 2, 1, tzinfo=UTC)),
            art("m1", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["m3", "m2b"])

    def test_tiers_union(self):
        arts = [
            art("a", datetime(2024, 3, 15, 12, tzinfo=UTC)),
            art("b", datetime(2024, 3, 15, 11, tzinfo=UTC)),
            art("c", datetime(2024, 3, 14, 12, tzinfo=UTC)),
            art("d", datetime(2024, 2, 1, 12, tzinfo=UTC)),
        ]
        policy = RetentionPolicy(hourly=2, daily=2, monthly=2, min_latest=0)
        plan = plan_retention(arts, policy)
        self.assertEqual(plan.keep_names, ["a", "b", "c", "d"])
        self.assertEqual(plan.prune_names, [])

    def test_zero_counts_prune_everything_beyond_floor(self):
        arts = [art(f"x{i}", T0 - timedelta(hours=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep_names, [])
        self.assertEqual(len(plan.prune), 4)


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("n", datetime(2024, 3, 15, 12))

    def test_non_utc_offset_bucketed_in_utc(self):
        # 2024-03-15 01:30 at UTC+05:00 is 2024-03-14 20:30 UTC: same day as 14th.
        plus5 = timezone(timedelta(hours=5))
        arts = [
            art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus5)),
            art("utc15", datetime(2024, 3, 15, 0, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        # utc15 (00:10 UTC on 15th) is newest; local is 14th UTC -> separate day bucket.
        self.assertEqual(plan.keep_names, ["utc15", "local"])
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(plan.keep_names, ["utc15"])

    def test_ordering_uses_absolute_time_not_wall_clock(self):
        plus5 = timezone(timedelta(hours=5))
        # 10:00 at +05:00 is 05:00 UTC, earlier than 06:00 UTC.
        early_wall_late_utc = art("later-utc", datetime(2024, 3, 15, 6, tzinfo=UTC))
        late_wall_early_utc = art("earlier-utc", datetime(2024, 3, 15, 10, tzinfo=plus5))
        plan = plan_retention([late_wall_early_utc, early_wall_late_utc],
                              RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan.keep_names, ["later-utc"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self):
        arts = [
            art("h13", datetime(2024, 3, 15, 13, 0, tzinfo=UTC)),
            art("h12", datetime(2024, 3, 15, 12, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["h13", "h12"])
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(plan.keep_names, ["h13"])

    def test_day_boundary_at_utc_midnight(self):
        arts = [
            art("d16", datetime(2024, 3, 16, 0, 0, tzinfo=UTC)),
            art("d15", datetime(2024, 3, 15, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["d16", "d15"])

    def test_week_boundary_sunday_to_monday(self):
        arts = [
            art("mon", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2024, 3, 10, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(plan.keep_names, ["mon"])

    def test_year_boundary_iso_week(self):
        # 2025-12-29 is ISO week 1 of 2026; 2025-12-28 is week 52 of 2025.
        arts = [
            art("w1-2026", datetime(2025, 12, 29, tzinfo=UTC)),
            art("w52-2025", datetime(2025, 12, 28, 23, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["w1-2026", "w52-2025"])

    def test_month_boundary(self):
        arts = [
            art("apr", datetime(2024, 4, 1, tzinfo=UTC)),
            art("mar", datetime(2024, 3, 31, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["apr", "mar"])


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("new", T0),
            art("old-pinned", T0 - timedelta(days=400), pinned=True),
            art("old", T0 - timedelta(days=401)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep_names, ["old-pinned"])
        self.assertEqual(plan.prune_names, ["new", "old"])

    def test_pinned_is_not_counted_against_tier(self):
        arts = [
            art("pin", datetime(2024, 3, 15, 12, 30, tzinfo=UTC), pinned=True),
            art("hour-newest", datetime(2024, 3, 15, 12, 10, tzinfo=UTC)),
            art("older", datetime(2024, 3, 15, 11, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
        self.assertIn("pin", plan.keep_names)
        self.assertIn("hour-newest", plan.prune_names)

    def test_latest_n_floor_with_zero_counts(self):
        arts = [art(f"a{i}", T0 - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(plan.keep_names, ["a0", "a1", "a2"])
        self.assertEqual(plan.prune_names, ["a3", "a4"])

    def test_default_floor_keeps_newest(self):
        arts = [art("a", T0), art("b", T0 - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep_names, ["a"])

    def test_floor_larger_than_count_keeps_all(self):
        arts = [art("a", T0), art("b", T0 - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.prune_names, [])

    def test_no_pinned_or_floor_artifact_in_prune(self):
        arts = [art(f"a{i}", T0 - timedelta(hours=i * 7), pinned=(i % 4 == 0))
                for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        protected = {a.name for a in arts if a.pinned} | {"a0", "a1"}
        self.assertFalse(protected & set(plan.prune_names))
        self.assertEqual(set(plan.keep_names) | set(plan.prune_names),
                         {a.name for a in arts})


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("keep", T0, size=1000),
            art("prune1", T0 - timedelta(days=1), size=250),
            art("pinned", T0 - timedelta(days=2), size=9999, pinned=True),
            art("prune2", T0 - timedelta(days=3), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.prune_names, ["prune1", "prune2"])
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_reclaimed_zero_when_nothing_pruned(self):
        arts = [art("a", T0, size=500)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_reclaimed_all_when_zero_counts_and_no_floor(self):
        arts = [art("a", T0, size=10), art("b", T0 - timedelta(days=1), size=5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 15)

    def test_pinned_bytes_never_reclaimed(self):
        arts = [art("p", T0 - timedelta(days=9), size=4096, pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())


class TestValidation(unittest.TestCase):
    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", T0, size_bytes=-1)

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", T0), art("a", T0)], RetentionPolicy())

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
