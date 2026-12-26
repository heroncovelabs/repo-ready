import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_016 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, timestamp=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


class TestClassification(unittest.TestCase):
    """C1: keep vs prune according to hourly/daily/weekly/monthly counts."""

    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("h10a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 15, 11, 1, tzinfo=UTC)),
            art("h12", datetime(2024, 3, 15, 12, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h12", "h11"})
        self.assertEqual(names(plan.prune), {"h10a", "h10b"})

    def test_daily_keeps_newest_per_day(self):
        arts = [
            art(f"d{i}", BASE - timedelta(days=i, hours=1)) for i in range(5)
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
        self.assertEqual(names(plan.keep), {"d0", "d1", "d2"})

    def test_weekly_keeps_newest_per_iso_week(self):
        # 2024-03-11 (Mon) .. 2024-03-17 (Sun) is one ISO week; 2024-03-04 is the previous.
        arts = [
            art("w2-mon", datetime(2024, 3, 11, 1, tzinfo=UTC)),
            art("w2-sun", datetime(2024, 3, 17, 23, tzinfo=UTC)),
            art("w1-sun", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"w2-sun"})
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"w2-sun", "w1-sun"})

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("mar", datetime(2024, 3, 2, tzinfo=UTC)),
            art("mar-late", datetime(2024, 3, 30, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 20, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 5, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mar-late", "feb"})
        self.assertEqual(names(plan.prune), {"mar", "jan"})

    def test_tiers_union(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(0, 48)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=2, min_latest=0))
        # a0 (12:00 on 3/15) is the newest hour and the newest of its day;
        # a13 (23:00 on 3/14) is the newest of the previous day.
        self.assertEqual(names(plan.keep), {"a0", "a13"})
        self.assertEqual(plan.reasons["a0"], ("hourly", "daily"))
        self.assertEqual(plan.reasons["a13"], ("daily",))

    def test_keep_and_prune_partition_all_artifacts(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, weekly=2, monthly=1))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(arts))
        self.assertFalse(names(plan.keep) & names(plan.prune))


class TestTimezoneAware(unittest.TestCase):
    """C4: timezone-aware UTC timestamps."""

    def test_non_utc_offset_is_normalised_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        a = art("x", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two))
        self.assertEqual(a.timestamp.tzinfo, UTC)
        self.assertEqual(a.timestamp.hour, 23)
        self.assertEqual(a.timestamp.day, 14)

    def test_bucketing_uses_utc_not_local_day(self):
        # 23:30 UTC-05:00 on 3/14 is 04:30 UTC on 3/15: a different UTC day
        # from 3/14 23:50 UTC, so both must be kept under daily=2.
        est = timezone(timedelta(hours=-5))
        a = art("est", datetime(2024, 3, 14, 23, 30, tzinfo=est))
        b = art("utc", datetime(2024, 3, 14, 23, 50, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"est", "utc"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            Artifact(name="naive", timestamp=datetime(2024, 3, 15, 12, 0))


class TestBucketBoundaries(unittest.TestCase):
    """C4: bucket boundaries."""

    def test_hour_boundary(self):
        arts = [
            art("end-of-hour", datetime(2024, 3, 15, 10, 59, 59, tzinfo=UTC)),
            art("start-of-hour", datetime(2024, 3, 15, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"end-of-hour", "start-of-hour"})

    def test_day_boundary_midnight(self):
        arts = [
            art("before-midnight", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2024, 3, 15, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"midnight"})
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"midnight", "before-midnight"})

    def test_iso_week_boundary_sunday_to_monday(self):
        arts = [
            art("sun", datetime(2024, 3, 17, 23, 59, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 18, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})

    def test_month_boundary_year_end(self):
        arts = [
            art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan", "dec"})

    def test_bucket_count_counts_buckets_not_artifacts(self):
        # Three artifacts in one day must not consume the daily=2 budget twice.
        arts = [
            art("d15-a", datetime(2024, 3, 15, 1, tzinfo=UTC)),
            art("d15-b", datetime(2024, 3, 15, 2, tzinfo=UTC)),
            art("d15-c", datetime(2024, 3, 15, 3, tzinfo=UTC)),
            art("d14", datetime(2024, 3, 14, 1, tzinfo=UTC)),
            art("d13", datetime(2024, 3, 13, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d15-c", "d14"})


class TestPinnedAndFloor(unittest.TestCase):
    """C2: pinned overrides and latest-N safety floor."""

    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("old-pinned", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
            art("new", BASE),
            art("mid", BASE - timedelta(hours=1)),
            art("mid2", BASE - timedelta(hours=2)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertIn("old-pinned", names(plan.keep))
        self.assertIn("pinned", plan.reasons["old-pinned"])
        self.assertIn("old", names(plan.prune))

    def test_pinned_is_never_pruned_even_when_tiers_would_drop_it(self):
        arts = [
            art("pin", BASE - timedelta(days=30), pinned=True),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.prune), set())

    def test_floor_keeps_latest_n_with_zero_counts(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2"})
        self.assertEqual(plan.reasons["a0"], ("latest",))

    def test_floor_protects_even_with_all_counts_zero(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), names(arts))
        self.assertEqual(plan.prune, ())

    def test_all_counts_zero_and_no_floor_prunes_everything_unpinned(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1), pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"b"})
        self.assertEqual(names(plan.prune), {"a"})

    def test_floor_is_by_newest_timestamp_not_input_order(self):
        arts = [
            art("old", BASE - timedelta(days=5)),
            art("newest", BASE),
            art("middle", BASE - timedelta(days=1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), {"newest"})

    def test_protected_never_marked_for_deletion_fuzz(self):
        arts = []
        for i in range(60):
            arts.append(
                art(
                    f"x{i}",
                    BASE - timedelta(hours=7 * i),
                    size=i + 1,
                    pinned=(i % 9 == 0),
                )
            )
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=2, daily=1, weekly=1, monthly=1, min_latest=2),
            RetentionPolicy(daily=30, min_latest=5),
        ):
            plan = plan_retention(arts, policy)
            by_age = sorted(arts, key=lambda a: a.timestamp, reverse=True)
            newest = {a.name for a in by_age[: policy.min_latest]}
            for a in plan.prune:
                self.assertFalse(a.pinned, a.name)
                self.assertNotIn(a.name, newest)


class TestReclamation(unittest.TestCase):
    """C3 / C4: reclaimed bytes and protected-artifact safety."""

    def test_reclaimed_bytes_is_sum_of_pruned_sizes(self):
        arts = [
            art("keep", BASE, size=1000),
            art("p1", BASE - timedelta(days=10), size=250),
            art("p2", BASE - timedelta(days=11), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.kept_bytes, 1000)

    def test_pinned_bytes_not_reclaimed(self):
        arts = [
            art("new", BASE, size=10),
            art("pinned-big", BASE - timedelta(days=9), size=5000, pinned=True),
            art("old", BASE - timedelta(days=10), size=7),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 7)

    def test_nothing_pruned_reclaims_zero(self):
        arts = [art("a", BASE, size=5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertIsInstance(plan, RetentionPlan)
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_protected_artifact_never_in_prune_set(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i), size=1, pinned=(i == 15)) for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2, daily=3))
        self.assertNotIn("a15", names(plan.prune))
        self.assertNotIn("a0", names(plan.prune))
        self.assertNotIn("a1", names(plan.prune))


class TestValidation(unittest.TestCase):
    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", BASE, size=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
