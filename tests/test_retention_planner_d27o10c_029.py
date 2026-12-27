import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_029 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, timestamp=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


class TestTimezoneHandling(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 1, 1, 12, 0))

    def test_offset_timestamp_bucketed_by_utc_day(self):
        # 2024-03-10 01:00 at +05:00 is 2024-03-09 20:00 UTC.
        plus5 = timezone(timedelta(hours=5))
        a = art("early", datetime(2024, 3, 10, 1, 0, tzinfo=plus5))
        b = art("utc-same-day", datetime(2024, 3, 9, 22, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        # Both fall on 2024-03-09 in UTC, so only the newest (b, 22:00 UTC) is kept.
        self.assertEqual(names(plan.keep), {"utc-same-day"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_offset_timestamp_not_bucketed_by_local_day(self):
        # Local dates differ (2024-03-09 vs 2024-03-10) but UTC dates are the same.
        minus8 = timezone(timedelta(hours=-8))
        a = art("local-mar9", datetime(2024, 3, 9, 23, 30, tzinfo=minus8))  # 03-10 07:30 UTC
        b = art("utc-mar10-early", datetime(2024, 3, 10, 3, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"local-mar9"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
        arts = [
            art("h10-00", base),
            art("h10-45", base + timedelta(minutes=45)),
            art("h11-05", base + timedelta(hours=1, minutes=5)),
            art("h09-30", base - timedelta(minutes=30)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h10-45", "h11-05"})
        self.assertEqual(names(plan.prune), {"h10-00", "h09-30"})

    def test_hourly_count_limits_number_of_hours(self):
        base = datetime(2024, 5, 1, 0, 0, tzinfo=UTC)
        arts = [art(f"h{i}", base + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(hourly=3, min_latest=0))
        self.assertEqual(names(plan.keep), {"h2", "h3", "h4"})

    def test_daily_boundary_at_utc_midnight(self):
        arts = [
            art("day1-2359", datetime(2024, 6, 1, 23, 59, 59, tzinfo=UTC)),
            art("day2-0000", datetime(2024, 6, 2, 0, 0, 0, tzinfo=UTC)),
            art("day1-0100", datetime(2024, 6, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"day2-0000", "day1-2359"})
        self.assertEqual(names(plan.prune), {"day1-0100"})

    def test_weekly_uses_iso_weeks_starting_monday(self):
        # 2024-06-02 is a Sunday (end of ISO week 22); 2024-06-03 is Monday (week 23).
        arts = [
            art("sun-w22", datetime(2024, 6, 2, 12, 0, tzinfo=UTC)),
            art("mon-w23", datetime(2024, 6, 3, 0, 0, tzinfo=UTC)),
            art("sun-w23", datetime(2024, 6, 9, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun-w23", "sun-w22"})
        self.assertEqual(names(plan.prune), {"mon-w23"})

    def test_weekly_count_limits_number_of_weeks(self):
        base = datetime(2024, 6, 3, tzinfo=UTC)  # Monday
        arts = [art(f"w{i}", base + timedelta(weeks=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"w2", "w3"})

    def test_monthly_boundary_jan_feb(self):
        arts = [
            art("jan31", datetime(2024, 1, 31, 23, 0, tzinfo=UTC)),
            art("feb1", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan01", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"feb1", "jan31"})
        self.assertEqual(names(plan.prune), {"jan01"})

    def test_monthly_across_year_boundary(self):
        arts = [
            art("dec", datetime(2023, 12, 15, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})

    def test_tiers_union(self):
        base = datetime(2024, 6, 3, 12, 0, tzinfo=UTC)
        arts = [
            art("now", base),
            art("last-month", datetime(2024, 5, 3, 12, 0, tzinfo=UTC)),
            art("old", datetime(2023, 1, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(
            arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2, min_latest=0)
        )
        self.assertEqual(names(plan.keep), {"now", "last-month"})
        self.assertEqual(plan.reasons["now"], ("daily", "hourly", "monthly", "weekly"))
        self.assertEqual(plan.reasons["last-month"], ("monthly",))


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("old", datetime(2020, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pinned_never_in_prune_even_with_many_newer(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i)) for i in range(10)]
        arts[0] = art("a0", arts[0].timestamp, pinned=True)
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=1))
        self.assertIn("a0", names(plan.keep))
        self.assertNotIn("a0", names(plan.prune))

    def test_pinned_does_not_consume_bucket_slot_of_others(self):
        arts = [
            art("pin-old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("new", datetime(2024, 1, 1, tzinfo=UTC)),
            art("older", datetime(2023, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"pin-old", "new"})
        self.assertEqual(names(plan.prune), {"older"})

    def test_latest_floor_kept_with_zero_counts(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(days=i)) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), {"a5", "a4", "a3"})
        self.assertEqual(plan.reasons["a5"], ("latest",))

    def test_latest_floor_larger_than_population(self):
        arts = [art("only", datetime(2024, 1, 1, tzinfo=UTC))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), {"only"})
        self.assertEqual(plan.prune, ())

    def test_zero_policy_default_floor_still_keeps_newest(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), {"a4"})

    def test_no_protected_artifact_ever_pruned(self):
        base = datetime(2022, 1, 1, tzinfo=UTC)
        arts = [
            art(f"a{i}", base + timedelta(hours=7 * i), size=i + 1, pinned=(i % 4 == 0))
            for i in range(60)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, min_latest=2),
            RetentionPolicy(daily=1, min_latest=0),
        ):
            plan = plan_retention(arts, policy)
            pruned = {a.name for a in plan.prune}
            for a in arts:
                if a.pinned:
                    self.assertNotIn(a.name, pruned)
            newest = sorted(arts, key=lambda a: a.timestamp, reverse=True)[: policy.min_latest]
            self.assertTrue(names(newest).isdisjoint(pruned))
            self.assertEqual(names(plan.keep) | pruned, names(arts))


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art("keep-new", base + timedelta(days=3), size=1000),
            art("prune-a", base + timedelta(days=2), size=250),
            art("prune-b", base + timedelta(days=1), size=750),
            art("pinned-old", base, size=9999, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), {"prune-a", "prune-b"})
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.kept_bytes, 1000 + 9999)
        self.assertEqual(plan.reclaimed_bytes + plan.kept_bytes, sum(a.size_bytes for a in arts))

    def test_nothing_pruned_reclaims_zero(self):
        arts = [art("only", datetime(2024, 1, 1, tzinfo=UTC), size=5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_size_artifacts_reclaim_zero(self):
        arts = [
            art("n", datetime(2024, 1, 2, tzinfo=UTC), size=0),
            art("o", datetime(2024, 1, 1, tzinfo=UTC), size=0),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), {"o"})
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", datetime(2024, 1, 1, tzinfo=UTC), size=-1)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_floor_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=-1)

    def test_duplicate_names_rejected(self):
        ts = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts)])

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
