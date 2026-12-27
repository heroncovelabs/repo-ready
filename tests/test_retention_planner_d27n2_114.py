import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_114 import (
    Artifact,
    RetentionPolicy,
    bucket_key,
    plan_retention,
)

UTC = timezone.utc


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


class TestClassification(unittest.TestCase):
    def test_daily_keeps_newest_per_day(self):
        base = datetime(2024, 3, 1, 12, tzinfo=UTC)
        arts = [art(f"d{i}", base - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["d1", "d0"])
        self.assertEqual(sorted(plan.prune_names), ["d2", "d3", "d4"])

    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2024, 3, 1, 12, 0, tzinfo=UTC)
        arts = [
            art("h0a", base),
            art("h0b", base + timedelta(minutes=30)),  # same hour, newer
            art("h1", base - timedelta(hours=1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["h1", "h0b"])
        self.assertEqual(plan.prune_names, ["h0a"])

    def test_weekly_and_monthly_counts(self):
        arts = [
            art("m-jan", datetime(2024, 1, 15, tzinfo=UTC)),
            art("m-feb", datetime(2024, 2, 15, tzinfo=UTC)),
            art("m-mar", datetime(2024, 3, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.keep_names, ["m-feb", "m-mar"])
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(plan.keep_names, ["m-mar"])

    def test_keep_is_union_of_granularities(self):
        base = datetime(2024, 3, 10, 9, tzinfo=UTC)
        arts = [art(f"a{i}", base - timedelta(days=i)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(daily=1, monthly=1, min_latest=0))
        self.assertEqual(plan.keep_names, ["a0"])
        plan = plan_retention(arts, RetentionPolicy(daily=3, weekly=1, min_latest=0))
        self.assertEqual(plan.keep_names, ["a2", "a1", "a0"])


class TestTimezoneAndBuckets(unittest.TestCase):
    def test_non_utc_offset_normalised_to_utc(self):
        tz = timezone(timedelta(hours=5))
        a = art("x", datetime(2024, 3, 1, 1, 0, tzinfo=tz))
        self.assertEqual(a.created_at, datetime(2024, 2, 29, 20, 0, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("x", datetime(2024, 3, 1, 1, 0))

    def test_bucket_key_uses_utc_day_boundary(self):
        tz = timezone(timedelta(hours=-8))
        # 2024-03-01 23:30 at UTC-8 is 2024-03-02 07:30 UTC.
        when = datetime(2024, 3, 1, 23, 30, tzinfo=tz)
        self.assertEqual(bucket_key("daily", when), (2024, 3, 2))

    def test_day_boundary_at_midnight_utc(self):
        before = datetime(2024, 3, 1, 23, 59, 59, tzinfo=UTC)
        after = datetime(2024, 3, 2, 0, 0, 0, tzinfo=UTC)
        self.assertNotEqual(bucket_key("daily", before), bucket_key("daily", after))
        plan = plan_retention(
            [art("before", before), art("after", after)],
            RetentionPolicy(daily=2, min_latest=0),
        )
        self.assertEqual(plan.keep_names, ["before", "after"])

    def test_hour_boundary(self):
        a = datetime(2024, 3, 1, 10, 59, 59, tzinfo=UTC)
        b = datetime(2024, 3, 1, 11, 0, 0, tzinfo=UTC)
        self.assertNotEqual(bucket_key("hourly", a), bucket_key("hourly", b))

    def test_month_boundary_and_year_rollover(self):
        dec = datetime(2023, 12, 31, 23, 59, tzinfo=UTC)
        jan = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        self.assertNotEqual(bucket_key("monthly", dec), bucket_key("monthly", jan))
        plan = plan_retention(
            [art("dec", dec), art("jan", jan)],
            RetentionPolicy(monthly=2, min_latest=0),
        )
        self.assertEqual(plan.keep_names, ["dec", "jan"])

    def test_iso_week_boundary_across_year(self):
        # 2024-12-30 is ISO week 1 of 2025; 2024-12-29 is week 52 of 2024.
        sun = datetime(2024, 12, 29, 12, tzinfo=UTC)
        mon = datetime(2024, 12, 30, 12, tzinfo=UTC)
        self.assertNotEqual(bucket_key("weekly", sun), bucket_key("weekly", mon))
        self.assertEqual(bucket_key("weekly", mon), (2025, 1))

    def test_unknown_granularity_rejected(self):
        with self.assertRaises(ValueError):
            bucket_key("yearly", datetime(2024, 1, 1, tzinfo=UTC))


class TestPinsAndFloor(unittest.TestCase):
    def test_pinned_artifact_kept_when_counts_zero(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [
            art("old-pinned", base - timedelta(days=400), pinned=True),
            art("old", base - timedelta(days=401)),
            art("new", base),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertIn("old-pinned", plan.keep_names)
        self.assertIn("old-pinned", [a.name for a in plan.protected])
        self.assertEqual(plan.prune_names, ["old"])

    def test_pin_overrides_bucket_limits(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [art(f"p{i}", base - timedelta(days=i), pinned=(i == 3)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(plan.keep_names, ["p3", "p0"])
        self.assertNotIn("p3", plan.prune_names)

    def test_min_latest_floor_with_zero_counts(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(plan.keep_names, ["a2", "a1", "a0"])
        self.assertEqual(plan.prune_names, ["a4", "a3"])
        self.assertEqual([a.name for a in plan.protected], ["a2", "a1", "a0"])

    def test_zero_policy_keeps_only_default_floor(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [art(f"a{i}", base - timedelta(days=i)) for i in range(3)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep_names, ["a0"])

    def test_min_latest_zero_and_zero_counts_prunes_everything_unpinned(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [art("a", base), art("b", base - timedelta(days=1), pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep_names, ["b"])
        self.assertEqual(plan.prune_names, ["a"])

    def test_never_prunes_pinned_or_floor(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [
            art(f"a{i}", base - timedelta(hours=i * 7), size=10 + i, pinned=(i % 4 == 0))
            for i in range(40)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, min_latest=2),
            RetentionPolicy(min_latest=5),
        ):
            plan = plan_retention(arts, policy)
            pruned = set(plan.prune_names)
            for a in arts:
                if a.pinned:
                    self.assertNotIn(a.name, pruned)
            newest = sorted(arts, key=lambda a: a.created_at, reverse=True)
            for a in newest[: policy.min_latest]:
                self.assertNotIn(a.name, pruned)
            self.assertEqual(set(plan.keep_names) | pruned, {a.name for a in arts})
            self.assertTrue(set(plan.keep_names).isdisjoint(pruned))

    def test_duplicate_names_rejected(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", base), art("x", base)], RetentionPolicy())

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [
            art("keep", base, size=1000),
            art("p1", base - timedelta(days=1), size=250),
            art("p2", base - timedelta(days=2), size=750),
            art("pinned", base - timedelta(days=3), size=9999, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.prune_names, ["p2", "p1"])
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_nothing_pruned_reclaims_zero(self):
        base = datetime(2024, 3, 1, tzinfo=UTC)
        arts = [art("a", base, size=500)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 3, 1, tzinfo=UTC), size=-1)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
