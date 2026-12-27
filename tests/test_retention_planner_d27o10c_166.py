import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_166 import (
    Artifact,
    RetentionError,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


class TimezoneTests(unittest.TestCase):
    def test_aware_non_utc_is_normalised_to_utc(self):
        plus2 = timezone(timedelta(hours=2))
        a = art("a", datetime(2024, 5, 1, 2, 30, tzinfo=plus2))
        self.assertEqual(a.created_at, datetime(2024, 5, 1, 0, 30, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_naive_datetime_rejected(self):
        with self.assertRaises(RetentionError):
            art("a", datetime(2024, 5, 1, 0, 0))

    def test_daily_bucket_uses_utc_day_not_local_day(self):
        # 23:30 UTC on Jan 1 is Jan 2 in UTC+2, but must bucket as Jan 1 UTC.
        plus2 = timezone(timedelta(hours=2))
        late = art("late", datetime(2024, 1, 1, 23, 30, tzinfo=UTC))
        early = art("early", datetime(2024, 1, 1, 1, 0, tzinfo=plus2))  # Dec 31 23:00 UTC
        plan = plan_retention([early, late], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})


class BucketTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour_for_n_hours(self):
        base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
        items = [
            art("h12a", base),
            art("h12b", base + timedelta(minutes=30)),  # newest in hour 12
            art("h11", base - timedelta(hours=1)),
            art("h10", base - timedelta(hours=2)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h12b", "h11"})

    def test_hour_boundary_splits_buckets(self):
        a = art("a", datetime(2024, 3, 10, 12, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 3, 10, 13, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})

    def test_daily_midnight_boundary(self):
        a = art("a", datetime(2024, 3, 9, 23, 59, 59, tzinfo=UTC))
        b = art("b", datetime(2024, 3, 10, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"b"})
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})

    def test_weekly_uses_iso_week_starting_monday(self):
        # 2024-03-03 is a Sunday (end of ISO week 9); 2024-03-04 is Monday (week 10).
        sun = art("sun", datetime(2024, 3, 3, 12, 0, tzinfo=UTC))
        mon = art("mon", datetime(2024, 3, 4, 0, 0, tzinfo=UTC))
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"mon"})
        plan = plan_retention([sun, mon], RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})

    def test_monthly_boundary_and_year_rollover(self):
        dec = art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC))
        jan = art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([dec, jan], RetentionPolicy(monthly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})
        plan = plan_retention([dec, jan], RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"dec", "jan"})

    def test_tiers_union(self):
        base = datetime(2024, 6, 15, 10, 0, tzinfo=UTC)
        items = [art(f"d{i}", base - timedelta(days=i)) for i in range(40)]
        plan = plan_retention(items, RetentionPolicy(daily=3, weekly=0, monthly=1, min_latest=0))
        # daily keeps d0,d1,d2; monthly keeps newest of June = d0
        self.assertEqual(names(plan.keep), {"d0", "d1", "d2"})


class ProtectionTests(unittest.TestCase):
    def test_zero_counts_still_keep_latest_n_floor(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        items = [art(f"a{i}", base + timedelta(days=i), size=10) for i in range(5)]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.reasons["a4"], ("min_latest",))

    def test_all_zero_policy_with_default_floor_keeps_newest(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        items = [art("old", base, size=5), art("new", base + timedelta(days=1), size=7)]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})
        self.assertEqual(names(plan.prune), {"old"})

    def test_min_latest_zero_and_zero_counts_prunes_everything(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        items = [art("a", base, size=3), art("b", base + timedelta(days=1), size=4)]
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_pinned_overrides_zero_counts_and_floor(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        old_pinned = art("pin", base, size=100, pinned=True)
        new = art("new", base + timedelta(days=5), size=1)
        mid = art("mid", base + timedelta(days=3), size=50)
        plan = plan_retention([old_pinned, new, mid], RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"pin"})
        self.assertEqual(plan.reasons["pin"], ("pinned",))
        self.assertNotIn("pin", names(plan.prune))

    def test_pinned_is_never_in_prune_even_with_aggressive_policy(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        items = [art(f"p{i}", base + timedelta(hours=i), size=1, pinned=(i % 2 == 0)) for i in range(20)]
        plan = plan_retention(items, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=0))
        self.assertTrue(all(not a.pinned for a in plan.prune))
        self.assertEqual(names(plan.keep), {f"p{i}" for i in range(0, 20, 2)})


class ByteReclamationTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_only_pruned(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        items = [
            art("a", base, size=1000),
            art("b", base + timedelta(days=1), size=2000, pinned=True),
            art("c", base + timedelta(days=2), size=4000),
            art("d", base + timedelta(days=3), size=8000),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), {"b", "d"})
        self.assertEqual(plan.reclaimed_bytes, 1000 + 4000)

    def test_reclaimed_zero_when_nothing_pruned(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        items = [art("a", base, size=500)]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_in_prune(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        items = [art(f"x{i}", base + timedelta(days=i), size=i, pinned=(i in (0, 7))) for i in range(30)]
        plan = plan_retention(items, RetentionPolicy(daily=2, weekly=1, monthly=1, min_latest=3))
        newest3 = {f"x{i}" for i in (27, 28, 29)}
        self.assertFalse(names(plan.prune) & {"x0", "x7"})
        self.assertFalse(names(plan.prune) & newest3)
        self.assertEqual(plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune))


class ValidationTests(unittest.TestCase):
    def test_negative_policy_rejected(self):
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self):
        with self.assertRaises(RetentionError):
            art("a", datetime(2024, 1, 1, tzinfo=UTC), size=-1)

    def test_duplicate_names_rejected(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([art("a", base), art("a", base)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
