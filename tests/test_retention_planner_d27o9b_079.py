import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_079 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=100):
    return Artifact(name=name, created_at=when, size_bytes=size)


def names(arts):
    return {a.name for a in arts}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_recent_hour(self):
        arts = [
            art("h0a", datetime(2024, 3, 15, 12, 30, tzinfo=UTC)),
            art("h0b", datetime(2024, 3, 15, 12, 5, tzinfo=UTC)),  # same hour as h0a
            art("h1", datetime(2024, 3, 15, 11, 40, tzinfo=UTC)),
            art("h2", datetime(2024, 3, 15, 10, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h0a", "h1"})
        self.assertEqual(names(plan.prune), {"h0b", "h2"})

    def test_daily_keeps_newest_per_recent_day(self):
        arts = [
            art("d0", BASE),
            art("d0-early", datetime(2024, 3, 15, 0, 5, tzinfo=UTC)),
            art("d1", datetime(2024, 3, 14, 23, 59, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 13, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d0", "d1"})

    def test_weekly_uses_iso_weeks(self):
        # 2024-03-11 is a Monday (ISO week 10); 2024-03-17 is Sunday of same week.
        arts = [
            art("w10-sun", datetime(2024, 3, 17, 9, 0, tzinfo=UTC)),
            art("w10-mon", datetime(2024, 3, 11, 9, 0, tzinfo=UTC)),
            art("w9", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"w10-sun"})
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"w10-sun", "w9"})

    def test_monthly_keeps_newest_per_recent_month(self):
        arts = [
            art("mar", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 31, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb"})
        self.assertEqual(names(plan.prune), {"jan"})

    def test_tiers_union(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2"})
        # a0..a4 are ISO week 11 (Mon Mar 11 .. Fri Mar 15); a5 (Sun Mar 10) is week 10.
        plan = plan_retention(arts, RetentionPolicy(daily=2, weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a0", "a1", "a5"})

    def test_reasons_record_why_kept(self):
        arts = [art("new", BASE), art("old", BASE - timedelta(days=40))]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan.reasons["new"], ("monthly",))
        self.assertEqual(plan.reasons["old"], ("monthly",))


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_normalised_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        a = art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))
        self.assertEqual(a.created_at.hour, 23)
        self.assertEqual(a.created_at.day, 14)

    def test_bucket_uses_utc_day_not_local_day(self):
        plus_two = timezone(timedelta(hours=2))
        # 01:30 local +02:00 on Mar 15 is Mar 14 23:30 UTC.
        local = art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two))
        later = art("later", datetime(2024, 3, 14, 22, 0, tzinfo=UTC))
        plan = plan_retention([local, later], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"local"})
        self.assertEqual(names(plan.prune), {"later"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 3, 15, 12, 0))


class TestBoundaries(unittest.TestCase):
    def test_hour_boundary_is_exclusive_at_top_of_hour(self):
        arts = [
            art("x", datetime(2024, 3, 15, 12, 59, 59, tzinfo=UTC)),
            art("y", datetime(2024, 3, 15, 12, 0, 0, tzinfo=UTC)),
            art("z", datetime(2024, 3, 15, 11, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"x", "z"})
        self.assertEqual(names(plan.prune), {"y"})

    def test_day_boundary_midnight_utc(self):
        arts = [
            art("end", datetime(2024, 3, 15, 23, 59, 59, tzinfo=UTC)),
            art("start", datetime(2024, 3, 15, 0, 0, 0, tzinfo=UTC)),
            art("prev", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"end", "prev"})
        self.assertEqual(names(plan.prune), {"start"})

    def test_year_boundary_iso_week(self):
        # 2025-01-01 belongs to ISO week 2025-W01; 2024-12-30 to 2025-W01 too.
        arts = [
            art("jan1", datetime(2025, 1, 1, 0, 30, tzinfo=UTC)),
            art("dec30", datetime(2024, 12, 30, 10, 0, tzinfo=UTC)),
            art("dec29", datetime(2024, 12, 29, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan1"})
        self.assertEqual(names(plan.prune), {"dec30", "dec29"})

    def test_month_boundary_december_to_january(self):
        arts = [
            art("jan", datetime(2025, 1, 1, tzinfo=UTC)),
            art("dec", datetime(2024, 12, 31, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan", "dec"})


class TestPinsAndFloor(unittest.TestCase):
    def test_pinned_survives_zero_counts(self):
        arts = [art("p", BASE - timedelta(days=400)), art("q", BASE)]
        policy = RetentionPolicy(min_latest=0, pinned=frozenset({"p"}))
        plan = plan_retention(arts, policy)
        self.assertEqual(names(plan.keep), {"p"})
        self.assertEqual(names(plan.prune), {"q"})
        self.assertIn("p", plan.protected)

    def test_min_latest_floor_survives_zero_counts(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i * 60)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a0", "a1"})
        self.assertEqual(plan.reasons["a0"], ("latest",))
        self.assertEqual(names(plan.prune), {"a2", "a3", "a4"})

    def test_floor_default_protects_three(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i * 60)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2"})

    def test_pinned_and_latest_reasons_combined(self):
        arts = [art("new", BASE), art("old", BASE - timedelta(days=90))]
        policy = RetentionPolicy(min_latest=1, pinned=frozenset({"new"}))
        plan = plan_retention(arts, policy)
        self.assertEqual(plan.reasons["new"], ("latest", "pinned"))

    def test_pin_of_unknown_name_is_ignored(self):
        arts = [art("only", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0, pinned=frozenset({"ghost"})))
        self.assertEqual(names(plan.keep), set())
        self.assertEqual(names(plan.prune), {"only"})

    def test_verify_plan_rejects_pinned_prune(self):
        arts = [art("p", BASE - timedelta(days=5)), art("q", BASE)]
        policy = RetentionPolicy(min_latest=0, pinned=frozenset({"p"}))
        plan = plan_retention(arts, policy)
        # Forge a bad plan that prunes the pinned artifact.
        from dataclasses import replace

        bad = replace(plan, prune=(arts[0],), keep=(arts[1],))
        with self.assertRaises(AssertionError):
            verify_plan(bad, policy)

    def test_negative_counts_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            art("keep", BASE, size=1000),
            art("gone1", BASE - timedelta(days=100), size=250),
            art("gone2", BASE - timedelta(days=200), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self):
        arts = [art("a", BASE, size=5), art("b", BASE - timedelta(days=1), size=7)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_pinned_bytes_not_reclaimed(self):
        arts = [
            art("new", BASE, size=10),
            art("pinned-old", BASE - timedelta(days=300), size=4096),
            art("old", BASE - timedelta(days=301), size=512),
        ]
        policy = RetentionPolicy(min_latest=1, pinned=frozenset({"pinned-old"}))
        plan = plan_retention(arts, policy)
        self.assertEqual(plan.reclaimed_bytes, 512)
        self.assertNotIn("pinned-old", names(plan.prune))

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", BASE, size=-1)


if __name__ == "__main__":
    unittest.main()
