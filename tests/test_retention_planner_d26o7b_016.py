import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_016 import (
    Artifact,
    RetentionError,
    RetentionPolicy,
    plan_retention,
    reclaimed_bytes,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(items) -> set[str]:
    return {a.name for a in items}


class ClassificationTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            art("h10a", utc(2024, 5, 1, 10, 5)),
            art("h10b", utc(2024, 5, 1, 10, 40)),
            art("h09", utc(2024, 5, 1, 9, 30)),
            art("h08", utc(2024, 5, 1, 8, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h10b", "h09"})
        self.assertEqual(names(plan.prune), {"h10a", "h08"})

    def test_daily_keeps_newest_per_day(self):
        arts = [
            art("d3", utc(2024, 5, 3, 1)),
            art("d2a", utc(2024, 5, 2, 1)),
            art("d2b", utc(2024, 5, 2, 23)),
            art("d1", utc(2024, 5, 1, 12)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"d3", "d2b"})

    def test_weekly_keeps_newest_per_iso_week(self):
        # 2024-05-06 is Monday, 2024-05-12 is Sunday of the same ISO week.
        arts = [
            art("w2-sun", utc(2024, 5, 12, 20)),
            art("w2-mon", utc(2024, 5, 6, 8)),
            art("w1-sun", utc(2024, 5, 5, 20)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"w2-sun", "w1-sun"})
        self.assertEqual(names(plan.prune), {"w2-mon"})

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("jun", utc(2024, 6, 2)),
            art("may-late", utc(2024, 5, 31, 22)),
            art("may-early", utc(2024, 5, 1, 1)),
            art("apr", utc(2024, 4, 30, 23)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jun", "may-late"})
        self.assertEqual(names(plan.prune), {"may-early", "apr"})

    def test_granularities_combine(self):
        arts = [art(f"a{i}", utc(2024, 5, 1) - timedelta(days=i)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, weekly=1, min_latest=0))
        # Three newest days, plus the newest artifact of the newest ISO week (already kept).
        self.assertEqual(names(plan.keep), {"a0", "a1", "a2"})


class BucketBoundaryTests(unittest.TestCase):
    def test_midnight_utc_starts_new_day(self):
        arts = [art("late", utc(2024, 5, 2, 23, 59, 59)), art("early", utc(2024, 5, 2, 0, 0, 0))]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        # Same day -> only the newest survives.
        self.assertEqual(names(plan.keep), {"late"})

    def test_hour_boundary(self):
        arts = [art("h1", utc(2024, 5, 2, 10, 59, 59)), art("h2", utc(2024, 5, 2, 11, 0, 0))]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"h1", "h2"})

    def test_iso_week_crosses_year_boundary(self):
        # 2024-12-30 (Mon) and 2025-01-05 (Sun) share ISO week 2025-W01.
        arts = [art("sun", utc(2025, 1, 5, 12)), art("mon", utc(2024, 12, 30, 12))]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"sun"})

    def test_month_boundary_year_rollover(self):
        arts = [art("jan", utc(2025, 1, 1)), art("dec", utc(2024, 12, 31, 23, 59))]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"jan", "dec"})


class TimezoneTests(unittest.TestCase):
    def test_non_utc_offset_is_bucketed_in_utc(self):
        plus5 = timezone(timedelta(hours=5))
        # 2024-05-02 02:00 at +05:00 is 2024-05-01 21:00 UTC -> UTC day 1.
        a = art("offset", datetime(2024, 5, 2, 2, 0, tzinfo=plus5))
        b = art("utc-day2", utc(2024, 5, 2, 1, 0))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"utc-day2", "offset"})
        plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"utc-day2"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(RetentionError):
            Artifact("naive", datetime(2024, 5, 1, 12))

    def test_ordering_uses_absolute_time(self):
        plus1 = timezone(timedelta(hours=1))
        # 12:30+01:00 is 11:30 UTC, which is newer than 11:00 UTC.
        a = art("plus1", datetime(2024, 5, 1, 12, 30, tzinfo=plus1))
        b = art("utc", utc(2024, 5, 1, 11, 0))
        plan = plan_retention([a, b], RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"plus1"})


class PinAndFloorTests(unittest.TestCase):
    def test_pinned_artifact_kept_with_zero_counts(self):
        arts = [art("old-pinned", utc(2020, 1, 1), pinned=True), art("new", utc(2024, 1, 1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(names(plan.prune), {"new"})

    def test_pins_by_name_override_counts(self):
        arts = [art("a", utc(2024, 5, 3)), art("b", utc(2024, 5, 2)), art("c", utc(2024, 5, 1))]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0), pins=["c"])
        self.assertEqual(names(plan.keep), {"a", "c"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_pinned_newest_bucket_uses_its_quota_slot(self):
        arts = [art("p", utc(2024, 5, 3), pinned=True), art("a", utc(2024, 5, 2)), art("b", utc(2024, 5, 1))]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), {"p"})
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_older_pin_does_not_consume_quota_slot(self):
        arts = [art("a", utc(2024, 5, 3)), art("p", utc(2024, 5, 1), pinned=True), art("b", utc(2024, 5, 2))]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b", "p"})
        self.assertEqual(names(plan.prune), set())

    def test_min_latest_floor_with_zero_counts(self):
        arts = [art(f"x{i}", utc(2024, 5, 10) - timedelta(days=i)) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"x0", "x1"})
        self.assertEqual(len(plan.prune), 4)

    def test_all_zero_policy_keeps_floor_default(self):
        arts = [art(f"x{i}", utc(2024, 5, 10) - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(len(plan.keep), 3)

    def test_min_latest_larger_than_input(self):
        arts = [art("only", utc(2024, 5, 1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=5))
        self.assertEqual(names(plan.keep), {"only"})
        self.assertEqual(plan.prune, ())

    def test_protected_never_marked_for_deletion(self):
        arts = [
            art("pinned-flag", utc(2019, 1, 1), pinned=True),
            art("named-pin", utc(2019, 2, 1)),
            art("free", utc(2019, 3, 1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(), pins=["named-pin"])
        self.assertTrue(names(plan.prune).isdisjoint({"pinned-flag", "named-pin"}))
        self.assertEqual(plan.protected, frozenset({"pinned-flag", "named-pin"}))

    def test_pinned_protection_is_checked_even_if_pruned_list_is_forced(self):
        from repo_ready.retention_planner_d26o7b_016 import RetentionPlan

        pinned = art("p", utc(2024, 1, 1), pinned=True)
        with self.assertRaises(RetentionError):
            RetentionPlan(keep=(), prune=(pinned,), reclaimed_bytes=100)


class ReclaimedBytesTests(unittest.TestCase):
    def test_reclaimed_equals_pruned_sizes_only(self):
        arts = [
            art("keep-new", utc(2024, 5, 3), size=1000),
            art("prune-a", utc(2024, 5, 2), size=250),
            art("prune-b", utc(2024, 5, 1), size=750),
            art("pinned-old", utc(2020, 1, 1), size=5000, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(reclaimed_bytes(plan.prune), 1000)

    def test_zero_when_nothing_pruned(self):
        arts = [art("a", utc(2024, 5, 1), size=42)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(RetentionError):
            art("bad", utc(2024, 1, 1), size=-1)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_policy_rejected(self):
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)


if __name__ == "__main__":
    unittest.main()
