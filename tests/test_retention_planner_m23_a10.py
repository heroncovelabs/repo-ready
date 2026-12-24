import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_a10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


class TestArtifactValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("", BASE, 1)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", BASE, -1)

    def test_non_utc_aware_timestamp_accepted(self):
        tz = timezone(timedelta(hours=5))
        a = Artifact("a", datetime(2026, 1, 1, 5, tzinfo=tz), 1)
        self.assertEqual(a.created_at.utcoffset(), timedelta(hours=5))


class TestPolicyValidation(unittest.TestCase):
    def test_defaults(self):
        p = RetentionPolicy()
        self.assertEqual((p.hourly, p.daily, p.weekly, p.monthly, p.latest_n), (0, 0, 0, 0, 1))

    def test_negative_count_rejected(self):
        for field in ("hourly", "daily", "weekly", "monthly", "latest_n"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{field: -1})

    def test_non_int_rejected(self):
        with self.assertRaises(TypeError):
            RetentionPolicy(daily=1.5)
        with self.assertRaises(TypeError):
            RetentionPolicy(daily=True)


class TestPlanRetention(unittest.TestCase):
    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan, RetentionPlan())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_hourly_buckets_keep_newest_per_hour(self):
        items = [
            art("h12a", datetime(2026, 12, 24, 12, 30, tzinfo=UTC)),
            art("h12b", datetime(2026, 12, 24, 12, 10, tzinfo=UTC)),
            art("h11", datetime(2026, 12, 24, 11, 20, tzinfo=UTC)),
            art("h10", datetime(2026, 12, 24, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, latest_n=0))
        self.assertEqual(names(plan.keep), {"h12a", "h11"})
        self.assertEqual(names(plan.prune), {"h12b", "h10"})

    def test_daily_buckets_cross_midnight_utc(self):
        items = [
            art("d24", datetime(2026, 12, 24, 0, 5, tzinfo=UTC)),
            art("d23b", datetime(2026, 12, 23, 23, 50, tzinfo=UTC)),
            art("d23a", datetime(2026, 12, 23, 1, 0, tzinfo=UTC)),
            art("d22", datetime(2026, 12, 22, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, latest_n=0))
        self.assertEqual(names(plan.keep), {"d24", "d23b"})
        self.assertEqual(names(plan.prune), {"d23a", "d22"})

    def test_timezone_aware_non_utc_uses_utc_buckets(self):
        plus5 = timezone(timedelta(hours=5))
        # 2026-12-24 02:00 at +05:00 is 2026-12-23 21:00 UTC, the same UTC day
        # as y, so the newer y is the only daily bucket representative.
        items = [
            art("x", datetime(2026, 12, 24, 2, 0, tzinfo=plus5)),
            art("y", datetime(2026, 12, 23, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, latest_n=0))
        self.assertEqual(names(plan.keep), {"y"})
        self.assertEqual(names(plan.prune), {"x"})

    def test_day_boundary_in_utc_not_local(self):
        minus8 = timezone(timedelta(hours=-8))
        # 2026-12-24 20:00 at -08:00 is 2026-12-25 04:00 UTC (a different UTC day).
        items = [
            art("late", datetime(2026, 12, 24, 20, 0, tzinfo=minus8)),
            art("earlier", datetime(2026, 12, 25, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, latest_n=0))
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"earlier"})

    def test_weekly_buckets_use_iso_weeks(self):
        # Monday 2026-12-21 through Sunday 2026-12-27 form one ISO week.
        sunday = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)  # same ISO week as Monday 12-21
        monday_same_week = datetime(2026, 12, 21, 10, 0, tzinfo=UTC)
        prev_week = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
        self.assertEqual(sunday.isocalendar()[1], monday_same_week.isocalendar()[1])
        items = [
            art("sun", sunday),
            art("mon", monday_same_week),
            art("prev", prev_week),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=1, latest_n=0))
        self.assertEqual(names(plan.keep), {"sun"})
        self.assertEqual(names(plan.prune), {"mon", "prev"})

    def test_weekly_year_boundary_uses_iso_year(self):
        # 2027-01-01 (Friday) belongs to ISO week 53 of 2026, the same week as
        # Monday 2026-12-28, so they share one weekly bucket.
        new_year = datetime(2027, 1, 1, 9, 0, tzinfo=UTC)
        dec_28 = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)
        self.assertEqual(new_year.isocalendar()[:2], dec_28.isocalendar()[:2])
        items = [art("new", new_year), art("old", dec_28)]
        plan = plan_retention(items, RetentionPolicy(weekly=1, latest_n=0))
        self.assertEqual(names(plan.keep), {"new"})
        self.assertEqual(names(plan.prune), {"old"})

    def test_monthly_buckets(self):
        items = [
            art("dec2", datetime(2026, 12, 2, tzinfo=UTC)),
            art("dec1", datetime(2026, 12, 1, tzinfo=UTC)),
            art("nov", datetime(2026, 11, 30, 23, 59, tzinfo=UTC)),
            art("oct", datetime(2026, 10, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, latest_n=0))
        self.assertEqual(names(plan.keep), {"dec2", "nov"})
        self.assertEqual(names(plan.prune), {"dec1", "oct"})

    def test_buckets_union(self):
        items = [
            art("n0", BASE),
            art("n1", BASE - timedelta(hours=1)),
            art("n2", BASE - timedelta(days=1)),
            art("n3", BASE - timedelta(days=40)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, daily=2, monthly=2, latest_n=0))
        self.assertEqual(names(plan.keep), {"n0", "n1", "n2", "n3"})
        self.assertEqual(plan.prune, ())

    def test_counts_larger_than_available(self):
        items = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(items, RetentionPolicy(daily=10, latest_n=0))
        self.assertEqual(names(plan.keep), {"a", "b"})

    def test_ties_are_deterministic(self):
        items = [art("b", BASE), art("a", BASE)]
        plan1 = plan_retention(items, RetentionPolicy(daily=1, latest_n=0))
        plan2 = plan_retention(list(reversed(items)), RetentionPolicy(daily=1, latest_n=0))
        self.assertEqual(plan1, plan2)
        self.assertEqual([a.name for a in plan1.keep], ["b"])

    def test_accepts_tuple_input(self):
        plan = plan_retention((art("a", BASE),), RetentionPolicy(latest_n=0))
        self.assertEqual(names(plan.prune), {"a"})


class TestSafetyFloorAndPins(unittest.TestCase):
    def test_zero_counts_keep_latest_n(self):
        items = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(items, RetentionPolicy(latest_n=2))
        self.assertEqual(names(plan.keep), {"a0", "a1"})
        self.assertEqual(names(plan.prune), {"a2", "a3", "a4"})

    def test_default_latest_n_floor_is_one(self):
        items = [art("new", BASE), art("old", BASE - timedelta(days=1))]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})
        self.assertEqual(names(plan.prune), {"old"})

    def test_latest_n_larger_than_input(self):
        items = [art("a", BASE)]
        plan = plan_retention(items, RetentionPolicy(latest_n=10))
        self.assertEqual(names(plan.keep), {"a"})
        self.assertEqual(plan.prune, ())

    def test_pinned_kept_with_zero_counts(self):
        items = [
            art("new", BASE),
            art("old-pinned", BASE - timedelta(days=365), pinned=True),
            art("old", BASE - timedelta(days=366)),
        ]
        plan = plan_retention(items, RetentionPolicy(latest_n=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(names(plan.prune), {"new", "old"})
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_pinned_overrides_all_counts(self):
        items = [art(f"p{i}", BASE - timedelta(days=i), pinned=True) for i in range(4)]
        plan = plan_retention(items, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, latest_n=0))
        self.assertEqual(plan.prune, ())
        self.assertEqual(len(plan.keep), 4)

    def test_bucket_selection_with_pinned_artifact(self):
        # The pinned artifact is kept on its own; bucket selection still keeps
        # only the newest artifact of the newest hour.
        items = [
            art("pinned-hour", BASE, pinned=True),
            art("same-hour", BASE - timedelta(minutes=5)),
            art("prev-hour", BASE - timedelta(hours=1)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=1, latest_n=0))
        self.assertEqual(names(plan.keep), {"pinned-hour"})
        self.assertEqual(names(plan.prune), {"same-hour", "prev-hour"})

    def test_no_pinned_or_floor_artifact_in_prune(self):
        items = [
            art(f"a{i}", BASE - timedelta(hours=i * 7), size=i + 1, pinned=(i % 3 == 0))
            for i in range(20)
        ]
        policy = RetentionPolicy(hourly=1, daily=0, weekly=0, monthly=0, latest_n=3)
        plan = plan_retention(items, policy)
        pruned = names(plan.prune)
        for a in items:
            if a.pinned:
                self.assertNotIn(a.name, pruned)
        newest3 = {"a0", "a1", "a2"}
        self.assertTrue(newest3.isdisjoint(pruned))
        self.assertEqual(names(plan.keep) | pruned, names(items))
        self.assertEqual(names(plan.keep) & pruned, set())


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        items = [
            art("keep", BASE, size=100),
            art("prune1", BASE - timedelta(days=1), size=250),
            art("pinned", BASE - timedelta(days=2), size=1000, pinned=True),
            art("prune2", BASE - timedelta(days=3), size=5),
        ]
        plan = plan_retention(items, RetentionPolicy(latest_n=1))
        self.assertEqual(plan.reclaimed_bytes, 255)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self):
        items = [art("a", BASE, size=42)]
        plan = plan_retention(items, RetentionPolicy(latest_n=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_size_artifacts(self):
        items = [art("a", BASE, size=0), art("b", BASE - timedelta(days=1), size=0)]
        plan = plan_retention(items, RetentionPolicy(latest_n=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(names(plan.prune), {"b"})


if __name__ == "__main__":
    unittest.main()
