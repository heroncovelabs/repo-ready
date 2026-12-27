import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_066 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)


def art(name, when, size=100):
    return Artifact(name=name, created_at=when, size_bytes=size)


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_recent_hour(self):
        arts = [
            art("a", datetime(2024, 3, 10, 10, 5, tzinfo=UTC)),
            art("b", datetime(2024, 3, 10, 10, 50, tzinfo=UTC)),
            art("c", datetime(2024, 3, 10, 11, 1, tzinfo=UTC)),
            art("d", datetime(2024, 3, 10, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_n=0))
        self.assertEqual(plan.keep_names, ("b", "c"))
        self.assertEqual(plan.prune_names, ("d", "a"))

    def test_daily_keeps_newest_per_recent_day(self):
        arts = [
            art("d1a", datetime(2024, 3, 9, 1, tzinfo=UTC)),
            art("d1b", datetime(2024, 3, 9, 22, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 10, 3, tzinfo=UTC)),
            art("d0", datetime(2024, 3, 8, 3, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_n=0))
        self.assertEqual(plan.keep_names, ("d1b", "d2"))

    def test_weekly_uses_iso_weeks_starting_monday(self):
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 is Monday (week 11).
        arts = [
            art("sun_w10", datetime(2024, 3, 10, 23, tzinfo=UTC)),
            art("mon_w11", datetime(2024, 3, 11, 0, 1, tzinfo=UTC)),
            art("mon_w11_late", datetime(2024, 3, 17, 23, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_n=0))
        self.assertEqual(plan.keep_names, ("sun_w10", "mon_w11_late"))

    def test_monthly_keeps_newest_per_recent_month(self):
        arts = [
            art("jan", datetime(2024, 1, 31, 23, tzinfo=UTC)),
            art("feb1", datetime(2024, 2, 1, 0, tzinfo=UTC)),
            art("feb2", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("mar", datetime(2024, 3, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_n=0))
        self.assertEqual(plan.keep_names, ("feb2", "mar"))

    def test_union_of_all_gfs_rules(self):
        arts = [art(f"h{i}", BASE - timedelta(days=i * 40)) for i in range(6)]
        policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=3, latest_n=0)
        plan = plan_retention(arts, policy)
        self.assertEqual(plan.keep_names, ("h2", "h1", "h0"))

    def test_empty_input_gives_empty_plan(self):
        plan = plan_retention([], RetentionPolicy(daily=3, latest_n=2))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_result_independent_of_input_order(self):
        arts = [art(f"x{i}", BASE - timedelta(hours=i * 7)) for i in range(10)]
        policy = RetentionPolicy(hourly=3, daily=2, latest_n=1)
        self.assertEqual(
            plan_retention(arts, policy),
            plan_retention(list(reversed(arts)), policy),
        )


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_bucketed_in_utc(self):
        plus_nine = timezone(timedelta(hours=9))
        # 2024-03-10 08:30 at +09:00 is 2024-03-09 23:30 UTC.
        a = art("tokyo", datetime(2024, 3, 10, 8, 30, tzinfo=plus_nine))
        self.assertEqual(a.created_at, datetime(2024, 3, 9, 23, 30, tzinfo=UTC))
        b = art("utc_day", datetime(2024, 3, 9, 20, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, latest_n=0))
        # Same UTC day, so only the newer (23:30 UTC) survives.
        self.assertEqual(plan.keep_names, ("tokyo",))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 3, 10, 12))

    def test_timestamps_normalised_to_utc(self):
        minus_five = timezone(timedelta(hours=-5))
        a = art("x", datetime(2024, 3, 10, 7, tzinfo=minus_five))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))
        self.assertEqual(a.created_at.hour, 12)


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_last_second_vs_next_hour(self):
        arts = [
            art("end", datetime(2024, 3, 10, 10, 59, 59, tzinfo=UTC)),
            art("start", datetime(2024, 3, 10, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_n=0))
        self.assertEqual(plan.keep_names, ("end", "start"))
        plan = plan_retention(arts, RetentionPolicy(hourly=1, latest_n=0))
        self.assertEqual(plan.keep_names, ("start",))

    def test_day_boundary_midnight(self):
        arts = [
            art("late", datetime(2024, 3, 10, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2024, 3, 11, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_n=0))
        self.assertEqual(plan.keep_names, ("midnight",))
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_n=0))
        self.assertEqual(plan.keep_names, ("late", "midnight"))

    def test_week_boundary_sunday_to_monday(self):
        arts = [
            art("sun", datetime(2024, 3, 17, 23, 59, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 18, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, latest_n=0))
        self.assertEqual(plan.keep_names, ("mon",))

    def test_year_boundary_iso_week(self):
        # 2024-12-30 is ISO week 1 of 2025; it must not share a bucket with 2024-12-23.
        arts = [
            art("w52", datetime(2024, 12, 23, 12, tzinfo=UTC)),
            art("w1_2025", datetime(2024, 12, 30, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_n=0))
        self.assertEqual(plan.keep_names, ("w52", "w1_2025"))

    def test_month_boundary_december_to_january(self):
        arts = [
            art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=1, latest_n=0))
        self.assertEqual(plan.keep_names, ("jan",))


class TestProtection(unittest.TestCase):
    def test_zero_counts_still_keep_latest_n(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=2))
        self.assertEqual(plan.keep_names, ("a1", "a0"))
        self.assertEqual(plan.protected, frozenset({"a0", "a1"}))

    def test_zero_counts_and_zero_latest_n_prunes_everything(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(latest_n=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune_names, ("b", "a"))

    def test_latest_n_larger_than_input_keeps_all(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(latest_n=10))
        self.assertEqual(plan.prune, ())

    def test_pinned_artifact_kept_with_zero_retention(self):
        arts = [art("old", BASE - timedelta(days=400)), art("new", BASE)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=1), pinned=["old"])
        self.assertIn("old", plan.keep_names)
        self.assertEqual(plan.prune_names, ())

    def test_pinned_artifact_never_in_prune_even_if_gfs_excludes_it(self):
        arts = [art(f"p{i}", BASE - timedelta(days=i * 10)) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_n=0), pinned={"p5"})
        self.assertIn("p5", plan.keep_names)
        self.assertNotIn("p5", plan.prune_names)

    def test_pinned_does_not_consume_gfs_slot(self):
        arts = [
            art("pinned_new", datetime(2024, 3, 10, 12, tzinfo=UTC)),
            art("unpinned", datetime(2024, 3, 9, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest_n=0), pinned={"pinned_new"})
        self.assertEqual(plan.keep_names, ("unpinned", "pinned_new"))

    def test_unknown_pin_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE)], RetentionPolicy(), pinned={"ghost"})

    def test_plan_rejects_protected_artifact_marked_for_deletion(self):
        a = art("a", BASE, 10)
        with self.assertRaises(ValueError):
            RetentionPlan(
                keep=(),
                prune=(a,),
                protected=frozenset({"a"}),
                reclaimed_bytes=10,
            )

    def test_plan_rejects_artifact_both_kept_and_pruned(self):
        a = art("a", BASE, 10)
        with self.assertRaises(ValueError):
            RetentionPlan(keep=(a,), prune=(a,), reclaimed_bytes=10)

    def test_no_pinned_or_floor_artifact_ever_pruned(self):
        arts = [art(f"n{i}", BASE - timedelta(hours=i * 3), size=i + 1) for i in range(30)]
        pins = {"n7", "n19", "n29"}
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, latest_n=3),
            RetentionPolicy(latest_n=30),
        ):
            with self.subTest(policy=policy):
                plan = plan_retention(arts, policy, pinned=pins)
                self.assertTrue(pins.issubset(plan.keep_names))
                self.assertTrue(plan.protected.isdisjoint(plan.prune_names))

    def test_invalid_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(latest_n=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes_only(self):
        arts = [
            art("keep", BASE, size=1000),
            art("p1", BASE - timedelta(days=1), size=250),
            art("p2", BASE - timedelta(days=2), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_n=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.keep_names, ("keep",))

    def test_pinned_bytes_not_reclaimed(self):
        arts = [
            art("big_pinned", BASE - timedelta(days=9), size=5000),
            art("new", BASE, size=10),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_n=1), pinned={"big_pinned"})
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_size_artifacts_reclaim_nothing(self):
        arts = [art("a", BASE, 0), art("b", BASE - timedelta(days=1), 0)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=0))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(len(plan.prune), 2)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("a", BASE, -1)

    def test_reclaimed_bytes_matches_prune_total_for_gfs_mix(self):
        arts = [art(f"g{i}", BASE - timedelta(hours=i * 5), size=(i + 1) * 11) for i in range(40)]
        plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=3, latest_n=2))
        self.assertEqual(plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune))
        self.assertEqual(len(plan.keep) + len(plan.prune), len(arts))


if __name__ == "__main__":
    unittest.main()
