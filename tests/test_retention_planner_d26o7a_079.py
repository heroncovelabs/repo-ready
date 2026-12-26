import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_079 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, when, size=10):
    return Artifact(name=name, created_at=when, size_bytes=size)


def names(artifacts):
    return {a.name for a in artifacts}


class TimestampTests(unittest.TestCase):
    def test_aware_non_utc_timestamp_normalised_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        a = art("a", datetime(2024, 3, 1, 14, 30, tzinfo=plus_two))
        self.assertEqual(a.created_at, datetime(2024, 3, 1, 12, 30, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 3, 1, 12, 0))

    def test_timezone_shift_moves_bucket(self):
        # 23:30 at UTC-5 is 04:30 UTC the next day, so it belongs to that UTC day.
        minus_five = timezone(timedelta(hours=-5))
        late = art("late", datetime(2024, 3, 1, 23, 30, tzinfo=minus_five))
        early = art("early", datetime(2024, 3, 2, 1, 0, tzinfo=UTC))
        plan = plan_retention([late, early], RetentionPolicy(daily=1, latest_n=0))
        # late is 2024-03-02 04:30 UTC, so it is the newer of the two same-day artifacts.
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})


class BucketBoundaryTests(unittest.TestCase):
    def test_hourly_boundary_keeps_newest_per_hour(self):
        arts = [
            art("h10a", datetime(2024, 1, 1, 10, 0, tzinfo=UTC)),
            art("h10b", datetime(2024, 1, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11", datetime(2024, 1, 1, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_n=0))
        self.assertEqual(names(plan.keep), {"h10b", "h11"})
        self.assertEqual(names(plan.prune), {"h10a"})

    def test_daily_boundary_midnight_is_new_day(self):
        arts = [
            art("d1_2359", datetime(2024, 1, 1, 23, 59, tzinfo=UTC)),
            art("d2_0000", datetime(2024, 1, 2, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_n=0))
        self.assertEqual(names(plan.keep), {"d1_2359", "d2_0000"})
        self.assertEqual(plan.prune, ())

    def test_weekly_uses_iso_week_across_year_boundary(self):
        # 2024-12-29 (Sunday) is ISO week 2024-W52; 2024-12-30 starts W01 of 2025.
        arts = [
            art("sun", datetime(2024, 12, 29, 12, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 12, 30, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_n=0))
        self.assertEqual(names(plan.keep), {"sun", "mon"})
        plan = plan_retention(arts, RetentionPolicy(weekly=1, latest_n=0))
        self.assertEqual(names(plan.keep), {"mon"})

    def test_monthly_boundary_month_end_vs_month_start(self):
        arts = [
            art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_n=0))
        self.assertEqual(names(plan.keep), {"jan31", "feb1"})
        plan = plan_retention(arts, RetentionPolicy(monthly=1, latest_n=0))
        self.assertEqual(names(plan.keep), {"feb1"})

    def test_counts_limit_distinct_buckets_not_artifacts(self):
        arts = [art(f"h{i:02d}", datetime(2024, 1, 1, i, 0, tzinfo=UTC)) for i in range(5)]
        arts.append(art("h04b", datetime(2024, 1, 1, 4, 30, tzinfo=UTC)))
        plan = plan_retention(arts, RetentionPolicy(hourly=3, latest_n=0))
        self.assertEqual(names(plan.keep), {"h04b", "h03", "h02"})

    def test_equal_timestamps_tie_broken_by_name_deterministically(self):
        t = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        arts = [art("b", t), art("a", t)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, latest_n=0))
        self.assertEqual(names(plan.keep), {"b"})

    def test_union_of_rules_keeps_artifact_once(self):
        arts = [art(f"x{i}", datetime(2024, 1, 1 + i, 12, 0, tzinfo=UTC)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, monthly=1, latest_n=0))
        self.assertEqual([a.name for a in plan.keep], ["x3", "x2"])
        self.assertEqual(len(plan.keep) + len(plan.prune), len(arts))


class ClassificationTests(unittest.TestCase):
    def test_keep_and_prune_are_newest_first_and_disjoint(self):
        arts = [art(f"d{i}", datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_n=1))
        self.assertEqual([a.name for a in plan.keep], ["d4", "d3"])
        self.assertEqual([a.name for a in plan.prune], ["d2", "d1", "d0"])
        self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_duplicate_names_rejected(self):
        t = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", t), art("a", t)], RetentionPolicy())

    def test_negative_counts_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_empty_input_yields_empty_plan(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class PinAndFloorTests(unittest.TestCase):
    def setUp(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        self.arts = [art(f"a{i}", base + timedelta(days=i), size=100 * (i + 1)) for i in range(6)]

    def test_zero_counts_still_keep_latest_n_floor(self):
        plan = plan_retention(self.arts, RetentionPolicy(latest_n=3))
        self.assertEqual(names(plan.keep), {"a5", "a4", "a3"})
        self.assertEqual(plan.protected, {"a5", "a4", "a3"})

    def test_all_zero_policy_keeps_only_floor_of_one_by_default(self):
        plan = plan_retention(self.arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a5"})

    def test_latest_n_zero_with_zero_counts_prunes_everything(self):
        plan = plan_retention(self.arts, RetentionPolicy(latest_n=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 6)

    def test_pinned_old_artifact_survives_zero_counts(self):
        plan = plan_retention(self.arts, RetentionPolicy(latest_n=0), pinned=["a0"])
        self.assertEqual(names(plan.keep), {"a0"})
        self.assertNotIn("a0", names(plan.prune))

    def test_pinned_overrides_counts_and_floor_interaction(self):
        plan = plan_retention(self.arts, RetentionPolicy(daily=1, latest_n=1), pinned=["a1", "a2"])
        self.assertIn("a1", names(plan.keep))
        self.assertIn("a2", names(plan.keep))
        self.assertIn("a5", names(plan.keep))

    def test_unknown_pin_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention(self.arts, RetentionPolicy(), pinned=["nope"])

    def test_no_pinned_or_protected_artifact_is_pruned(self):
        pins = ["a0", "a3"]
        plan = plan_retention(self.arts, RetentionPolicy(hourly=0, daily=1, latest_n=2), pinned=pins)
        pruned = names(plan.prune)
        self.assertFalse(pruned & set(pins))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(pruned & {"a4", "a5"})


class ByteReclamationTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes_only(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [
            art("old1", base, size=1000),
            art("old2", base + timedelta(days=1), size=2000),
            art("new", base + timedelta(days=2), size=5000),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_n=1))
        self.assertEqual(plan.reclaimed_bytes, 3000)

    def test_pinned_bytes_not_counted_as_reclaimed(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        arts = [art("p", base, size=700), art("q", base + timedelta(days=1), size=300)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=1), pinned=["p"])
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_zero_size_and_negative_size(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        plan = plan_retention(
            [art("a", base, size=0), art("b", base + timedelta(days=1), size=0)],
            RetentionPolicy(latest_n=1),
        )
        self.assertEqual(plan.reclaimed_bytes, 0)
        with self.assertRaises(ValueError):
            art("bad", base, size=-1)


if __name__ == "__main__":
    unittest.main()
