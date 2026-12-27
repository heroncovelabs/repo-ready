import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_202 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


class TestBucketClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
        arts = [
            art("h12a", base + timedelta(minutes=5)),
            art("h12b", base + timedelta(minutes=50)),
            art("h11", base - timedelta(hours=1)),
            art("h10", base - timedelta(hours=2)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), {"h12b", "h11"})
        self.assertEqual(names(plan.prune), {"h12a", "h10"})

    def test_daily_bucket_boundary_at_utc_midnight(self):
        arts = [
            art("day1_2359", datetime(2024, 3, 9, 23, 59, 59, tzinfo=UTC)),
            art("day2_0000", datetime(2024, 3, 10, 0, 0, 0, tzinfo=UTC)),
            art("day2_2359", datetime(2024, 3, 10, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), {"day2_2359", "day1_2359"})
        self.assertEqual(names(plan.prune), {"day2_0000"})

    def test_weekly_uses_iso_week_boundary(self):
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 is Monday (week 11).
        arts = [
            art("sun_w10", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
            art("mon_w11", datetime(2024, 3, 11, 0, 30, tzinfo=UTC)),
            art("mon_w11_late", datetime(2024, 3, 11, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(names(plan.keep), {"mon_w11_late"})
        plan = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), {"mon_w11_late", "sun_w10"})

    def test_monthly_bucket_boundary_at_month_end(self):
        arts = [
            art("feb29", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("mar1", datetime(2024, 3, 1, 0, 1, tzinfo=UTC)),
            art("feb1", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), {"mar1", "feb29"})
        self.assertEqual(names(plan.prune), {"feb1"})

    def test_timezone_aware_non_utc_is_normalised(self):
        plus2 = timezone(timedelta(hours=2))
        # 2024-03-10 01:30 at UTC+2 is 2024-03-09 23:30 UTC -> day of the 9th.
        a = art("local", datetime(2024, 3, 10, 1, 30, tzinfo=plus2))
        b = art("utc10", datetime(2024, 3, 10, 0, 10, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), {"utc10", "local"})
        plan = plan_retention([a, b], RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), {"utc10"})

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 1, 1, 0, 0))

    def test_duplicate_names_rejected(self):
        ts = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts)], RetentionPolicy(daily=1))

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(hourly=-1)


class TestPinnedAndFloor(unittest.TestCase):
    def setUp(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        self.arts = [art(f"a{i}", base - timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_prune_everything_unprotected(self):
        plan = plan_retention(self.arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), set())
        self.assertEqual(len(plan.prune), 6)

    def test_zero_counts_still_keep_min_latest_floor(self):
        plan = plan_retention(self.arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a0", "a1"})
        self.assertEqual(plan.decisions[0].reasons, ("min_latest",))

    def test_pinned_kept_with_zero_counts(self):
        arts = [art("old_pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True), *self.arts]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertIn("old_pin", names(plan.keep))
        self.assertNotIn("old_pin", names(plan.prune))

    def test_pinned_overrides_bucket_pruning(self):
        pinned = art("a5", self.arts[5].created_at, size=60, pinned=True)
        arts = self.arts[:5] + [pinned]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertIn("a5", names(plan.keep))
        self.assertIn("pinned", plan.decisions[-1].reasons)

    def test_floor_protects_even_when_buckets_would_drop(self):
        base = datetime(2024, 5, 1, tzinfo=UTC)
        arts = [art("n1", base), art("n2", base - timedelta(minutes=1))]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=2))
        self.assertEqual(names(plan.keep), {"n1", "n2"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_detects_pinned_deletion(self):
        pinned = art("p", datetime(2024, 1, 1, tzinfo=UTC), size=5, pinned=True)
        from repo_ready.retention_planner_d27o10c_202 import RetentionDecision, RetentionPlan

        bad = RetentionPlan(
            decisions=(RetentionDecision(pinned, False, ()),),
            keep=(),
            prune=(pinned,),
            reclaimed_bytes=5,
        )
        with self.assertRaises(AssertionError):
            verify_plan(bad, [pinned])

    def test_verify_plan_detects_floor_deletion(self):
        a = art("f", datetime(2024, 1, 1, tzinfo=UTC), size=5)
        from repo_ready.retention_planner_d27o10c_202 import RetentionDecision, RetentionPlan

        bad = RetentionPlan(
            decisions=(RetentionDecision(a, False, ("min_latest",)),),
            keep=(),
            prune=(a,),
            reclaimed_bytes=5,
        )
        with self.assertRaises(AssertionError):
            verify_plan(bad, [a])

    def test_verify_plan_detects_wrong_byte_count(self):
        a = art("w", datetime(2024, 1, 1, tzinfo=UTC), size=7)
        from repo_ready.retention_planner_d27o10c_202 import RetentionDecision, RetentionPlan

        bad = RetentionPlan(
            decisions=(RetentionDecision(a, False, ()),),
            keep=(),
            prune=(a,),
            reclaimed_bytes=0,
        )
        with self.assertRaises(AssertionError):
            verify_plan(bad, [a])


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_prune_set_only(self):
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [
            art("keep1", base, size=1000),
            art("prune1", base - timedelta(days=1), size=250),
            art("prune2", base - timedelta(days=2), size=750),
            art("pinned_old", base - timedelta(days=3), size=10_000, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), {"keep1", "pinned_old"})
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_zero_size_and_nothing_to_prune(self):
        base = datetime(2024, 6, 1, tzinfo=UTC)
        plan = plan_retention([art("only", base, size=0)], RetentionPolicy(daily=1))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("neg", datetime(2024, 1, 1, tzinfo=UTC), size=-1)

    def test_no_pinned_or_floor_artifact_in_prune_set(self):
        base = datetime(2024, 6, 1, tzinfo=UTC)
        arts = [art(f"x{i}", base - timedelta(hours=i), size=i + 1, pinned=(i % 4 == 3)) for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=1, min_latest=3))
        pruned = names(plan.prune)
        for a in arts:
            if a.pinned:
                self.assertNotIn(a.name, pruned)
        self.assertFalse({"x0", "x1", "x2"} & pruned)
        self.assertEqual(plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune))


if __name__ == "__main__":
    unittest.main()
