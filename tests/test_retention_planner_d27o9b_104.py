import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_104 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 13, 12, 0, tzinfo=UTC)  # a Wednesday


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, timestamp=ts, size_bytes=size, pinned=pinned)


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_recent_hour(self):
        arts = [
            art("h12a", datetime(2024, 3, 13, 12, 45, tzinfo=UTC)),
            art("h12b", datetime(2024, 3, 13, 12, 10, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 13, 11, 30, tzinfo=UTC)),
            art("h10", datetime(2024, 3, 13, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_n=0))
        self.assertEqual(plan.keep, ("h12a", "h11"))
        self.assertEqual(plan.prune, ("h12b", "h10"))

    def test_daily_keeps_newest_per_recent_day(self):
        arts = [
            art("d13", BASE),
            art("d13early", datetime(2024, 3, 13, 1, tzinfo=UTC)),
            art("d12", datetime(2024, 3, 12, 23, tzinfo=UTC)),
            art("d11", datetime(2024, 3, 11, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest_n=0))
        self.assertEqual(plan.keep, ("d13", "d12"))
        self.assertEqual(plan.prune, ("d13early", "d11"))

    def test_weekly_keeps_newest_per_iso_week(self):
        # ISO weeks start Monday: Sun 2024-03-10 is week 10, Mon 2024-03-11 is week 11.
        arts = [
            art("w11", datetime(2024, 3, 13, tzinfo=UTC)),
            art("w10-sun", datetime(2024, 3, 10, 23, tzinfo=UTC)),
            art("w10-mon", datetime(2024, 3, 4, 8, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_n=0))
        self.assertEqual(plan.keep, ("w11", "w10-sun"))
        self.assertEqual(plan.prune, ("w10-mon",))

    def test_monthly_keeps_newest_per_calendar_month(self):
        arts = [
            art("mar", datetime(2024, 3, 2, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("feb-early", datetime(2024, 2, 1, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 31, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_n=0))
        self.assertEqual(plan.keep, ("mar", "feb"))
        self.assertEqual(plan.prune, ("feb-early", "jan"))

    def test_tiers_union(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(10)]
        plan = plan_retention(
            arts, RetentionPolicy(daily=2, weekly=1, monthly=1, latest_n=0)
        )
        self.assertIn("a0", plan.keep)
        self.assertIn("a1", plan.keep)
        self.assertEqual(set(plan.keep) | set(plan.prune), {a.name for a in arts})
        self.assertEqual(set(plan.keep) & set(plan.prune), set())

    def test_zero_counts_with_no_floor_prunes_everything(self):
        arts = [art("x", BASE), art("y", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(latest_n=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(set(plan.prune), {"x", "y"})


class TestTimezoneAndBoundaries(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 3, 13, 12))

    def test_non_utc_aware_timestamp_normalised_to_utc(self):
        plus2 = timezone(timedelta(hours=2))
        a = art("p", datetime(2024, 3, 13, 14, 30, tzinfo=plus2))
        self.assertEqual(a.timestamp, datetime(2024, 3, 13, 12, 30, tzinfo=UTC))
        self.assertEqual(a.timestamp.utcoffset(), timedelta(0))

    def test_utc_day_boundary_differs_from_local_day(self):
        # 23:00 on 2024-03-13 at UTC-5 is 04:00 UTC on 2024-03-14, while
        # 20:00 UTC on 2024-03-13 is still the 13th in UTC. In UTC these are
        # different days, so daily=2 keeps both (a local-day bucketing would not).
        minus5 = timezone(timedelta(hours=-5))
        late_local = art("late", datetime(2024, 3, 13, 23, tzinfo=minus5))
        early = art("early", datetime(2024, 3, 13, 20, tzinfo=UTC))
        plan = plan_retention(
            [late_local, early], RetentionPolicy(daily=2, latest_n=0)
        )
        self.assertEqual(plan.keep, ("late", "early"))
        self.assertEqual(plan.prune, ())

    def test_hour_boundary_inclusive_start(self):
        arts = [
            art("at-13:00", datetime(2024, 3, 13, 13, 0, tzinfo=UTC)),
            art("at-12:59", datetime(2024, 3, 13, 12, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_n=0))
        self.assertEqual(plan.keep, ("at-13:00", "at-12:59"))

    def test_month_boundary_new_year(self):
        arts = [
            art("jan", datetime(2025, 1, 1, tzinfo=UTC)),
            art("dec", datetime(2024, 12, 31, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_n=0))
        self.assertEqual(plan.keep, ("jan", "dec"))


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        arts = [
            art("old-pin", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_n=1))
        self.assertIn("old-pin", plan.keep)
        self.assertIn("old", plan.prune)

    def test_pinned_overrides_tier_decision(self):
        arts = [
            art("new", BASE),
            art("pinned-old", BASE - timedelta(hours=5), pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, latest_n=0))
        self.assertIn("pinned-old", plan.keep)
        self.assertEqual(plan.reasons["pinned-old"], ("pinned",))

    def test_latest_n_floor_with_zero_counts(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=3))
        self.assertEqual(plan.keep, ("a0", "a1", "a2"))
        self.assertEqual(plan.prune, ("a3", "a4"))

    def test_latest_n_floor_exceeding_population(self):
        arts = [art("only", BASE)]
        plan = plan_retention(arts, RetentionPolicy(latest_n=10))
        self.assertEqual(plan.keep, ("only",))
        self.assertEqual(plan.prune, ())

    def test_default_policy_keeps_newest_only(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts)
        self.assertEqual(plan.keep, ("a",))
        self.assertEqual(plan.prune, ("b",))

    def test_pinned_and_floor_never_pruned_under_any_policy(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i), pinned=(i % 3 == 0))
                for i in range(12)]
        pinned = {a.name for a in arts if a.pinned}
        for latest_n in (0, 1, 2, 5):
            for policy in (
                RetentionPolicy(latest_n=latest_n),
                RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, latest_n=latest_n),
            ):
                plan = plan_retention(arts, policy)
                newest = {a.name for a in sorted(arts, key=lambda a: a.timestamp)[::-1][:latest_n]}
                self.assertEqual(set(plan.prune) & pinned, set())
                self.assertEqual(set(plan.prune) & newest, set())
                self.assertTrue(pinned <= set(plan.keep))
                self.assertTrue(newest <= set(plan.keep))

    def test_negative_count_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(latest_n=-1)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("dup", BASE), art("dup", BASE)])


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_of_pruned(self):
        arts = [
            art("a", BASE, size=10),
            art("b", BASE - timedelta(days=1), size=20),
            art("c", BASE - timedelta(days=2), size=40),
            art("d", BASE - timedelta(days=3), size=80, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest_n=1))
        self.assertEqual(plan.prune, ("b", "c"))
        self.assertEqual(plan.reclaimed_bytes, 60)
        self.assertEqual(plan.kept_bytes, 90)
        self.assertEqual(plan.reclaimed_bytes + plan.kept_bytes, 150)

    def test_zero_size_and_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))
        plan = plan_retention([art("z", BASE, size=0), art("y", BASE - timedelta(days=9), size=0)],
                              RetentionPolicy(latest_n=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("neg", BASE, size=-1)

    def test_no_protected_artifact_in_prune_set(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i * 3), size=i + 1,
                    pinned=(i == 7)) for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, weekly=2, monthly=2, latest_n=2))
        self.assertNotIn("a7", plan.prune)
        self.assertNotIn("a0", plan.prune)
        self.assertNotIn("a1", plan.prune)
        self.assertEqual(
            plan.reclaimed_bytes, sum(a.size_bytes for a in arts if a.name in plan.prune)
        )


if __name__ == "__main__":
    unittest.main()
