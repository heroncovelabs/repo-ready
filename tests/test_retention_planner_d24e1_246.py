import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_246 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)


def make(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts):
    return [a.name for a in artifacts]


class TestArtifactValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1))

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("", BASE)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", BASE, size_bytes=-1)

    def test_non_utc_aware_timestamp_accepted(self):
        tz = timezone(timedelta(hours=5))
        art = Artifact("a", datetime(2026, 1, 1, 5, tzinfo=tz))
        self.assertEqual(art.created_at.utcoffset(), timedelta(hours=5))


class TestPolicyValidation(unittest.TestCase):
    def test_negative_counts_rejected(self):
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(field=field_name):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{field_name: -1})

    def test_zero_counts_allowed(self):
        RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=0)


class TestPlanBasics(unittest.TestCase):
    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan, RetentionPlan())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_default_policy_keeps_only_latest(self):
        arts = [make("a", BASE), make("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts)
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([make("a", BASE), make("a", BASE)])

    def test_none_policy_equals_default(self):
        arts = [make("a", BASE), make("b", BASE - timedelta(hours=1))]
        self.assertEqual(plan_retention(arts, None), plan_retention(arts))

    def test_accepts_tuple(self):
        plan = plan_retention((make("a", BASE),))
        self.assertEqual(names(plan.keep), ["a"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        arts = [
            make("h10a", datetime(2026, 3, 15, 10, 5, tzinfo=UTC)),
            make("h10b", datetime(2026, 3, 15, 10, 50, tzinfo=UTC)),
            make("h09", datetime(2026, 3, 15, 9, 59, tzinfo=UTC)),
            make("h08", datetime(2026, 3, 15, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["h10b", "h09"])
        self.assertEqual(names(plan.prune), ["h10a", "h08"])

    def test_daily_boundary_at_utc_midnight(self):
        arts = [
            make("d1_2359", datetime(2026, 3, 15, 23, 59, tzinfo=UTC)),
            make("d1_0000", datetime(2026, 3, 15, 0, 0, tzinfo=UTC)),
            make("d0_2359", datetime(2026, 3, 14, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["d1_2359", "d0_2359"])
        self.assertEqual(names(plan.prune), ["d1_0000"])

    def test_weekly_uses_monday_based_iso_weeks(self):
        # 2026-03-15 is a Sunday (end of ISO week 11); 2026-03-16 starts week 12.
        arts = [
            make("sun", datetime(2026, 3, 15, 12, tzinfo=UTC)),
            make("mon_early", datetime(2026, 3, 16, 0, 1, tzinfo=UTC)),
            make("mon_late", datetime(2026, 3, 16, 23, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["mon_late", "sun"])
        self.assertEqual(names(plan.prune), ["mon_early"])

    def test_monthly_boundary(self):
        arts = [
            make("mar", datetime(2026, 3, 31, 23, 59, tzinfo=UTC)),
            make("apr1", datetime(2026, 4, 1, 0, 0, tzinfo=UTC)),
            make("feb", datetime(2026, 2, 28, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["apr1", "mar"])
        self.assertEqual(names(plan.prune), ["feb"])

    def test_year_boundary_for_weekly_and_monthly(self):
        arts = [
            make("new", datetime(2027, 1, 1, 0, 0, tzinfo=UTC)),
            make("old", datetime(2026, 12, 31, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old"])

    def test_zero_bucket_counts_keep_nothing_extra(self):
        arts = [make("a", BASE), make("b", BASE - timedelta(days=30))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["a", "b"])

    def test_timezone_aware_non_utc_uses_utc_buckets(self):
        plus5 = timezone(timedelta(hours=5))
        # 2026-03-16 04:00+05:00 is 2026-03-15 23:00 UTC, so both artifacts
        # share the UTC day 2026-03-15 even though their local dates differ.
        arts = [
            make("local", datetime(2026, 3, 16, 4, 0, tzinfo=plus5)),
            make("utc", datetime(2026, 3, 15, 22, 30, tzinfo=UTC)),
            make("prev", datetime(2026, 3, 14, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["local", "prev"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_sorting_across_timezones(self):
        minus8 = timezone(timedelta(hours=-8))
        # 2026-03-15 20:00-08:00 is 2026-03-16 04:00 UTC: the newest.
        arts = [
            make("older", datetime(2026, 3, 15, 22, 0, tzinfo=UTC)),
            make("newest", datetime(2026, 3, 15, 20, 0, tzinfo=minus8)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), ["newest"])
        self.assertEqual(names(plan.prune), ["older"])


class TestSafetyFloorAndPins(unittest.TestCase):
    def test_min_latest_kept_with_zero_counts(self):
        arts = [make(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), ["a0", "a1", "a2"])
        self.assertEqual(names(plan.prune), ["a3", "a4"])

    def test_min_latest_larger_than_input(self):
        arts = [make("a", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan.prune, ())

    def test_pinned_kept_with_zero_counts(self):
        arts = [
            make("new", BASE),
            make("old_pin", BASE - timedelta(days=400), pinned=True),
            make("old", BASE - timedelta(days=401)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), ["old_pin"])
        self.assertEqual(names(plan.prune), ["new", "old"])

    def test_pinned_never_pruned_even_when_older_than_buckets(self):
        arts = [
            make("pin", BASE - timedelta(days=90), pinned=True),
            make("a", BASE),
            make("b", BASE - timedelta(days=1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=1))
        self.assertIn("pin", names(plan.keep))
        self.assertNotIn("pin", names(plan.prune))

    def test_pinned_does_not_block_bucket_selection(self):
        arts = [
            make("pin", BASE, pinned=True),
            make("older", BASE - timedelta(days=1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["pin", "older"])
        self.assertEqual(plan.prune, ())

    def test_no_pinned_or_floor_artifact_in_prune(self):
        arts = [
            make(f"p{i}", BASE - timedelta(hours=i), pinned=(i % 3 == 0))
            for i in range(20)
        ]
        policy = RetentionPolicy(hourly=2, daily=1, weekly=0, monthly=0, min_latest=2)
        plan = plan_retention(arts, policy)
        pruned = set(names(plan.prune))
        for artifact in arts:
            if artifact.pinned:
                self.assertNotIn(artifact.name, pruned)
        for artifact in sorted(arts, key=lambda a: a.created_at, reverse=True)[:2]:
            self.assertNotIn(artifact.name, pruned)
        self.assertEqual(set(names(plan.keep)) | pruned, set(names(arts)))
        self.assertEqual(set(names(plan.keep)) & pruned, set())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        arts = [
            make("keep", BASE, size=1000),
            make("pin", BASE - timedelta(days=9), size=5000, pinned=True),
            make("drop1", BASE - timedelta(days=10), size=300),
            make("drop2", BASE - timedelta(days=11), size=7),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 307)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self):
        plan = plan_retention([make("a", BASE, size=42)])
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_size_artifacts(self):
        arts = [make("a", BASE), make("b", BASE - timedelta(days=1), size=0)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_keep_and_prune_partition_input(self):
        arts = [make(f"x{i}", BASE - timedelta(days=i), size=i) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, weekly=2, min_latest=1))
        self.assertEqual(len(plan.keep) + len(plan.prune), len(arts))
        self.assertEqual(
            plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune)
        )


if __name__ == "__main__":
    unittest.main()
