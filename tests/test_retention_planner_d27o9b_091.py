import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_091 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=10, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(items):
    return sorted(a.name for a in items)


class TestTimezones(unittest.TestCase):
    def test_aware_utc_timestamp_is_kept_as_utc(self):
        a = art("a", datetime(2024, 3, 1, 12, 0, tzinfo=UTC))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 3, 1, 12, 0))

    def test_non_utc_offset_is_normalised_before_bucketing(self):
        # 2024-03-01 01:30 at +05:00 is 2024-02-29 20:30 UTC -> UTC day Feb 29.
        local = datetime(2024, 3, 1, 1, 30, tzinfo=timezone(timedelta(hours=5)))
        a = art("a", local)
        self.assertEqual(a.created_at, datetime(2024, 2, 29, 20, 30, tzinfo=UTC))
        other = art("b", datetime(2024, 2, 29, 23, 0, tzinfo=UTC))
        # Both are on UTC day 2024-02-29, so daily=1 keeps only the newest.
        plan = plan_retention([a, other], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2024, 5, 10, 8, 0, tzinfo=UTC)
        items = [
            art("h8a", base + timedelta(minutes=5)),
            art("h8b", base + timedelta(minutes=50)),
            art("h7", base - timedelta(minutes=30)),
            art("h6", base - timedelta(hours=1, minutes=30)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["h7", "h8b"])
        self.assertEqual(names(plan.prune), ["h6", "h8a"])

    def test_daily_boundary_at_utc_midnight(self):
        items = [
            art("d1_2359", datetime(2024, 5, 9, 23, 59, 59, tzinfo=UTC)),
            art("d2_0000", datetime(2024, 5, 10, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["d1_2359", "d2_0000"])
        plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["d2_0000"])

    def test_weekly_uses_iso_weeks_across_year_boundary(self):
        # 2024-12-29 (Sunday) is ISO week 52 of 2024; 2024-12-30 starts week 1 of 2025.
        items = [
            art("w52", datetime(2024, 12, 29, 12, tzinfo=UTC)),
            art("w1", datetime(2024, 12, 30, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["w1", "w52"])
        plan = plan_retention(items, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["w1"])

    def test_monthly_boundary_at_month_end(self):
        items = [
            art("jan", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb_late", datetime(2024, 2, 29, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["feb_late", "jan"])
        self.assertEqual(names(plan.prune), ["feb"])

    def test_empty_buckets_do_not_consume_counts(self):
        items = [
            art("old", datetime(2024, 1, 1, tzinfo=UTC)),
            art("new", datetime(2024, 6, 1, tzinfo=UTC)),
        ]
        # Only two non-empty months exist, so monthly=2 keeps both.
        plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old"])

    def test_classification_partitions_all_artifacts(self):
        base = datetime(2024, 5, 10, tzinfo=UTC)
        items = [art(f"a{i}", base - timedelta(hours=i * 7), size=i) for i in range(30)]
        plan = plan_retention(items, RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=1))
        self.assertEqual(names(plan.keep + plan.prune), names(items))
        self.assertFalse(set(plan.keep) & set(plan.prune))


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_artifact_kept_with_zero_counts(self):
        items = [
            art("old_pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("new", datetime(2024, 1, 1, tzinfo=UTC)),
            art("mid", datetime(2023, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertIn("old_pin", names(plan.keep))
        self.assertEqual(plan.keep_reasons["old_pin"], ("pinned",))
        self.assertEqual(names(plan.prune), ["mid"])

    def test_pinned_never_in_prune_even_when_all_counts_zero(self):
        items = [art(f"p{i}", datetime(2024, 1, i + 1, tzinfo=UTC), pinned=True) for i in range(5)]
        items.append(art("unpinned", datetime(2023, 1, 1, tzinfo=UTC)))
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.prune), ["unpinned"])
        self.assertEqual(names(plan.keep), sorted(f"p{i}" for i in range(5)))

    def test_latest_n_floor_survives_zero_counts(self):
        items = [art(f"a{i}", datetime(2024, 1, i + 1, tzinfo=UTC)) for i in range(4)]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), ["a2", "a3"])
        self.assertEqual(plan.keep_reasons["a3"], ("latest",))

    def test_zero_policy_with_default_floor_keeps_newest(self):
        items = [art("x", datetime(2024, 1, 1, tzinfo=UTC)), art("y", datetime(2024, 1, 2, tzinfo=UTC))]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["y"])
        self.assertEqual(names(plan.prune), ["x"])

    def test_floor_larger_than_population_keeps_all(self):
        items = [art("x", datetime(2024, 1, 1, tzinfo=UTC))]
        plan = plan_retention(items, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), ["x"])
        self.assertEqual(plan.prune, ())

    def test_pinned_and_gfs_reasons_are_recorded(self):
        items = [
            art("pin", datetime(2024, 1, 1, tzinfo=UTC), pinned=True),
            art("new", datetime(2024, 1, 5, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(plan.keep_reasons["pin"], ("pinned",))
        self.assertEqual(plan.keep_reasons["new"], ("daily",))


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self):
        items = [
            art("a", datetime(2024, 1, 1, tzinfo=UTC), size=100),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), size=250),
            art("c", datetime(2024, 1, 3, tzinfo=UTC), size=1000),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 350)
        self.assertEqual(plan.kept_bytes, 1000)
        self.assertEqual(plan.reclaimed_bytes + plan.kept_bytes, 1350)

    def test_pinned_bytes_are_not_reclaimed(self):
        items = [
            art("pin", datetime(2020, 1, 1, tzinfo=UTC), size=500, pinned=True),
            art("old", datetime(2021, 1, 1, tzinfo=UTC), size=70),
            art("new", datetime(2024, 1, 1, tzinfo=UTC), size=5),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 70)

    def test_no_pruning_reclaims_zero(self):
        items = [art("only", datetime(2024, 1, 1, tzinfo=UTC), size=42)]
        self.assertEqual(plan_retention(items).reclaimed_bytes, 0)

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(hourly=5))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestSafetyInvariants(unittest.TestCase):
    def test_protected_artifacts_never_pruned_under_random_policies(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        items = [
            art(f"n{i}", base + timedelta(hours=i * 5, minutes=i), size=i + 1, pinned=(i % 7 == 0))
            for i in range(60)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=0),
            RetentionPolicy(hourly=50, min_latest=3),
        ):
            plan = plan_retention(items, policy)
            pruned = set(names(plan.prune))
            for a in items:
                if a.pinned:
                    self.assertNotIn(a.name, pruned)
            newest = sorted(items, key=lambda a: a.created_at, reverse=True)[: policy.min_latest]
            for a in newest:
                self.assertNotIn(a.name, pruned)

    def test_duplicate_names_rejected(self):
        ts = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", ts), art("dup", ts + timedelta(days=1))])

    def test_negative_policy_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            art("bad", datetime(2024, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
