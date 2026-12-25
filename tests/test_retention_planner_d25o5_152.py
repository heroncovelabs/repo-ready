import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_152 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, moment: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=moment, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("h12-late", base + timedelta(minutes=50)),
            art("h12-early", base + timedelta(minutes=5)),
            art("h11", base - timedelta(minutes=30)),
            art("h10", base - timedelta(minutes=90)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h12-late", "h11"})
        self.assertEqual(names(plan.prune), {"h12-early", "h10"})
        self.assertEqual(plan.reasons["h11"], ("hourly",))

    def test_counts_combine_across_granularities(self) -> None:
        artifacts = [
            art("mar-02", datetime(2024, 3, 2, 9, tzinfo=UTC)),
            art("mar-01", datetime(2024, 3, 1, 9, tzinfo=UTC)),
            art("feb-20", datetime(2024, 2, 20, 9, tzinfo=UTC)),
            art("feb-10", datetime(2024, 2, 10, 9, tzinfo=UTC)),
            art("jan-15", datetime(2024, 1, 15, 9, tzinfo=UTC)),
            art("dec-15", datetime(2023, 12, 15, 9, tzinfo=UTC)),
        ]
        policy = RetentionPolicy(daily=2, weekly=3, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), {"mar-02", "mar-01", "feb-20", "feb-10", "jan-15"})
        self.assertEqual(names(plan.prune), {"dec-15"})
        self.assertEqual(plan.reasons["mar-02"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["feb-20"], ("weekly", "monthly"))
        self.assertEqual(plan.reasons["jan-15"], ("monthly",))

    def test_input_order_does_not_matter(self) -> None:
        base = datetime(2024, 5, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", base + timedelta(hours=7 * i)) for i in range(20)]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1, keep_latest=1)
        self.assertEqual(
            plan_retention(artifacts, policy), plan_retention(list(reversed(artifacts)), policy)
        )

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_daily_buckets(self) -> None:
        artifacts = [
            art("after", datetime(2024, 3, 11, 0, 0, 0, tzinfo=UTC)),
            art("before", datetime(2024, 3, 10, 23, 59, 59, tzinfo=UTC)),
            art("earlier", datetime(2024, 3, 10, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after", "before"})
        self.assertEqual(names(plan.prune), {"earlier"})

    def test_iso_week_starts_monday(self) -> None:
        # 2024-03-10 is a Sunday, 2024-03-11 a Monday.
        artifacts = [
            art("monday", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),
            art("sunday", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),
            art("saturday", datetime(2024, 3, 9, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})

    def test_iso_week_spanning_new_year_is_one_bucket(self) -> None:
        # 2024-12-30 (Mon) and 2025-01-02 (Thu) both belong to ISO week 2025-W01.
        artifacts = [
            art("thu", datetime(2025, 1, 2, tzinfo=UTC)),
            art("mon", datetime(2024, 12, 30, tzinfo=UTC)),
            art("prev-sun", datetime(2024, 12, 29, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"thu", "prev-sun"})

    def test_month_boundary(self) -> None:
        artifacts = [
            art("mar-first", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb-last", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("feb-mid", datetime(2024, 2, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar-first", "feb-last"})

    def test_hour_boundary(self) -> None:
        artifacts = [
            art("on-hour", datetime(2024, 3, 10, 13, 0, 0, tzinfo=UTC)),
            art("just-before", datetime(2024, 3, 10, 12, 59, 59, tzinfo=UTC)),
            art("same-hour", datetime(2024, 3, 10, 12, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(names(plan.prune), {"same-hour"})


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            # 2024-01-01 01:00+05:00 is 2023-12-31 20:00 UTC: same UTC day as "utc".
            art("local", datetime(2024, 1, 1, 1, 0, tzinfo=plus_five)),
            art("utc", datetime(2023, 12, 31, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, monthly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_ordering_uses_absolute_time(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("wall-later", datetime(2024, 6, 1, 12, 0, tzinfo=UTC)),
            # 09:00-08:00 is 17:00 UTC, newer despite the smaller wall-clock hour.
            art("truly-newer", datetime(2024, 6, 1, 9, 0, tzinfo=minus_eight)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"truly-newer"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("naive", datetime(2024, 1, 1, 12, 0))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2024, 4, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", base + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_floor_kept_when_counts_zero(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_pinned_override_when_counts_zero(self) -> None:
        self.artifacts[0] = art("b0", self.artifacts[0].created_at, size=10, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0"})
        self.assertIn("b0", plan.protected)
        self.assertEqual(plan.reasons["b0"], ("pinned",))

    def test_pinned_survives_outside_gfs_window(self) -> None:
        self.artifacts[1] = art("b1", self.artifacts[1].created_at, size=20, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=2, keep_latest=1))
        self.assertEqual(names(plan.keep), {"b5", "b4", "b1"})
        self.assertTrue(all(not a.pinned for a in plan.prune))

    def test_all_zero_policy_prunes_everything_unprotected(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 6)

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("pinned", datetime(2024, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        floor = art("floor", datetime(2024, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"floor"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            art("neg", datetime(2024, 1, 1, tzinfo=UTC), size=-1)
        dup = [self.artifacts[0], self.artifacts[0]]
        with self.assertRaises(ValueError):
            plan_retention(dup, RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2024, 4, 1, tzinfo=UTC)
        artifacts = [
            art("new", base + timedelta(days=3), size=1_000),
            art("pin", base + timedelta(days=2), size=5_000, pinned=True),
            art("old1", base + timedelta(days=1), size=300),
            art("old2", base, size=200),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"old1", "old2"})
        self.assertEqual(plan.reclaimed_bytes, 500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifact = art("only", datetime(2024, 4, 1, tzinfo=UTC), size=999)
        plan = plan_retention([artifact], RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
