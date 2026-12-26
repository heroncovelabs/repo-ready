import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_040 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, 12))], RetentionPolicy())

    def test_offsets_normalised_to_utc_for_bucketing(self) -> None:
        # 00:30 at +02:00 is still 22:30 UTC on the previous day (and month).
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("feb-late", datetime(2026, 2, 28, 21, 0, tzinfo=UTC)),
            art("mar-local", datetime(2026, 3, 1, 0, 30, tzinfo=plus_two)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar-local"})
        self.assertEqual(names(plan.prune), {"feb-late"})

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("utc-noon", datetime(2026, 1, 1, 12, tzinfo=UTC)),
            art("ny-ten", datetime(2026, 1, 1, 10, tzinfo=minus_five)),  # 15:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"ny-ten"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-a", datetime(2026, 1, 1, 10, 0, tzinfo=UTC)),
            art("h10-b", datetime(2026, 1, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11", datetime(2026, 1, 1, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10-b"})
        self.assertEqual(names(plan.prune), {"h10-a"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d1-early", datetime(2026, 1, 1, 0, 0, tzinfo=UTC)),
            art("d1-last", datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2-first", datetime(2026, 1, 2, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d2-first", "d1-last"})
        self.assertEqual(plan.reasons["d1-last"], ("daily",))

    def test_weekly_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 1, 4, 23, 59, tzinfo=UTC)),  # ISO week 1 ends
            art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),  # ISO week 2 starts
            art("tue", datetime(2026, 1, 6, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tue", "sun"})
        self.assertEqual(names(plan.prune), {"mon"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb-1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb-15", datetime(2026, 2, 15, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-15", "jan-31"})
        self.assertEqual(names(plan.prune), {"feb-1", "dec"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(60)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        newest = "b059"
        self.assertEqual(plan.reasons[newest], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)
        self.assertEqual(sum(1 for why in plan.reasons.values() if "daily" in why), 3)
        self.assertEqual(sum(1 for why in plan.reasons.values() if "weekly" in why), 2)

    def test_input_order_does_not_matter(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", start + timedelta(hours=5 * i)) for i in range(20)]
        policy = RetentionPolicy(daily=2, weekly=1)
        self.assertEqual(
            plan_retention(artifacts, policy), plan_retention(list(reversed(artifacts)), policy)
        )


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i)) for i in range(10)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), {"b9", "b8", "b7"})
        self.assertEqual(len(plan.prune), 7)

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b9"})

    def test_pinned_kept_with_zero_counts_and_no_floor(self) -> None:
        artifacts = self.artifacts + [art("release", datetime(2025, 6, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("old-pinned", datetime(2026, 1, 1, 1, tzinfo=UTC), pinned=True),
            art("newer", datetime(2026, 1, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned", "newer"})
        self.assertEqual(plan.protected_names(), {"old-pinned"})

    def test_protected_never_in_prune(self) -> None:
        artifacts = [
            art(f"p{i}", a.created_at, pinned=i % 3 == 0) for i, a in enumerate(self.artifacts)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=2))
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)
            self.assertNotIn(artifact.name, plan.protected_names())
        self.assertTrue({"p9", "p8", "p0", "p3", "p6"} <= names(plan.keep))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("pinned", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, reclaimed_bytes=100)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_latest(self) -> None:
        latest = art("latest", datetime(2026, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(
            keep=(), prune=(latest,), reasons={"latest": ("latest",)}, reclaimed_bytes=100
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_is_sum_of_pruned_sizes(self) -> None:
        artifacts = [
            art("new", datetime(2026, 1, 3, tzinfo=UTC), size=1_000),
            art("mid", datetime(2026, 1, 2, tzinfo=UTC), size=2_500),
            art("old", datetime(2026, 1, 1, tzinfo=UTC), size=4_000),
            art("pin", datetime(2025, 12, 1, tzinfo=UTC), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"b{i}", datetime(2026, 1, 1 + i, tzinfo=UTC), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when), art("a", when)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
