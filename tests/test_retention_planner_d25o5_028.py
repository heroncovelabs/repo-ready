import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_028 import (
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
    return {artifact.name for artifact in artifacts}


GFS_ONLY = dict(keep_latest=0)


class TestGfsTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 12, 25, 10, 0, tzinfo=UTC)
        artifacts = [art(f"b{i}", base + timedelta(minutes=20 * i)) for i in range(6)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, **GFS_ONLY))
        self.assertEqual(names(plan.keep), {"b5", "b2"})
        self.assertEqual(names(plan.prune), {"b0", "b1", "b3", "b4"})

    def test_daily_keeps_newest_per_day(self) -> None:
        base = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
        artifacts = [art(f"d{i}", base + timedelta(hours=12 * i)) for i in range(6)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, **GFS_ONLY))
        self.assertEqual(names(plan.keep), {"d5", "d4", "d2"})

    def test_tiers_combine(self) -> None:
        artifacts = [
            art("now", datetime(2026, 12, 25, 12, tzinfo=UTC)),
            art("this-morning", datetime(2026, 12, 25, 8, tzinfo=UTC)),
            art("yesterday", datetime(2026, 12, 24, 8, tzinfo=UTC)),
            art("last-week", datetime(2026, 12, 15, 8, tzinfo=UTC)),
            art("last-month", datetime(2026, 11, 10, 8, tzinfo=UTC)),
            art("old-month", datetime(2026, 11, 2, 8, tzinfo=UTC)),
        ]
        policy = RetentionPolicy(hourly=1, daily=2, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), {"now", "yesterday", "last-week", "last-month"})
        self.assertEqual(names(plan.prune), {"this-morning", "old-month"})
        self.assertEqual(plan.reasons["now"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["last-week"], ("weekly",))

    def test_input_order_does_not_matter(self) -> None:
        base = datetime(2026, 12, 25, tzinfo=UTC)
        artifacts = [art(f"x{i}", base - timedelta(hours=7 * i)) for i in range(10)]
        policy = RetentionPolicy(daily=2, keep_latest=1)
        self.assertEqual(
            plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy)
        )


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            art("on-hour", datetime(2026, 12, 25, 11, 0, 0, tzinfo=UTC)),
            art("last-second", datetime(2026, 12, 25, 10, 59, 59, tzinfo=UTC)),
            art("mid-hour", datetime(2026, 12, 25, 10, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, **GFS_ONLY))
        self.assertEqual(names(plan.keep), {"on-hour", "last-second"})

    def test_day_boundary(self) -> None:
        artifacts = [
            art("midnight", datetime(2026, 12, 25, 0, 0, tzinfo=UTC)),
            art("before-midnight", datetime(2026, 12, 24, 23, 59, 59, tzinfo=UTC)),
            art("noon", datetime(2026, 12, 24, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, **GFS_ONLY))
        self.assertEqual(names(plan.keep), {"midnight", "before-midnight"})

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("monday", datetime(2026, 12, 28, 0, 0, tzinfo=UTC)),
            art("sunday", datetime(2026, 12, 27, 23, 59, tzinfo=UTC)),
            art("friday", datetime(2026, 12, 25, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, **GFS_ONLY))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})

    def test_iso_week_spanning_new_year_is_one_bucket(self) -> None:
        artifacts = [
            art("jan-1", datetime(2027, 1, 1, tzinfo=UTC)),
            art("dec-29", datetime(2026, 12, 29, tzinfo=UTC)),
            art("dec-20", datetime(2026, 12, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, **GFS_ONLY))
        self.assertEqual(names(plan.keep), {"jan-1", "dec-20"})

    def test_month_boundary(self) -> None:
        artifacts = [
            art("feb-1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan-31", datetime(2026, 1, 31, 23, 59, 59, tzinfo=UTC)),
            art("jan-15", datetime(2026, 1, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, **GFS_ONLY))
        self.assertEqual(names(plan.keep), {"feb-1", "jan-31"})


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-01 01:00 +02:00 is 2026-02-28 23:00 UTC, i.e. February.
            art("local-march", datetime(2026, 3, 1, 1, 0, tzinfo=plus_two)),
            art("feb", datetime(2026, 2, 10, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, **GFS_ONLY))
        self.assertEqual(names(plan.keep), {"local-march", "jan"})
        self.assertEqual(names(plan.prune), {"feb"})

    def test_ordering_uses_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("utc-noon", datetime(2026, 12, 25, 12, 0, tzinfo=UTC)),
            # 08:00 -05:00 is 13:00 UTC, so this is the newest artifact.
            art("east-coast", datetime(2026, 12, 25, 8, 0, tzinfo=minus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"east-coast"})

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 12, 25, 12))], RetentionPolicy())


class TestSafetyFloorAndPins(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 12, 25, tzinfo=UTC)
        self.artifacts = [art(f"a{i}", base - timedelta(days=i)) for i in range(5)]

    def test_latest_n_kept_when_counts_are_zero(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a0", "a1"})
        self.assertEqual(plan.protected, {"a0", "a1"})

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a0"})

    def test_pinned_kept_when_everything_is_zero(self) -> None:
        artifacts = self.artifacts + [art("release", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertNotIn("release", names(plan.prune))

    def test_pinned_overrides_gfs_pruning(self) -> None:
        artifacts = [
            art("new", datetime(2026, 12, 25, 12, tzinfo=UTC)),
            art("same-day-pinned", datetime(2026, 12, 25, 6, tzinfo=UTC), pinned=True),
            art("same-day", datetime(2026, 12, 25, 3, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"new", "same-day-pinned"})
        self.assertEqual(names(plan.prune), {"same-day"})
        self.assertIn("same-day-pinned", plan.protected)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        base = datetime(2026, 12, 25, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("drop-1", base - timedelta(days=1), size=250),
            art("pinned", base - timedelta(days=2), size=10_000, pinned=True),
            art("drop-2", base - timedelta(days=3), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop-1", "drop-2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_protected(self) -> None:
        base = datetime(2026, 12, 25, tzinfo=UTC)
        artifacts = [art(f"p{i}", base - timedelta(hours=i), size=5) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestVerifyPlan(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 12, 25, tzinfo=UTC)
        self.latest = art("latest", base)
        self.pinned = art("pinned", base - timedelta(days=30), pinned=True)
        self.other = art("other", base - timedelta(days=1))
        self.artifacts = [self.latest, self.pinned, self.other]
        self.policy = RetentionPolicy(keep_latest=1)

    def test_plans_never_prune_protected_artifacts(self) -> None:
        base = datetime(2026, 12, 25, tzinfo=UTC)
        artifacts = [
            art(f"n{i}", base - timedelta(hours=5 * i), pinned=i % 7 == 0) for i in range(60)
        ]
        for keep_latest in range(4):
            plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=keep_latest))
            pruned = names(plan.prune)
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_rejects_plan_pruning_pinned(self) -> None:
        bad = RetentionPlan(keep=(self.latest,), prune=(self.pinned, self.other), reasons={})
        with self.assertRaisesRegex(RetentionSafetyError, "pinned"):
            verify_plan(bad, self.artifacts, self.policy)

    def test_rejects_plan_pruning_latest(self) -> None:
        bad = RetentionPlan(keep=(self.pinned,), prune=(self.latest, self.other), reasons={})
        with self.assertRaisesRegex(RetentionSafetyError, "latest"):
            verify_plan(bad, self.artifacts, self.policy)

    def test_accepts_valid_plan(self) -> None:
        plan = plan_retention(self.artifacts, self.policy)
        verify_plan(plan, self.artifacts, self.policy)
        self.assertEqual(names(plan.prune), {"other"})


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                RetentionPolicy(**{field: -1})

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 12, 25, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", when), art("dup", when)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        when = datetime(2026, 12, 25, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("neg", when, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
