import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_004 import (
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


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
        items = [
            art("h10a", base + timedelta(minutes=5)),
            art("h10b", base + timedelta(minutes=50)),
            art("h11a", base + timedelta(hours=1, minutes=10)),
            art("h12a", base + timedelta(hours=2, minutes=1)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h12a", "h11a"})
        self.assertEqual(names(plan.prune), {"h10a", "h10b"})
        self.assertEqual(plan.reasons["h11a"], ("hourly",))

    def test_daily_weekly_monthly_combined(self) -> None:
        items = [
            art("jan15", datetime(2026, 1, 15, tzinfo=UTC)),
            art("feb10", datetime(2026, 2, 10, tzinfo=UTC)),
            art("feb20", datetime(2026, 2, 20, tzinfo=UTC)),
            art("mar02", datetime(2026, 3, 2, 8, tzinfo=UTC)),
            art("mar03", datetime(2026, 3, 3, 8, tzinfo=UTC)),
            art("mar03b", datetime(2026, 3, 3, 9, tzinfo=UTC)),
        ]
        policy = RetentionPolicy(daily=2, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(items, policy)
        self.assertEqual(names(plan.keep), {"mar03b", "mar02", "feb20"})
        self.assertEqual(names(plan.prune), {"mar03", "feb10", "jan15"})
        self.assertEqual(plan.reasons["mar03b"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["mar02"], ("daily",))
        self.assertEqual(plan.reasons["feb20"], ("weekly", "monthly"))

    def test_monthly_count_three_reaches_january(self) -> None:
        items = [
            art("jan15", datetime(2026, 1, 15, tzinfo=UTC)),
            art("feb20", datetime(2026, 2, 20, tzinfo=UTC)),
            art("mar03", datetime(2026, 3, 3, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan15", "feb20", "mar03"})
        self.assertEqual(plan.prune, ())

    def test_output_is_newest_first(self) -> None:
        items = [art(f"a{i}", datetime(2026, 3, i + 1, tzinfo=UTC)) for i in range(4)]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual([a.name for a in plan.keep], ["a3", "a2"])
        self.assertEqual([a.name for a in plan.prune], ["a1", "a0"])


class TestTimezones(unittest.TestCase):
    def test_buckets_use_utc_not_local_date(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 00:30 on Jan 1 at +02:00 is 22:30 on Dec 31 UTC: same UTC day as "late".
        early = art("early", datetime(2026, 1, 1, 0, 30, tzinfo=plus_two))
        late = art("late", datetime(2025, 12, 31, 23, 0, tzinfo=UTC))
        plan = plan_retention([early, late], RetentionPolicy(daily=2, monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_offsets_are_ordered_by_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 20:00 at -05:00 is 01:00 UTC the next day, newer than 23:00 UTC.
        west = art("west", datetime(2026, 3, 1, 20, 0, tzinfo=minus_five))
        utc = art("utc", datetime(2026, 3, 1, 23, 0, tzinfo=UTC))
        plan = plan_retention([west, utc], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"west"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 1))], RetentionPolicy())


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        items = [
            art("before", datetime(2026, 3, 1, 10, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 1, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_day_boundary(self) -> None:
        items = [
            art("before", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        items = [
            art("sunday", datetime(2026, 3, 1, 23, 59, tzinfo=UTC)),
            art("monday", datetime(2026, 3, 2, 0, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"sunday", "monday"})

    def test_iso_week_spans_calendar_year(self) -> None:
        # Monday 2025-12-29 and Thursday 2026-01-01 share ISO week 2026-W01.
        items = [
            art("dec29", datetime(2025, 12, 29, 12, tzinfo=UTC)),
            art("jan01", datetime(2026, 1, 1, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan01"})
        self.assertEqual(names(plan.prune), {"dec29"})

    def test_month_boundary(self) -> None:
        items = [
            art("feb", datetime(2026, 2, 28, 23, 59, 59, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 1, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar"})
        plan = plan_retention(items, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb", "mar"})


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        self.items = [art(f"b{i}", base + timedelta(days=i)) for i in range(5)]

    def test_pinned_kept_with_zero_counts(self) -> None:
        items = self.items + [art("release", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(items, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertNotIn("release", names(plan.prune))

    def test_pinned_overrides_bucket_loss(self) -> None:
        items = [
            art("old", datetime(2026, 3, 1, 1, tzinfo=UTC), pinned=True),
            art("new", datetime(2026, 3, 1, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"old", "new"})

    def test_latest_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual([a.name for a in plan.keep], ["b4", "b3"])
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b4"})

    def test_floor_larger_than_inventory_keeps_all(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_ever_pruned(self) -> None:
        base = datetime(2025, 6, 1, tzinfo=UTC)
        items = [
            art(f"x{i}", base + timedelta(hours=7 * i), pinned=i % 11 == 0) for i in range(200)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=4),
        ):
            plan = plan_retention(items, policy)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertFalse(any(plan.is_protected(a) for a in plan.prune))
            self.assertEqual(len(plan.keep) + len(plan.prune), len(items))
            self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("pinned", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        newer = art("newer", datetime(2026, 1, 2, tzinfo=UTC))
        tampered = RetentionPlan(keep=(newer,), prune=(pinned,), reasons={"newer": ("latest",)})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered, RetentionPolicy())

    def test_verify_rejects_pruned_latest_artifact(self) -> None:
        older = art("older", datetime(2026, 1, 1, tzinfo=UTC))
        newest = art("newest", datetime(2026, 1, 2, tzinfo=UTC))
        tampered = RetentionPlan(keep=(older,), prune=(newest,), reasons={"older": ("daily",)})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered, RetentionPolicy(keep_latest=1))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 3, 1, tzinfo=UTC)
        items = [
            art("a", base, size=1_000),
            art("b", base + timedelta(days=1), size=2_500, pinned=True),
            art("c", base + timedelta(days=2), size=40),
            art("d", base + timedelta(days=3), size=7),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"a", "c"})
        self.assertEqual(plan.reclaimed_bytes, 1_040)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        items = [art("a", datetime(2026, 3, 1, tzinfo=UTC), size=999)]
        self.assertEqual(plan_retention(items, RetentionPolicy()).reclaimed_bytes, 0)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 3, 1, tzinfo=UTC), size=-1)], RetentionPolicy())

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 3, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when), art("a", when + timedelta(hours=1))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
