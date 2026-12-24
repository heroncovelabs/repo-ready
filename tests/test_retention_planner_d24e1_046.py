import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_046 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def artifact(name: str, *args: int, size: int = 100, pinned: bool = False, tz=UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(items) -> set[str]:
    return {item.name for item in items}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_offsets_are_normalised_to_utc_for_bucketing(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        minus_five = timezone(timedelta(hours=-5))
        late = artifact("late", 2026, 3, 1, 23, 30, tz=minus_five)
        early = artifact("early", 2026, 3, 2, 1, 0)
        plan = plan_retention([late, early], RetentionPolicy(daily=1, keep_latest=0))
        # Both fall on 2026-03-02 UTC; "late" is the newer instant.
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_newest_first_ordering_uses_instants_not_wall_clock(self) -> None:
        plus_ten = timezone(timedelta(hours=10))
        a = artifact("a", 2026, 3, 1, 12, 0)
        b = artifact("b", 2026, 3, 1, 20, 0, tz=plus_ten)  # 10:00 UTC
        plan = plan_retention([b, a], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"a"})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            artifact("h10-59", 2026, 5, 1, 10, 59, 59),
            artifact("h11-00", 2026, 5, 1, 11, 0, 0),
            artifact("h11-30", 2026, 5, 1, 11, 30),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-30", "h10-59"})
        self.assertEqual(plan.reasons["h11-30"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        items = [
            artifact("before", 2026, 5, 1, 23, 59, 59),
            artifact("midnight", 2026, 5, 2, 0, 0, 0),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "midnight"})
        plan = plan_retention(items, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"midnight"})

    def test_weekly_boundary_between_sunday_and_monday(self) -> None:
        items = [
            artifact("sunday", 2026, 6, 7, 23, 0),  # ISO week 23
            artifact("monday", 2026, 6, 8, 1, 0),  # ISO week 24
            artifact("tuesday", 2026, 6, 9, 1, 0),  # ISO week 24
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tuesday", "sunday"})

    def test_weekly_bucket_crosses_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 53 of 2026.
        items = [artifact("dec31", 2026, 12, 31, 12), artifact("jan1", 2027, 1, 1, 12)]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan1"})

    def test_monthly_boundary(self) -> None:
        items = [
            artifact("jan31", 2026, 1, 31, 23, 59),
            artifact("feb1", 2026, 2, 1, 0, 0),
            artifact("feb20", 2026, 2, 20),
            artifact("mar1", 2026, 3, 1),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar1", "feb20"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        items = [Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(200)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(items, policy)
        newest = items[-1].name
        self.assertEqual(plan.reasons[newest], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), len(items))
        self.assertFalse(names(plan.keep) & names(plan.prune))
        for tier, count in (("hourly", 2), ("daily", 3), ("weekly", 2), ("monthly", 2)):
            tagged = [n for n, why in plan.reasons.items() if tier in why]
            self.assertEqual(len(tagged), count, tier)

    def test_fewer_buckets_than_count_keeps_all_available(self) -> None:
        items = [artifact("a", 2026, 1, 1), artifact("b", 2026, 1, 2)]
        plan = plan_retention(items, RetentionPolicy(daily=10, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(plan.prune, ())


class TestSafety(unittest.TestCase):
    def test_pinned_kept_when_all_counts_zero(self) -> None:
        items = [
            artifact("old-pinned", 2025, 1, 1, pinned=True),
            artifact("old", 2025, 2, 1),
            artifact("new", 2026, 1, 1),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_latest_floor_kept_when_all_counts_zero(self) -> None:
        items = [artifact(f"a{d}", 2026, 1, d) for d in range(1, 6)]
        plan = plan_retention(items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a5", "a4"})
        self.assertEqual(plan.protected, frozenset({"a5", "a4"}))

    def test_default_policy_keeps_newest(self) -> None:
        items = [artifact("a", 2026, 1, 1), artifact("b", 2026, 1, 2)]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b"})

    def test_pinned_overrides_bucket_eviction(self) -> None:
        items = [
            artifact("same-day-old", 2026, 4, 1, 1, pinned=True),
            artifact("same-day-new", 2026, 4, 1, 22),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"same-day-old", "same-day-new"})
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        items = [
            Artifact(f"b{i:03d}", start + timedelta(hours=5 * i), 10, pinned=i % 17 == 0)
            for i in range(150)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, keep_latest=5),
        ):
            plan = plan_retention(items, policy)
            pruned = names(plan.prune)
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = artifact("p", 2026, 1, 1, pinned=True)
        floor = artifact("f", 2026, 1, 2)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), reasons={}, protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        items = [
            artifact("a", 2026, 1, 1, size=1_000),
            artifact("b", 2026, 1, 2, size=2_500, pinned=True),
            artifact("c", 2026, 1, 3, size=4_000),
            artifact("d", 2026, 1, 4, size=8_000),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"a", "c"})
        self.assertEqual(plan.reclaimed_bytes, 5_000)
        self.assertEqual(plan.kept_bytes, 10_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        items = [artifact("a", 2026, 1, 1, size=7), artifact("b", 2026, 1, 2, size=9)]
        plan = plan_retention(items, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            artifact("a", 2026, 1, 1, size=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [artifact("a", 2026, 1, 1), artifact("a", 2026, 1, 2)], RetentionPolicy()
            )


if __name__ == "__main__":
    unittest.main()
