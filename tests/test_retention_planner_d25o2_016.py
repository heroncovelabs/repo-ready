import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_016 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", at(2026, 3, 1, 10, 5), 1),
            Artifact("b", at(2026, 3, 1, 10, 45), 1),
            Artifact("c", at(2026, 3, 1, 11, 0), 1),
            Artifact("d", at(2026, 3, 1, 9, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_weekly_monthly_tiers_combine(self) -> None:
        start = at(2026, 1, 1, 12)
        artifacts = [Artifact(f"day{i:03d}", start + timedelta(days=i), 10) for i in range(120)]
        policy = RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)

        daily = [n for n, r in plan.reasons.items() if "daily" in r]
        weekly = [n for n, r in plan.reasons.items() if "weekly" in r]
        monthly = [n for n, r in plan.reasons.items() if "monthly" in r]
        self.assertEqual(daily, [f"day{i:03d}" for i in range(119, 112, -1)])
        self.assertEqual(len(weekly), 4)
        self.assertEqual(len(monthly), 3)
        # Newest artifact of April (30th), March (31st) and February (28th).
        self.assertEqual(sorted(monthly), ["day058", "day089", "day119"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)

    def test_tiers_stop_at_available_buckets(self) -> None:
        artifacts = [Artifact("only", at(2026, 5, 5), 1)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=30, keep_latest=0))
        self.assertEqual(names(plan.keep), ["only"])
        self.assertEqual(plan.prune, ())

    def test_all_zero_with_no_floor_prunes_everything(self) -> None:
        artifacts = [Artifact("a", at(2026, 5, 5), 1), Artifact("b", at(2026, 5, 6), 1)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["b", "a"])


class TestBucketBoundaries(unittest.TestCase):
    def test_day_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            Artifact("before", at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after", at(2026, 3, 2, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_hour_boundary(self) -> None:
        artifacts = [
            Artifact("end", at(2026, 3, 1, 10, 59, 59), 1),
            Artifact("start", at(2026, 3, 1, 11, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["start"])
        self.assertEqual(names(plan.prune), ["end"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        # 2026-03-08 is a Sunday; 2026-03-09 starts a new ISO week.
        artifacts = [
            Artifact("sat", at(2026, 3, 7, 12), 1),
            Artifact("sun", at(2026, 3, 8, 23, 59), 1),
            Artifact("mon", at(2026, 3, 9, 0, 1), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spanning_new_year(self) -> None:
        # 2025-12-29 .. 2026-01-04 is ISO week 2026-W01.
        artifacts = [
            Artifact("dec29", at(2025, 12, 29, 8), 1),
            Artifact("jan03", at(2026, 1, 3, 8), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan03"])

    def test_month_boundary(self) -> None:
        artifacts = [
            Artifact("feb", at(2026, 2, 28, 23, 59), 1),
            Artifact("mar", at(2026, 3, 1, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            Artifact("local", at(2026, 3, 2, 1, 30, tz=plus_two), 1),
            Artifact("utc", at(2026, 3, 1, 22, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            Artifact("east", at(2026, 3, 1, 12, 0), 1),
            Artifact("west", at(2026, 3, 1, 8, 0, tz=minus_five), 1),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 3, 1, 12), 1)


class TestSafety(unittest.TestCase):
    def test_pinned_survives_zero_counts(self) -> None:
        artifacts = [
            Artifact("old-release", at(2025, 1, 1), 500, pinned=True),
            Artifact("nightly", at(2026, 3, 1), 100),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-release"])
        self.assertEqual(plan.reasons["old-release"], ("pinned",))
        self.assertIn("old-release", plan.protected)

    def test_pinned_overrides_tier_pruning(self) -> None:
        artifacts = [
            Artifact("pinned-early", at(2026, 3, 1, 10, 1), 1, pinned=True),
            Artifact("late", at(2026, 3, 1, 10, 59), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "pinned-early"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_survives_zero_counts(self) -> None:
        artifacts = [Artifact(f"b{i}", at(2026, 3, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_floor_larger_than_artifacts_keeps_all(self) -> None:
        artifacts = [Artifact("a", at(2026, 3, 1), 1), Artifact("b", at(2026, 3, 2), 1)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_in_prune(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            Artifact(f"x{i}", start + timedelta(hours=7 * i), 1, pinned=(i % 11 == 0)) for i in range(200)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=2, weekly=1, keep_latest=4))
        pruned = {a.name for a in plan.prune}
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        pinned = Artifact("p", at(2026, 3, 1), 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        floor = Artifact("f", at(2026, 3, 1), 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep-pinned", at(2026, 1, 1), 1_000, pinned=True),
            Artifact("drop1", at(2026, 2, 1), 250),
            Artifact("drop2", at(2026, 2, 2), 750),
            Artifact("newest", at(2026, 3, 1), 4_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop2", "drop1"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)
        self.assertEqual(plan.retained_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([Artifact("a", at(2026, 3, 1), 42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", at(2026, 3, 1), -5)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("a", at(2026, 3, 1), 1), Artifact("a", at(2026, 3, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [Artifact(f"n{i}", at(2026, 3, 1 + i % 20, i % 24), i) for i in range(40)]
        policy = RetentionPolicy(hourly=5, daily=4, keep_latest=2)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


if __name__ == "__main__":
    unittest.main()
