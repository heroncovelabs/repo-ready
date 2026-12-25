import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_052 import (
    Artifact,
    RetentionDecision,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def at(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def names(decisions: tuple[RetentionDecision, ...]) -> list[str]:
    return [decision.artifact.name for decision in decisions]


def none_kept(**counts: int) -> RetentionPolicy:
    """A policy with no latest-N floor, to observe one tier alone."""
    return RetentionPolicy(keep_latest=0, **counts)


class TimestampTests(unittest.TestCase):
    def test_aware_timestamp_is_converted_to_utc(self) -> None:
        local = datetime(2025, 1, 1, 1, 30, tzinfo=timezone(timedelta(hours=2)))
        item = Artifact("a", local, 1)
        self.assertEqual(item.created_at, at(2024, 12, 31, 23, 30))
        self.assertEqual(item.created_at.utcoffset(), timedelta(0))

    def test_buckets_use_utc_days(self) -> None:
        east = timezone(timedelta(hours=5))
        items = [
            # 2025-03-01 21:00 UTC, although the local date is March 2.
            Artifact("east", datetime(2025, 3, 2, 2, 0, tzinfo=east), 1),
            Artifact("utc", at(2025, 3, 1, 20), 1),
        ]
        plan = plan_retention(items, none_kept(daily=5))
        self.assertEqual(names(plan.keep), ["east"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2025, 1, 1), 1)


class BucketBoundaryTests(unittest.TestCase):
    def check(self, items: list[Artifact], policy: RetentionPolicy, kept: list[str]) -> None:
        self.assertEqual(names(plan_retention(items, policy).keep), kept)

    def test_hourly(self) -> None:
        items = [
            Artifact("a", at(2025, 1, 1, 10, 0), 1),
            Artifact("b", at(2025, 1, 1, 9, 59), 1),
            Artifact("c", at(2025, 1, 1, 9, 0), 1),
        ]
        self.check(items, none_kept(hourly=3), ["a", "b"])
        self.check(items, none_kept(hourly=1), ["a"])

    def test_daily_skips_empty_days(self) -> None:
        items = [
            Artifact("a", at(2025, 1, 10), 1),
            Artifact("b", at(2025, 1, 2, 23, 59), 1),
            Artifact("c", at(2025, 1, 2, 0), 1),
            Artifact("d", at(2025, 1, 1), 1),
        ]
        self.check(items, none_kept(daily=2), ["a", "b"])

    def test_weekly_uses_iso_weeks_across_years(self) -> None:
        items = [
            Artifact("next-monday", at(2025, 1, 6), 1),
            Artifact("sunday", at(2025, 1, 5, 23), 1),
            Artifact("monday", at(2024, 12, 30), 1),
            Artifact("previous", at(2024, 12, 29), 1),
        ]
        self.check(items, none_kept(weekly=3), ["next-monday", "sunday", "previous"])

    def test_monthly_distinguishes_years(self) -> None:
        items = [
            Artifact("a", at(2025, 1, 1), 1),
            Artifact("b", at(2024, 12, 31, 23, 59), 1),
            Artifact("c", at(2024, 12, 1), 1),
            Artifact("d", at(2024, 1, 15), 1),
        ]
        self.check(items, none_kept(monthly=3), ["a", "b", "d"])

    def test_tiers_combine_and_report_reasons(self) -> None:
        items = [
            Artifact("a", at(2025, 2, 1, 12), 1, pinned=True),
            Artifact("b", at(2025, 1, 31, 12), 2),
        ]
        plan = plan_retention(
            items, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2)
        )
        self.assertEqual(
            [decision.reasons for decision in plan.keep],
            [("pinned", "latest", "hourly", "daily", "weekly", "monthly"), ("monthly",)],
        )


class SafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            Artifact("old-pinned", at(2020, 1, 1), 1000, pinned=True),
            Artifact("new", at(2025, 1, 3), 10),
            Artifact("mid", at(2025, 1, 2), 20),
            Artifact("old", at(2025, 1, 1), 40),
        ]

    def test_zero_counts_keep_pinned_and_default_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 60)
        self.assertEqual(plan.kept_bytes, 1010)

    def test_latest_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["new", "mid", "old-pinned"])
        self.assertEqual(plan.reclaimed_bytes, 40)

    def test_floor_larger_than_input_keeps_everything(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_pinned_survives_without_floor(self) -> None:
        plan = plan_retention(self.items, none_kept())
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reclaimed_bytes, 70)

    def test_empty_input(self) -> None:
        self.assertEqual(plan_retention([], RetentionPolicy()), RetentionPlan((), (), 0, 0))

    def test_ties_and_input_order_are_deterministic(self) -> None:
        items = [Artifact("b", at(2025, 1, 1), 1), Artifact("a", at(2025, 1, 1), 1)]
        plan = plan_retention(iter(items), RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan, plan_retention(items[::-1], RetentionPolicy()))


class VerifyPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            Artifact("new", at(2025, 1, 2), 10),
            Artifact("old", at(2025, 1, 1), 20),
        ]
        self.policy = RetentionPolicy()
        self.plan = plan_retention(self.items, self.policy)

    def assert_unsafe(self, plan: RetentionPlan, items: list[Artifact] | None = None) -> None:
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan, items or self.items, self.policy)

    def test_valid_plan_passes(self) -> None:
        verify_plan(self.plan, self.items, self.policy)

    def test_pruning_protected_artifact_fails(self) -> None:
        forged = RetentionPlan(
            (), (*self.plan.keep, *self.plan.prune), reclaimed_bytes=30, kept_bytes=0
        )
        self.assert_unsafe(forged)

    def test_pruning_newly_pinned_artifact_fails(self) -> None:
        pinned = [self.items[0], dataclasses.replace(self.items[1], pinned=True)]
        self.assert_unsafe(self.plan, pinned)

    def test_missing_artifact_fails(self) -> None:
        self.assert_unsafe(dataclasses.replace(self.plan, prune=(), reclaimed_bytes=0))

    def test_wrong_byte_totals_fail(self) -> None:
        self.assert_unsafe(dataclasses.replace(self.plan, reclaimed_bytes=21))
        self.assert_unsafe(dataclasses.replace(self.plan, kept_bytes=11))


class ValidationTests(unittest.TestCase):
    def test_bad_artifact_fields(self) -> None:
        now = at(2025, 1, 1)
        for args, error in (
            ((1, now, 1), TypeError),
            (("", now, 1), ValueError),
            (("a", "2025-01-01", 1), TypeError),
            (("a", now, -1), ValueError),
            (("a", now, 1.5), TypeError),
            (("a", now, True), TypeError),
            (("a", now, 1, "yes"), TypeError),
        ):
            with self.subTest(args=args), self.assertRaises(error):
                Artifact(*args)

    def test_bad_policy_counts(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{field: -1})
                with self.assertRaises(TypeError):
                    RetentionPolicy(**{field: 1.0})

    def test_bad_plan_inputs(self) -> None:
        item = Artifact("a", at(2025, 1, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([item, item], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention(["a"], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([item], None)


if __name__ == "__main__":
    unittest.main()
