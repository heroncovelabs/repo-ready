import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_246 import (
    Artifact,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_retention_plan,
)


def at(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


def art(name: str, moment: datetime, size: int = 1, pinned: bool = False) -> Artifact:
    return Artifact(name, moment, size, pinned)


def names(items) -> list[str]:
    return [item.name for item in items]


def policy(**counts: int) -> RetentionPolicy:
    counts.setdefault("keep_latest", 0)
    return RetentionPolicy(**counts)


class BucketTests(unittest.TestCase):
    def test_hour_boundary(self):
        items = [
            art("a", at(2026, 3, 1, 9, 59, 59)),
            art("b", at(2026, 3, 1, 10, 0)),
            art("c", at(2026, 3, 1, 10, 59, 59)),
        ]
        plan = plan_retention(items, policy(hourly=2))
        self.assertEqual(names(plan.keep), ["c", "a"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_daily_boundary_skips_empty_days(self):
        items = [
            art("old", at(2026, 3, 1, 12)),
            art("late", at(2026, 3, 4, 23, 59, 59)),
            art("new", at(2026, 3, 9, 0, 0)),
        ]
        plan = plan_retention(items, policy(daily=2))
        self.assertEqual(names(plan.keep), ["new", "late"])

    def test_iso_week_spans_new_year(self):
        items = [
            art("sun52", at(2026, 12, 27, 23)),
            art("mon53", at(2026, 12, 28)),
            art("sun53", at(2027, 1, 3, 23)),
            art("mon01", at(2027, 1, 4)),
        ]
        plan = plan_retention(items, policy(weekly=3))
        self.assertEqual(names(plan.keep), ["mon01", "sun53", "sun52"])
        self.assertEqual(names(plan.prune), ["mon53"])

    def test_month_boundary(self):
        items = [
            art("jan", at(2026, 1, 31, 23, 59, 59)),
            art("feb1", at(2026, 2, 1)),
            art("feb2", at(2026, 2, 28)),
        ]
        plan = plan_retention(items, policy(monthly=2))
        self.assertEqual(names(plan.keep), ["feb2", "jan"])

    def test_buckets_use_utc(self):
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2026-03-01 23:30 UTC, although the local date is 2 March.
            art("offset", datetime(2026, 3, 2, 1, 30, tzinfo=plus_two)),
            art("utc", at(2026, 3, 1, 23, 45)),
        ]
        plan = plan_retention(items, policy(daily=5))
        self.assertEqual(names(plan.keep), ["utc"])
        self.assertEqual(names(plan.prune), ["offset"])

    def test_tiers_combine_and_report_reasons(self):
        items = [art("new", at(2026, 3, 2, 10)), art("old", at(2026, 2, 2, 10))]
        plan = plan_retention(
            items, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2, keep_latest=1)
        )
        self.assertEqual(
            plan.reasons,
            (
                ("new", ("latest", "hourly", "daily", "weekly", "monthly")),
                ("old", ("monthly",)),
            ),
        )


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            art("pin", at(2026, 1, 1), 100, pinned=True),
            art("mid", at(2026, 2, 1), 20),
            art("new", at(2026, 3, 1), 3),
        ]

    def test_pinned_kept_with_all_counts_zero(self):
        plan = plan_retention(self.items, policy())
        self.assertEqual(names(plan.keep), ["pin"])
        self.assertEqual(names(plan.prune), ["new", "mid"])
        self.assertEqual(plan.reclaimed_bytes, 23)
        self.assertEqual(plan.kept_bytes, 100)

    def test_latest_floor_with_all_tiers_zero(self):
        plan = plan_retention(self.items, policy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["new", "mid", "pin"])
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_default_policy_keeps_newest(self):
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new", "pin"])
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_floor_larger_than_input(self):
        self.assertEqual(plan_retention(self.items, policy(keep_latest=10)).prune, ())

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_equal_timestamps_are_order_independent(self):
        items = [art("b", at(2026, 1, 1)), art("a", at(2026, 1, 1))]
        for order in (items, items[::-1]):
            self.assertEqual(names(plan_retention(order, RetentionPolicy()).keep), ["a"])

    def test_accepts_generator(self):
        plan = plan_retention((item for item in self.items), policy())
        self.assertEqual(plan.reclaimed_bytes, 23)


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            art("pin", at(2026, 1, 1), 100, pinned=True),
            art("mid", at(2026, 2, 1), 20),
            art("new", at(2026, 3, 1), 3),
        ]
        self.policy = RetentionPolicy()
        self.plan = plan_retention(self.items, self.policy)

    def assert_unsafe(self, message: str, **changes):
        plan = dataclasses.replace(self.plan, **changes)
        with self.assertRaisesRegex(RetentionSafetyError, message):
            verify_retention_plan(plan, self.items, self.policy)

    def test_valid_plan_passes(self):
        self.assertIsNone(verify_retention_plan(self.plan, self.items, self.policy))

    def test_pruning_pinned_or_latest_fails(self):
        for item in (self.items[0], self.items[2]):
            self.assert_unsafe("protected", prune=(*self.plan.prune, item))

    def test_missing_artifact_fails(self):
        self.assert_unsafe("exactly once", prune=(), reclaimed_bytes=0)

    def test_altered_artifact_fails(self):
        altered = art("mid", at(2026, 2, 1), 999)
        self.assert_unsafe("alters", prune=(altered,), reclaimed_bytes=999)

    def test_wrong_totals_fail(self):
        self.assert_unsafe("reclaimed_bytes", reclaimed_bytes=21)
        self.assert_unsafe("kept_bytes", kept_bytes=0)


class ValidationTests(unittest.TestCase):
    def test_bad_artifact_values(self):
        for args in (
            ("", at(2026, 1, 1), 1),
            ("a", datetime(2026, 1, 1), 1),
            ("a", at(2026, 1, 1), -1),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Artifact(*args)

    def test_bad_artifact_types(self):
        for args in (
            (1, at(2026, 1, 1), 1),
            ("a", "2026-01-01", 1),
            ("a", at(2026, 1, 1), 1.5),
            ("a", at(2026, 1, 1), True),
            ("a", at(2026, 1, 1), 1, "yes"),
        ):
            with self.subTest(args=args), self.assertRaises(TypeError):
                Artifact(*args)

    def test_bad_policy(self):
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{field: -1})
                with self.assertRaises(TypeError):
                    RetentionPolicy(**{field: 1.0})

    def test_bad_plan_arguments(self):
        item = art("a", at(2026, 1, 1))
        with self.assertRaises(ValueError):
            plan_retention([item, item], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention(["a"], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([item], None)


if __name__ == "__main__":
    unittest.main()
