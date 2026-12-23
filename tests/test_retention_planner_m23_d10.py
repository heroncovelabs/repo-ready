import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_d10 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *when: int, size: int = 1, pinned: bool = False) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=UTC), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestTiers(unittest.TestCase):
    def assert_kept(
        self, artifacts: list[Artifact], policy: RetentionPolicy, expected: list[str]
    ) -> None:
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), expected)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_hourly_boundary(self) -> None:
        items = [
            art("a", 2026, 3, 10, 10, 0, 0),
            art("b", 2026, 3, 10, 9, 59, 59),
            art("c", 2026, 3, 10, 9, 0, 0),
            art("d", 2026, 3, 10, 8, 59, 59),
        ]
        self.assert_kept(items, RetentionPolicy(hourly=2, min_latest=0), ["a", "b"])

    def test_daily_boundary(self) -> None:
        items = [
            art("a", 2026, 3, 11, 0, 0),
            art("b", 2026, 3, 10, 23, 59, 59),
            art("c", 2026, 3, 10, 0, 0),
            art("d", 2026, 3, 9, 12),
        ]
        self.assert_kept(items, RetentionPolicy(daily=2, min_latest=0), ["a", "b"])

    def test_weekly_boundary_uses_iso_weeks_across_years(self) -> None:
        items = [
            art("mon", 2026, 1, 5),
            art("sun", 2026, 1, 4, 23, 59),
            art("old_year", 2025, 12, 29),
            art("prior", 2025, 12, 28),
        ]
        self.assert_kept(
            items, RetentionPolicy(weekly=3, min_latest=0), ["mon", "sun", "prior"]
        )

    def test_monthly_boundary_skips_empty_months(self) -> None:
        items = [
            art("a", 2026, 5, 1),
            art("b", 2026, 2, 28, 23, 59),
            art("c", 2026, 2, 1),
            art("d", 2025, 2, 15),
        ]
        self.assert_kept(
            items, RetentionPolicy(monthly=3, min_latest=0), ["a", "b", "d"]
        )

    def test_tiers_combine_and_report_reasons(self) -> None:
        items = [
            art("a", 2026, 3, 10, 12),
            art("b", 2026, 3, 10, 11),
            art("c", 2026, 3, 9, 11),
            art("d", 2026, 2, 1),
        ]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=2)
        plan = plan_retention(items, policy)
        self.assertEqual(
            plan.reasons,
            (
                ("a", ("latest", "hourly", "daily", "weekly", "monthly")),
                ("b", ("hourly",)),
                ("c", ("daily",)),
                ("d", ("monthly",)),
            ),
        )
        self.assertEqual(plan.prune, ())

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            Artifact("a", datetime(2026, 3, 11, 1, 0, tzinfo=plus_two), 1),
            art("b", 2026, 3, 10, 22),
            art("c", 2026, 3, 9, 22),
        ]
        # "a" is 2026-03-10 23:00 UTC, the same day as "b".
        self.assert_kept(items, RetentionPolicy(daily=2, min_latest=0), ["a", "c"])


class TestProtection(unittest.TestCase):
    def test_floor_applies_when_counts_are_zero(self) -> None:
        items = [art("old", 2026, 1, 1), art("new", 2026, 1, 3), art("mid", 2026, 1, 2)]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), ["new", "mid"])
        self.assertEqual(names(plan.prune), ["old"])

    def test_default_floor_keeps_newest(self) -> None:
        items = [art("old", 2026, 1, 1), art("new", 2026, 1, 2)]
        self.assertEqual(names(plan_retention(items, RetentionPolicy()).keep), ["new"])

    def test_floor_larger_than_inventory(self) -> None:
        plan = plan_retention([art("a", 2026, 1, 1)], RetentionPolicy(min_latest=5))
        self.assertEqual(plan.prune, ())

    def test_pinned_survives_zero_counts_and_zero_floor(self) -> None:
        items = [
            art("pin", 2020, 1, 1, size=7, pinned=True),
            art("new", 2026, 1, 1, size=5),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), ["pin"])
        self.assertEqual(plan.reasons, (("pin", ("pinned",)),))
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_equal_timestamps_break_ties_by_name(self) -> None:
        items = [art("b", 2026, 1, 1), art("a", 2026, 1, 1)]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan, plan_retention(reversed(items), RetentionPolicy()))


class TestBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self) -> None:
        items = [
            art("a", 2026, 1, 4, size=1000),
            art("b", 2026, 1, 3, size=200),
            art("c", 2026, 1, 2, size=30, pinned=True),
            art("d", 2026, 1, 1, size=4),
        ]
        plan = plan_retention(iter(items), RetentionPolicy())
        self.assertEqual(names(plan.prune), ["b", "d"])
        self.assertEqual(plan.reclaimed_bytes, 204)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan, RetentionPlan((), (), (), 0))


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.new = art("new", 2026, 1, 3, size=1)
        self.pin = art("pin", 2026, 1, 2, size=2, pinned=True)
        self.old = art("old", 2026, 1, 1, size=4)
        self.items = [self.new, self.pin, self.old]
        self.policy = RetentionPolicy()
        self.plan = plan_retention(self.items, self.policy)

    def assert_unsafe(self, **changes: object) -> None:
        bad = dataclasses.replace(self.plan, **changes)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, self.items, self.policy)

    def test_valid_plan(self) -> None:
        verify_plan(self.plan, self.items, self.policy)

    def test_pinned_in_prune(self) -> None:
        self.assert_unsafe(
            keep=(self.new,), prune=(self.pin, self.old), reclaimed_bytes=6
        )

    def test_latest_in_prune(self) -> None:
        self.assert_unsafe(
            keep=(self.pin,), prune=(self.new, self.old), reclaimed_bytes=5
        )

    def test_tier_protected_in_prune(self) -> None:
        with self.assertRaises(RetentionSafetyError):
            verify_plan(self.plan, self.items, RetentionPolicy(daily=3))

    def test_pin_stripped_from_pruned_copy(self) -> None:
        stripped = dataclasses.replace(self.pin, pinned=False)
        self.assert_unsafe(
            keep=(self.new,), prune=(stripped, self.old), reclaimed_bytes=6
        )

    def test_missing_artifact(self) -> None:
        self.assert_unsafe(prune=(), reclaimed_bytes=0)

    def test_repeated_artifact(self) -> None:
        self.assert_unsafe(prune=(self.old, self.old), reclaimed_bytes=8)

    def test_wrong_byte_total(self) -> None:
        self.assert_unsafe(reclaimed_bytes=5)


class TestValidation(unittest.TestCase):
    def test_bad_artifacts(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        plus_one = timezone(timedelta(hours=1))
        for args in (
            ("", when, 1),
            ("a", datetime(2026, 1, 1), 1),
            ("a", "2026-01-01", 1),
            ("a", datetime(1, 1, 1, tzinfo=plus_one), 1),
            ("a", when, -1),
            ("a", when, 1.5),
            ("a", when, True),
            ("a", when, 1, "false"),
        ):
            with self.subTest(args=args), self.assertRaises(RetentionError):
                Artifact(*args)  # type: ignore[arg-type]

    def test_bad_policy(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RetentionError):
                        RetentionPolicy(**{field: value})

    def test_duplicate_names(self) -> None:
        items = [art("a", 2026, 1, 2), art("a", 2026, 1, 1)]
        with self.assertRaises(RetentionError):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
