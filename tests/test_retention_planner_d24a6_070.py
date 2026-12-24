import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_070 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(
    name: str,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    *,
    year: int = 2026,
    size: int = 1,
    pinned: bool = False,
) -> Artifact:
    when = datetime(year, month, day, hour, minute, tzinfo=UTC)
    return Artifact(name, when, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


def kept(artifacts: list[Artifact], **counts: int) -> list[str]:
    counts.setdefault("min_latest", 0)
    return names(plan_retention(artifacts, RetentionPolicy(**counts)).keep)


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary_keeps_newest_per_hour(self) -> None:
        items = [
            art("a", 3, 1, 9, 59),
            art("b", 3, 1, 10, 0),
            art("c", 3, 1, 10, 59),
        ]
        self.assertEqual(kept(items, hourly=2), ["c", "a"])
        self.assertEqual(kept(items, hourly=1), ["c"])

    def test_daily_boundary_skips_empty_days(self) -> None:
        items = [
            art("old", 3, 1, 12),
            art("late", 3, 5, 23, 59),
            art("midnight", 3, 6),
        ]
        self.assertEqual(kept(items, daily=3), ["midnight", "late", "old"])
        self.assertEqual(kept(items, daily=2), ["midnight", "late"])

    def test_weekly_boundary_is_monday(self) -> None:
        items = [art("sat", 1, 3), art("sun", 1, 4, 23), art("mon", 1, 5)]
        self.assertEqual(kept(items, weekly=5), ["mon", "sun"])

    def test_iso_week_spans_calendar_years(self) -> None:
        items = [art("dec", 12, 31), art("jan", 1, 1, year=2027)]
        self.assertEqual(kept(items, weekly=5), ["jan"])
        self.assertEqual(kept(items, monthly=5), ["jan", "dec"])

    def test_monthly_boundary_and_same_month_of_other_year(self) -> None:
        items = [
            art("y25", 2, 10, year=2025),
            art("jan", 1, 31, 23, 59),
            art("feb1", 2, 1),
            art("feb2", 2, 2),
        ]
        self.assertEqual(kept(items, monthly=3), ["feb2", "jan", "y25"])

    def test_rules_combine_and_report_reasons(self) -> None:
        items = [art("a", 3, 1), art("b", 3, 2), art("c", 3, 2, 1, pinned=True)]
        plan = plan_retention(items, RetentionPolicy(1, 2, 1, 1))
        self.assertEqual(
            plan.reasons,
            (
                ("c", ("pinned", "latest", "hourly", "daily", "weekly", "monthly")),
                ("a", ("daily",)),
            ),
        )
        self.assertEqual(names(plan.prune), ["b"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_and_ordered_in_utc(self) -> None:
        plus = timezone(timedelta(hours=2))
        # 2026-03-01 23:30 UTC, despite reading as March 2nd locally.
        offset = Artifact("offset", datetime(2026, 3, 2, 1, 30, tzinfo=plus), 1)
        items = [offset, art("utc", 3, 1, 23, 0), art("next", 3, 2, 0, 0)]
        self.assertEqual(kept(items, daily=5), ["next", "offset"])
        plan = plan_retention(items, RetentionPolicy(daily=5))
        self.assertIs(plan.keep[1].created_at, offset.created_at)

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1), 1)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_pinned_and_floor(self) -> None:
        items = [
            art("pin", 1, 1, pinned=True),
            art("a", 2, 1),
            art("b", 3, 1),
            art("c", 4, 1),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), ["c", "b", "pin"])
        self.assertEqual(names(plan.prune), ["a"])
        self.assertEqual(
            plan.reasons,
            (("c", ("latest",)), ("b", ("latest",)), ("pin", ("pinned",))),
        )

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention([art("a", 1, 1), art("b", 1, 2)], RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b"])

    def test_floor_larger_than_input(self) -> None:
        self.assertEqual(kept([art("a", 1, 1)], min_latest=10), ["a"])

    def test_pinned_do_not_reduce_floor(self) -> None:
        items = [art("a", 1, 1), art("b", 1, 2), art("p", 1, 3, pinned=True)]
        self.assertEqual(kept(items, min_latest=2), ["p", "b"])

    def test_verify_rejects_pruning_protected(self) -> None:
        pin = art("pin", 1, 1, pinned=True)
        new = art("new", 1, 2)
        policy = RetentionPolicy(min_latest=1)
        for plan in (
            RetentionPlan((new,), (pin,), (), 1),
            RetentionPlan((pin,), (new,), (), 1),
            # A pinned flag stripped from the plan must not hide the pin.
            RetentionPlan((new,), (dataclasses.replace(pin, pinned=False),), (), 1),
        ):
            with self.assertRaisesRegex(RetentionSafetyError, "protected"):
                verify_plan(plan, [pin, new], policy)

    def test_verify_rejects_inconsistent_plan(self) -> None:
        old, new = art("old", 1, 1), art("new", 1, 2)
        policy = RetentionPolicy()
        for plan in (
            RetentionPlan((new,), (), (), 0),
            RetentionPlan((new, old), (old,), (), 1),
            RetentionPlan((new,), (art("ghost", 1, 1),), (), 1),
            RetentionPlan((new,), (old,), (), 99),
        ):
            with self.assertRaises(RetentionSafetyError):
                verify_plan(plan, [old, new], policy)


class TestBytesAndDeterminism(unittest.TestCase):
    def test_reclaimed_bytes(self) -> None:
        items = [
            art("a", 1, 1, size=100),
            art("b", 1, 2, size=250),
            art("p", 1, 3, size=1000, pinned=True),
            art("n", 1, 4, size=7),
        ]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(plan.prune), ["b", "a"])
        self.assertEqual(plan.reclaimed_bytes, 350)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(1, 1, 1, 1))
        self.assertEqual(plan, RetentionPlan((), (), (), 0))

    def test_ties_and_input_order(self) -> None:
        items = [art("b", 1, 1), art("a", 1, 1), art("c", 1, 1)]
        policy = RetentionPolicy(daily=1)
        plan = plan_retention(items, policy)
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["b", "c"])
        self.assertEqual(plan, plan_retention(reversed(items), policy))

    def test_accepts_generator(self) -> None:
        plan = plan_retention((a for a in [art("a", 1, 1)]), RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a"])


class TestValidation(unittest.TestCase):
    def test_invalid_artifacts(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        for args in (
            ("", when, 1),
            ("a", "2026-01-01", 1),
            ("a", when, -1),
            ("a", when, 1.5),
            ("a", when, True),
            ("a", when, 1, "no"),
        ):
            with self.subTest(args=args), self.assertRaises(RetentionError):
                Artifact(*args)

    def test_invalid_policy(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RetentionError):
                        RetentionPolicy(**{field: value})

    def test_duplicate_names(self) -> None:
        with self.assertRaisesRegex(RetentionError, "duplicate artifact name: a"):
            plan_retention([art("a", 1, 1), art("a", 1, 2)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
