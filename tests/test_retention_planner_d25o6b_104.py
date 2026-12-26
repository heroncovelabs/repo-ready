import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_104 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def art(name: str, *when: int, size: int = 1, pinned: bool = False) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=timezone.utc), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


def tier_only(**counts: int) -> RetentionPolicy:
    return RetentionPolicy(keep_latest=0, **counts)


class TestBuckets(unittest.TestCase):
    def assert_kept(
        self, items: list[Artifact], policy: RetentionPolicy, expected: list[str]
    ) -> None:
        plan = plan_retention(items, policy)
        self.assertEqual(names(plan.keep), expected)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(items))

    def test_hourly_boundary(self) -> None:
        items = [
            art("a", 2026, 3, 1, 9, 59, 59),
            art("b", 2026, 3, 1, 10, 0, 0),
            art("c", 2026, 3, 1, 10, 59, 59),
        ]
        self.assert_kept(items, tier_only(hourly=2), ["c", "a"])

    def test_daily_boundary_and_gaps(self) -> None:
        items = [
            art("old", 2026, 1, 1, 12),
            art("a", 2026, 3, 1, 23, 59, 59),
            art("b", 2026, 3, 2, 0, 0, 0),
        ]
        self.assert_kept(items, tier_only(daily=3), ["b", "a", "old"])
        self.assert_kept(items, tier_only(daily=1), ["b"])

    def test_weekly_uses_iso_weeks_across_new_year(self) -> None:
        items = [
            art("sun", 2026, 12, 27, 23),
            art("mon", 2026, 12, 28, 0),
            art("jan", 2027, 1, 3, 23),
            art("next", 2027, 1, 4, 0),
        ]
        self.assert_kept(items, tier_only(weekly=3), ["next", "jan", "sun"])

    def test_monthly_boundary(self) -> None:
        items = [
            art("dec", 2025, 12, 31, 23, 59),
            art("jan1", 2026, 1, 1),
            art("jan31", 2026, 1, 31, 23, 59),
            art("feb", 2026, 2, 1),
        ]
        self.assert_kept(items, tier_only(monthly=3), ["feb", "jan31", "dec"])

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus2 = timezone(timedelta(hours=2))
        items = [
            # 2026-02-28 23:00 UTC despite the local March date.
            Artifact("local", datetime(2026, 3, 1, 1, tzinfo=plus2), 1),
            art("feb", 2026, 2, 28, 22),
            art("mar", 2026, 3, 1, 0),
        ]
        self.assert_kept(items, tier_only(daily=2), ["mar", "local"])

    def test_tiers_combine_and_report_reasons(self) -> None:
        items = [art("new", 2026, 3, 2, 10), art("old", 2026, 2, 1)]
        plan = plan_retention(
            items, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2)
        )
        self.assertEqual(
            plan.reasons,
            (
                ("new", ("latest", "hourly", "daily", "weekly", "monthly")),
                ("old", ("monthly",)),
            ),
        )

    def test_equal_timestamps_are_order_independent(self) -> None:
        items = [art("b", 2026, 1, 1), art("a", 2026, 1, 1)]
        for ordering in (items, items[::-1]):
            self.assert_kept(ordering, tier_only(hourly=1), ["a"])


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("pin", 2025, 1, 1, size=1000, pinned=True),
            art("a", 2026, 1, 1, size=10),
            art("b", 2026, 1, 2, size=20),
            art("c", 2026, 1, 3, size=40),
        ]

    def test_zero_counts_keep_pinned_and_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["c", "pin"])
        self.assertEqual(names(plan.prune), ["b", "a"])
        self.assertEqual(plan.reclaimed_bytes, 30)
        self.assertEqual(plan.reasons, (("c", ("latest",)), ("pin", ("pinned",))))

    def test_latest_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), ["c", "b", "a", "pin"])
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_floor_larger_than_inventory(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=99))
        self.assertEqual(plan.prune, ())

    def test_pinned_survives_disabled_floor(self) -> None:
        plan = plan_retention(iter(self.items), tier_only())
        self.assertEqual(names(plan.keep), ["pin"])
        self.assertEqual(plan.reclaimed_bytes, 70)

    def test_empty_inventory(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy()), RetentionPlan((), (), (), 0)
        )

    def test_verify_rejects_pruned_protected_artifacts(self) -> None:
        pin, a, b, c = self.items
        for bad in (
            RetentionPlan((c,), (b, a, pin), (), 1030),
            RetentionPlan((pin,), (c, b, a), (), 70),
        ):
            with self.assertRaisesRegex(RetentionSafetyError, "protected"):
                verify_plan(bad, self.items, RetentionPolicy())

    def test_verify_rejects_mismatched_plans(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        for bad in (
            dataclasses.replace(plan, reclaimed_bytes=31),
            dataclasses.replace(plan, prune=plan.prune[:1]),
            dataclasses.replace(plan, keep=plan.keep + plan.prune[:1]),
        ):
            with self.assertRaises(RetentionSafetyError):
                verify_plan(bad, self.items, RetentionPolicy())

    def test_verify_detects_newly_pinned_artifact(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        changed = [dataclasses.replace(i, pinned=True) for i in self.items]
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan, changed, RetentionPolicy())


class TestErrors(unittest.TestCase):
    def test_invalid_artifacts(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for args in (
            ("", when, 1),
            ("a", datetime(2026, 1, 1), 1),
            ("a", "2026-01-01", 1),
            ("a", when, -1),
            ("a", when, 1.5),
            ("a", when, True),
            ("a", when, 1, "yes"),
        ):
            with self.subTest(args=args), self.assertRaises(RetentionError):
                Artifact(*args)  # type: ignore[arg-type]

    def test_invalid_policy_counts(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RetentionError):
                        RetentionPolicy(**{field: value})

    def test_duplicate_names(self) -> None:
        items = [art("a", 2026, 1, 1), art("a", 2026, 1, 2)]
        with self.assertRaisesRegex(RetentionError, "duplicate"):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
