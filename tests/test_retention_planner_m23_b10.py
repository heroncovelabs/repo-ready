import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def make(name: str, *when: int, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=UTC), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


def floorless(**counts: int) -> RetentionPolicy:
    return RetentionPolicy(keep_latest=0, **counts)


class TestBuckets(unittest.TestCase):
    def assert_kept(
        self, items: list[Artifact], policy: RetentionPolicy, expected: list[str]
    ) -> None:
        self.assertEqual(names(plan_retention(items, policy).keep), expected)

    def test_hourly_boundary_and_newest_per_bucket(self) -> None:
        items = [
            make("a", 2024, 5, 1, 9, 59, 59),
            make("b", 2024, 5, 1, 10, 0, 0),
            make("c", 2024, 5, 1, 10, 59, 59),
        ]
        self.assert_kept(items, floorless(hourly=2), ["c", "a"])
        self.assert_kept(items, floorless(hourly=1), ["c"])

    def test_daily_boundary_counts_only_non_empty_days(self) -> None:
        items = [
            make("old", 2024, 1, 1, 12),
            make("late", 2024, 3, 1, 23, 59, 59),
            make("midnight", 2024, 3, 2, 0, 0, 0),
        ]
        self.assert_kept(items, floorless(daily=3), ["midnight", "late", "old"])
        self.assert_kept(items, floorless(daily=2), ["midnight", "late"])

    def test_weekly_uses_iso_weeks_across_new_year(self) -> None:
        items = [
            make("sun", 2024, 12, 29, 23),
            make("mon", 2024, 12, 30, 0),
            make("jan", 2025, 1, 5, 23),
        ]
        self.assert_kept(items, floorless(weekly=5), ["jan", "sun"])

    def test_monthly_boundary(self) -> None:
        items = [
            make("jan-early", 2024, 1, 1),
            make("jan-end", 2024, 1, 31, 23, 59, 59),
            make("feb", 2024, 2, 1),
        ]
        self.assert_kept(items, floorless(monthly=2), ["feb", "jan-end"])

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2024-03-01 23:30 UTC, despite the local date being March 2.
            Artifact("offset", datetime(2024, 3, 2, 1, 30, tzinfo=plus_two), 1),
            make("utc", 2024, 3, 1, 8),
        ]
        self.assert_kept(items, floorless(daily=5), ["offset"])

    def test_tiers_combine_and_report_reasons(self) -> None:
        items = [make("new", 2024, 2, 2), make("old", 2024, 1, 2)]
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2)
        plan = plan_retention(items, policy)
        self.assertEqual(
            plan.reasons,
            (
                ("new", ("latest", "hourly", "daily", "weekly", "monthly")),
                ("old", ("monthly",)),
            ),
        )

    def test_equal_timestamps_break_ties_by_name(self) -> None:
        items = [make("b", 2024, 1, 1), make("a", 2024, 1, 1)]
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertEqual((names(plan.keep), names(plan.prune)), (["a"], ["b"]))
        self.assertEqual(plan, plan_retention(reversed(items), RetentionPolicy(daily=1)))


class TestProtectionAndBytes(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            make("v1", 2024, 1, 1, size=100, pinned=True),
            make("v2", 2024, 1, 2, size=200),
            make("v3", 2024, 1, 3, size=300),
            make("v4", 2024, 1, 4, size=400),
        ]

    def test_floor_and_pins_survive_zero_counts(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["v4", "v3", "v1"])
        self.assertEqual(names(plan.prune), ["v2"])
        self.assertEqual(plan.reclaimed_bytes, 200)
        self.assertEqual(
            plan.reasons,
            (("v4", ("latest",)), ("v3", ("latest",)), ("v1", ("pinned",))),
        )

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["v4", "v1"])
        self.assertEqual(plan.reclaimed_bytes, 500)

    def test_pins_survive_without_floor(self) -> None:
        plan = plan_retention(self.items, floorless())
        self.assertEqual(names(plan.keep), ["v1"])
        self.assertEqual(plan.reclaimed_bytes, 900)

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=10))
        self.assertEqual((plan.prune, plan.reclaimed_bytes), ((), 0))

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan, RetentionPlan((), (), (), 0))

    def test_verify_rejects_pruned_protected_artifacts(self) -> None:
        v1, v2, v3, v4 = self.items
        cases = (
            (RetentionPolicy(), v1),  # pinned
            (RetentionPolicy(), v4),  # safety floor
            (floorless(daily=2), v3),  # bucket selection
        )
        for policy, victim in cases:
            with self.subTest(victim=victim.name):
                keep = tuple(a for a in self.items if a != victim)
                bad = RetentionPlan(keep, (victim,), (), victim.size_bytes)
                with self.assertRaisesRegex(RetentionSafetyError, victim.name):
                    verify_plan(bad, self.items, policy)

    def test_verify_rejects_incomplete_plan_and_wrong_bytes(self) -> None:
        policy = RetentionPolicy()
        plan = plan_retention(self.items, policy)
        for bad in (
            dataclasses.replace(plan, prune=plan.prune[1:]),
            dataclasses.replace(plan, keep=plan.keep + plan.keep[:1]),
            dataclasses.replace(plan, reclaimed_bytes=plan.reclaimed_bytes + 1),
        ):
            with self.assertRaises(RetentionSafetyError):
                verify_plan(bad, self.items, policy)


class TestValidation(unittest.TestCase):
    def test_bad_artifacts(self) -> None:
        now = datetime(2024, 1, 1, tzinfo=UTC)
        cases = (
            ("", now, 1, False),
            ("a", datetime(2024, 1, 1), 1, False),
            ("a", "2024-01-01", 1, False),
            ("a", datetime.min.replace(tzinfo=timezone(timedelta(hours=1))), 1, False),
            ("a", now, -1, False),
            ("a", now, 1.5, False),
            ("a", now, True, False),
            ("a", now, 1, "yes"),
        )
        for args in cases:
            with self.subTest(args=args), self.assertRaises(RetentionError):
                Artifact(*args)  # type: ignore[arg-type]

    def test_bad_policy_counts(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(RetentionError, field):
                        RetentionPolicy(**{field: value})  # type: ignore[arg-type]

    def test_duplicate_names(self) -> None:
        items = [make("a", 2024, 1, 1, pinned=True), make("a", 2024, 1, 2)]
        with self.assertRaisesRegex(RetentionError, "duplicate"):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
