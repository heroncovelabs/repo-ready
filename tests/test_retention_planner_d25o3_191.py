import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_191 import (
    Artifact,
    RetentionPlan,
    RetentionPlanError,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(
    name: str, *when: int, size: int = 1, pinned: bool = False
) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=UTC), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


def only(**counts: int) -> RetentionPolicy:
    return RetentionPolicy(min_latest=0, **counts)


class TestBuckets(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        items = [
            art("a", 2026, 3, 1, 9, 59, 59),
            art("b", 2026, 3, 1, 10, 0, 0),
            art("c", 2026, 3, 1, 10, 59, 59),
        ]
        plan = plan_retention(items, only(hourly=2))
        self.assertEqual(names(plan.keep), ["c", "a"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_day_boundary_and_gaps(self) -> None:
        items = [
            art("old", 2026, 1, 1, 12),
            art("a", 2026, 3, 1, 23, 59, 59),
            art("b", 2026, 3, 2, 0, 0, 0),
        ]
        plan = plan_retention(items, only(daily=3))
        self.assertEqual(names(plan.keep), ["b", "a", "old"])
        self.assertEqual(names(plan_retention(items, only(daily=1)).keep), ["b"])

    def test_iso_week_spans_new_year(self) -> None:
        # 2025-12-29 (Mon) to 2026-01-04 (Sun) is ISO week 2026-W01.
        items = [
            art("sun-before", 2025, 12, 28),
            art("mon", 2025, 12, 29),
            art("sun", 2026, 1, 4, 23),
        ]
        plan = plan_retention(items, only(weekly=5))
        self.assertEqual(names(plan.keep), ["sun", "sun-before"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_month_boundary(self) -> None:
        items = [
            art("jan-early", 2026, 1, 1),
            art("jan-late", 2026, 1, 31, 23, 59),
            art("feb", 2026, 2, 1),
        ]
        plan = plan_retention(items, only(monthly=2))
        self.assertEqual(names(plan.keep), ["feb", "jan-late"])

    def test_tiers_combine_with_ordered_reasons(self) -> None:
        items = [art("new", 2026, 5, 5, 5, pinned=True), art("old", 2026, 4, 4)]
        plan = plan_retention(
            items, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2)
        )
        self.assertEqual(
            plan.reasons,
            (
                ("new", ("pinned", "latest", "hourly", "daily", "weekly", "monthly")),
                ("old", ("monthly",)),
            ),
        )

    def test_non_utc_offsets_bucket_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2026-02-28 23:00 UTC despite the local March date.
            Artifact("local", datetime(2026, 3, 1, 1, tzinfo=plus_two), 1),
            art("feb", 2026, 2, 28, 22),
            art("mar", 2026, 3, 1, 0),
        ]
        plan = plan_retention(items, only(monthly=2))
        self.assertEqual(names(plan.keep), ["mar", "local"])
        self.assertEqual(names(plan.prune), ["feb"])


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("a", 2026, 1, 1, size=100, pinned=True),
            art("b", 2026, 1, 2, size=20),
            art("c", 2026, 1, 3, size=3),
            art("d", 2026, 1, 4, size=4000),
        ]

    def test_zero_counts_keep_pinned_and_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), ["d", "c", "a"])
        self.assertEqual(names(plan.prune), ["b"])
        self.assertEqual(plan.reclaimed_bytes, 20)
        self.assertEqual(plan.reasons[-1], ("a", ("pinned",)))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["d", "a"])
        self.assertEqual(plan.reclaimed_bytes, 23)

    def test_zero_floor_keeps_only_pinned(self) -> None:
        plan = plan_retention(self.items, only())
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan.reclaimed_bytes, 4023)

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=10))
        self.assertEqual((plan.prune, plan.reclaimed_bytes), ((), 0))

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_ties_ordered_by_name_regardless_of_input_order(self) -> None:
        items = [art("y", 2026, 1, 1), art("x", 2026, 1, 1)]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["x"])
        self.assertEqual(plan, plan_retention(reversed(items), RetentionPolicy()))


class TestVerify(unittest.TestCase):
    def make_plan(
        self,
        keep: tuple[Artifact, ...],
        prune: tuple[Artifact, ...],
        reclaimed: int,
        min_latest: int = 0,
    ) -> RetentionPlan:
        policy = RetentionPolicy(min_latest=min_latest)
        return RetentionPlan(policy, keep, prune, (), reclaimed)

    def assert_unsafe(self, plan: RetentionPlan, message: str) -> None:
        with self.assertRaisesRegex(RetentionSafetyError, message):
            verify_plan(plan)

    def test_pinned_in_prune(self) -> None:
        item = art("a", 2026, 1, 1, pinned=True)
        self.assert_unsafe(self.make_plan((), (item,), 1), "pinned")

    def test_latest_in_prune(self) -> None:
        item = art("a", 2026, 1, 1)
        self.assert_unsafe(self.make_plan((), (item,), 1, min_latest=1), "latest-N")

    def test_kept_name_in_prune(self) -> None:
        item = art("a", 2026, 1, 1)
        self.assert_unsafe(self.make_plan((item,), (item,), 1), "protected")

    def test_wrong_byte_total(self) -> None:
        item = art("a", 2026, 1, 1, size=5)
        self.assert_unsafe(self.make_plan((), (item,), 4), "reclaimed_bytes")


class TestValidation(unittest.TestCase):
    def test_invalid_artifacts(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        cases = [
            ("", when, 1, False),
            ("a", datetime(2026, 1, 1), 1, False),
            ("a", "2026-01-01", 1, False),
            ("a", when, -1, False),
            ("a", when, 1.5, False),
            ("a", when, True, False),
            ("a", when, 1, "no"),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(RetentionPlanError):
                Artifact(*case)  # type: ignore[arg-type]

    def test_invalid_policy_counts(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(RetentionPlanError, field):
                        RetentionPolicy(**{field: value})

    def test_duplicate_names(self) -> None:
        items = [art("a", 2026, 1, 1), art("a", 2026, 1, 2)]
        with self.assertRaisesRegex(RetentionPlanError, "unique"):
            plan_retention(items, RetentionPolicy())

    def test_plan_is_frozen(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.reclaimed_bytes = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
