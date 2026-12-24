import dataclasses
import itertools
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_c10 import (
    Artifact,
    RetentionDecision,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_retention_plan,
)


def at(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


def art(artifact_id: str, when: datetime, size: int = 1, pinned: bool = False) -> Artifact:
    return Artifact(artifact_id, when, size, pinned)


def only(**counts: int) -> RetentionPolicy:
    return RetentionPolicy(keep_latest=0, **counts)


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2025, 1, 1), 1)

    def test_rejects_bad_artifact_fields(self) -> None:
        now = at(2025, 1, 1)
        for args, error in (
            ((1, now, 1), TypeError),
            (("", now, 1), ValueError),
            (("a", "2025-01-01", 1), TypeError),
            (("a", now, 1.5), TypeError),
            (("a", now, True), TypeError),
            (("a", now, -1), ValueError),
            (("a", now, 1, "yes"), TypeError),
        ):
            with self.subTest(args=args), self.assertRaises(error):
                Artifact(*args)

    def test_rejects_bad_policy_counts(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{name: -1})
                with self.assertRaises(TypeError):
                    RetentionPolicy(**{name: True})
                with self.assertRaises(TypeError):
                    RetentionPolicy(**{name: 1.0})

    def test_rejects_bad_planner_input(self) -> None:
        one = art("a", at(2025, 1, 1))
        with self.assertRaises(ValueError):
            plan_retention([one, one], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention(["a"], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([one], {"daily": 1})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            art("a", at(2025, 1, 1, 10, 0, 0)),
            art("b", at(2025, 1, 1, 9, 59, 59)),
            art("c", at(2025, 1, 1, 9, 0, 0)),
        ]
        plan = plan_retention(items, only(hourly=2))
        self.assertEqual(plan.keep_ids, ("a", "b"))
        self.assertEqual(plan.prune_ids, ("c",))

    def test_daily_boundary_skips_empty_days(self) -> None:
        items = [
            art("a", at(2025, 1, 10, 0, 0)),
            art("b", at(2025, 1, 2, 23, 59)),
            art("c", at(2025, 1, 2, 0, 0)),
            art("d", at(2025, 1, 1, 12, 0)),
        ]
        plan = plan_retention(items, only(daily=2))
        self.assertEqual(plan.keep_ids, ("a", "b"))

    def test_weekly_uses_iso_weeks_across_years(self) -> None:
        items = [
            art("sun-w01", at(2025, 1, 5)),
            art("mon-w01", at(2024, 12, 30)),
            art("sun-w52", at(2024, 12, 29)),
        ]
        plan = plan_retention(items, only(weekly=2))
        self.assertEqual(plan.keep_ids, ("sun-w01", "sun-w52"))

    def test_monthly_boundary(self) -> None:
        items = [
            art("a", at(2025, 2, 1)),
            art("b", at(2025, 1, 31, 23, 59)),
            art("c", at(2025, 1, 1)),
            art("d", at(2024, 1, 15)),
        ]
        plan = plan_retention(items, only(monthly=3))
        self.assertEqual(plan.keep_ids, ("a", "b", "d"))

    def test_buckets_are_computed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2024-12-31 23:00 UTC, although the local date is 2025-01-01.
            art("offset", datetime(2025, 1, 1, 1, 0, tzinfo=plus_two)),
            art("utc", at(2024, 12, 31, 12, 0)),
        ]
        plan = plan_retention(items, only(daily=2))
        self.assertEqual(plan.keep_ids, ("offset",))
        self.assertEqual(plan.prune_ids, ("utc",))

    def test_tiers_combine_and_report_reasons(self) -> None:
        items = [art("a", at(2025, 3, 1)), art("b", at(2025, 2, 1))]
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2)
        plan = plan_retention(items, policy)
        self.assertEqual(
            plan.to_dict(),
            {
                "keep": [
                    {
                        "id": "a",
                        "reasons": ["latest", "hourly", "daily", "weekly", "monthly"],
                    },
                    {"id": "b", "reasons": ["monthly"]},
                ],
                "prune": [],
                "reclaimed_bytes": 0,
            },
        )


class TestSafety(unittest.TestCase):
    def test_zero_counts_still_keep_latest_one_by_default(self) -> None:
        items = [art("old", at(2025, 1, 1), 5), art("new", at(2025, 1, 2), 7)]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(plan.keep_ids, ("new",))
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_latest_floor_keeps_n_newest(self) -> None:
        items = [art(str(day), at(2025, 1, day)) for day in range(1, 5)]
        plan = plan_retention(items, RetentionPolicy(keep_latest=3))
        self.assertEqual(plan.keep_ids, ("4", "3", "2"))
        plan = plan_retention(items, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())

    def test_pinned_is_kept_with_all_counts_zero(self) -> None:
        items = [
            art("new", at(2025, 1, 2), 10),
            art("pin", at(2020, 1, 1), 20, pinned=True),
            art("old", at(2024, 1, 1), 30),
        ]
        plan = plan_retention(items, only())
        self.assertEqual(plan.keep, (RetentionDecision(items[1], ("pinned",)),))
        self.assertEqual(plan.prune_ids, ("new", "old"))
        self.assertEqual(plan.reclaimed_bytes, 40)

    def test_empty_input(self) -> None:
        self.assertEqual(plan_retention([], RetentionPolicy()), RetentionPlan((), (), 0))

    def test_result_ignores_input_order_and_breaks_ties_by_id(self) -> None:
        items = [art(name, at(2025, 1, 1)) for name in ("c", "a", "b")]
        for order in itertools.permutations(items):
            plan = plan_retention(order, RetentionPolicy())
            self.assertEqual(plan.keep_ids, ("a",))
            self.assertEqual(plan.prune_ids, ("b", "c"))

    def test_accepts_generator(self) -> None:
        plan = plan_retention(
            (art(str(day), at(2025, 1, day), 100) for day in (1, 2, 3)),
            RetentionPolicy(),
        )
        self.assertEqual(plan.reclaimed_bytes, 200)


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.new = art("new", at(2025, 1, 3), 1)
        self.pin = art("pin", at(2025, 1, 2), 2, pinned=True)
        self.old = art("old", at(2025, 1, 1), 4)
        self.items = [self.new, self.pin, self.old]
        self.policy = RetentionPolicy()
        self.plan = plan_retention(self.items, self.policy)

    def assert_unsafe(self, **changes: object) -> None:
        bad = dataclasses.replace(self.plan, **changes)
        with self.assertRaises(RetentionSafetyError):
            verify_retention_plan(bad, self.items, self.policy)

    def test_accepts_planned_result(self) -> None:
        verify_retention_plan(self.plan, self.items, self.policy)
        self.assertEqual(self.plan.reclaimed_bytes, 4)

    def test_rejects_pruned_pinned_artifact(self) -> None:
        self.assert_unsafe(
            keep=self.plan.keep[:1], prune=(self.pin, self.old), reclaimed_bytes=6
        )

    def test_rejects_pruned_latest_artifact(self) -> None:
        self.assert_unsafe(
            keep=self.plan.keep[1:], prune=(self.new, self.old), reclaimed_bytes=5
        )

    def test_rejects_missing_artifact(self) -> None:
        self.assert_unsafe(prune=(), reclaimed_bytes=0)

    def test_rejects_duplicated_artifact(self) -> None:
        self.assert_unsafe(prune=(self.old, self.old), reclaimed_bytes=8)

    def test_rejects_wrong_byte_count(self) -> None:
        self.assert_unsafe(reclaimed_bytes=3)


if __name__ == "__main__":
    unittest.main()
