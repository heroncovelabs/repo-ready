import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_116 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def at(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


def art(name: str, when: datetime, size: int = 1, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(artifacts: tuple) -> list[str]:
    return [a.name for a in artifacts]


class TestBuckets(unittest.TestCase):
    def assert_kept(self, artifacts: list, expected: list[str], **counts: int) -> None:
        plan = plan_retention(artifacts, RetentionPolicy(min_latest=0, **counts))
        self.assertEqual(names(plan.keep), expected)

    def test_hour_boundary(self) -> None:
        items = [
            art("a", at(2025, 3, 1, 9, 59, 59)),
            art("b", at(2025, 3, 1, 10, 0, 0)),
            art("c", at(2025, 3, 1, 10, 59, 59)),
        ]
        self.assert_kept(items, ["c", "a"], hourly=2)

    def test_day_boundary_and_empty_buckets_do_not_count(self) -> None:
        items = [
            art("old", at(2025, 1, 1, 12)),
            art("late", at(2025, 3, 1, 23, 59, 59)),
            art("midnight", at(2025, 3, 2)),
        ]
        self.assert_kept(items, ["midnight", "late", "old"], daily=3)
        self.assert_kept(items, ["midnight", "late"], daily=2)

    def test_iso_week_spans_new_year(self) -> None:
        items = [
            art("sun-w52", at(2024, 12, 29, 23)),
            art("mon-w01", at(2024, 12, 30)),
            art("sun-w01", at(2025, 1, 5, 23)),
        ]
        self.assert_kept(items, ["sun-w01", "sun-w52"], weekly=5)

    def test_month_boundary(self) -> None:
        items = [
            art("jan-early", at(2025, 1, 1)),
            art("jan-end", at(2025, 1, 31, 23, 59, 59)),
            art("feb", at(2025, 2, 1)),
        ]
        self.assert_kept(items, ["feb", "jan-end"], monthly=12)

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2025-02-28 23:30 UTC despite the March local date.
            art("offset", datetime(2025, 3, 1, 1, 30, tzinfo=plus_two)),
            art("utc", at(2025, 2, 28, 12)),
        ]
        self.assert_kept(items, ["offset"], daily=5)


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("a", at(2025, 1, 1), 10),
            art("b", at(2025, 1, 2), 20),
            art("c", at(2025, 1, 3), 40),
        ]

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["c"])
        self.assertEqual(names(plan.prune), ["b", "a"])
        self.assertEqual(plan.reclaimed_bytes, 30)

    def test_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(plan.reclaimed_bytes, 10)

    def test_floor_larger_than_collection(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=9))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_pinned_survives_zero_counts_and_floor(self) -> None:
        items = [*self.items, art("pin", at(2000, 1, 1), 100, pinned=True)]
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), ["pin"])
        self.assertEqual(plan.reasons, {"pin": ("pinned",)})
        self.assertEqual(plan.reclaimed_bytes, 70)

    def test_reasons_accumulate_in_order(self) -> None:
        items = [art("x", at(2025, 1, 1), pinned=True)]
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1)
        self.assertEqual(
            plan_retention(items, policy).reasons["x"],
            ("pinned", "latest", "hourly", "daily", "weekly", "monthly"),
        )

    def test_ties_break_by_name_regardless_of_input_order(self) -> None:
        items = [art("b", at(2025, 1, 1)), art("a", at(2025, 1, 1))]
        for ordering in (items, items[::-1]):
            plan = plan_retention(iter(ordering), RetentionPolicy())
            self.assertEqual(names(plan.keep), ["a"])
            self.assertEqual(names(plan.prune), ["b"])

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.new = art("new", at(2025, 1, 2))
        self.old = art("old", at(2025, 1, 1), pinned=True)
        self.items = [self.new, self.old]

    def assert_unsafe(self, keep: tuple, prune: tuple) -> None:
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep, prune, {}), self.items, RetentionPolicy())

    def test_pruned_pinned_artifact(self) -> None:
        self.assert_unsafe((self.new,), (self.old,))

    def test_pruned_floor_artifact(self) -> None:
        self.assert_unsafe((self.old,), (self.new,))

    def test_missing_duplicated_or_altered_artifacts(self) -> None:
        self.assert_unsafe((self.new,), ())
        self.assert_unsafe((self.new, self.old), (self.old,))
        self.assert_unsafe((self.new, art("old", at(2025, 1, 1))), ())

    def test_valid_plan_passes(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertIsNone(verify_plan(plan, self.items, RetentionPolicy()))


class TestErrors(unittest.TestCase):
    def test_invalid_artifacts(self) -> None:
        when = at(2025, 1, 1)
        for args in (
            ("", when, 1),
            ("a", datetime(2025, 1, 1), 1),
            ("a", "2025-01-01", 1),
            ("a", when, -1),
            ("a", when, 1.5),
            ("a", when, True),
            ("a", when, 1, "no"),
        ):
            with self.subTest(args=args), self.assertRaises(RetentionError):
                Artifact(*args)

    def test_invalid_policy(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(label=label, value=value):
                    with self.assertRaises(RetentionError):
                        RetentionPolicy(**{label: value})

    def test_duplicate_names(self) -> None:
        items = [art("a", at(2025, 1, 1)), art("a", at(2025, 1, 2), pinned=True)]
        with self.assertRaises(RetentionError):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
