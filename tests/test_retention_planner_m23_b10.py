import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    InvalidArtifactError,
    InvalidPolicyError,
    RetentionPlan,
    RetentionPolicy,
    SafetyViolationError,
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


def policy(**counts: int) -> RetentionPolicy:
    counts.setdefault("keep_latest", 0)
    return RetentionPolicy(**counts)


class TestBuckets(unittest.TestCase):
    def test_hour_boundary_keeps_newest_per_bucket(self) -> None:
        items = [
            art("a", 2026, 3, 10, 9, 59, 59),
            art("b", 2026, 3, 10, 10, 0, 0),
            art("c", 2026, 3, 10, 10, 59, 59),
        ]
        plan = plan_retention(items, policy(hourly=2))
        self.assertEqual(names(plan.keep), ["c", "a"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_day_boundary_and_limit(self) -> None:
        items = [
            art("old", 2026, 3, 8, 12),
            art("late", 2026, 3, 9, 23, 59, 59),
            art("midnight", 2026, 3, 10, 0, 0, 0),
        ]
        plan = plan_retention(items, policy(daily=2))
        self.assertEqual(names(plan.keep), ["midnight", "late"])
        self.assertEqual(names(plan.prune), ["old"])

    def test_empty_periods_do_not_consume_slots(self) -> None:
        items = [art("a", 2020, 1, 1), art("b", 2026, 1, 1)]
        plan = plan_retention(items, policy(daily=2))
        self.assertEqual(names(plan.keep), ["b", "a"])

    def test_iso_week_spans_new_year(self) -> None:
        # 2025-12-29 (Monday) through 2026-01-04 (Sunday) is ISO week 2026-W01.
        items = [
            art("prev", 2025, 12, 28, 23),
            art("mon", 2025, 12, 29),
            art("sun", 2026, 1, 4, 23),
        ]
        plan = plan_retention(items, policy(weekly=2))
        self.assertEqual(names(plan.keep), ["sun", "prev"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_month_boundary(self) -> None:
        items = [
            art("jan", 2026, 1, 31, 23, 59),
            art("feb1", 2026, 2, 1),
            art("feb2", 2026, 2, 2),
        ]
        plan = plan_retention(items, policy(monthly=2))
        self.assertEqual(names(plan.keep), ["feb2", "jan"])

    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2026-03-09 23:00 UTC, although the local date is the 10th.
            Artifact("offset", datetime(2026, 3, 10, 1, tzinfo=plus_two), 1),
            art("same-utc-day", 2026, 3, 9, 12),
        ]
        plan = plan_retention(items, policy(daily=5))
        self.assertEqual(names(plan.keep), ["offset"])

    def test_combined_reasons(self) -> None:
        items = [art("new", 2026, 3, 10, 10, pinned=True), art("old", 2026, 2, 1)]
        plan = plan_retention(
            items,
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2, keep_latest=1),
        )
        self.assertEqual(
            plan.reasons,
            (
                ("new", ("pinned", "latest", "hourly", "daily", "weekly", "monthly")),
                ("old", ("monthly",)),
            ),
        )


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("a", 2026, 1, 1, size=10, pinned=True),
            art("b", 2026, 1, 2, size=20),
            art("c", 2026, 1, 3, size=40),
            art("d", 2026, 1, 4, size=80),
        ]

    def test_zero_counts_keep_pinned_and_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["d", "c", "a"])
        self.assertEqual(names(plan.prune), ["b"])
        self.assertEqual(plan.reclaimed_bytes, 20)
        self.assertEqual(plan.retained_bytes, 130)

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["d", "a"])
        self.assertEqual(plan.reclaimed_bytes, 60)

    def test_all_zero_prunes_only_unpinned(self) -> None:
        plan = plan_retention(self.items, policy())
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan.reclaimed_bytes, 140)

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.items, policy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy()), RetentionPlan((), (), (), 0, 0)
        )

    def test_ties_and_input_order_are_deterministic(self) -> None:
        items = [art("y", 2026, 1, 1), art("x", 2026, 1, 1)]
        first = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(first.keep), ["x"])
        self.assertEqual(first, plan_retention(reversed(items), RetentionPolicy()))

    def assert_violation(self, plan: RetentionPlan, message: str) -> None:
        with self.assertRaisesRegex(SafetyViolationError, message):
            verify_plan(plan, self.items, RetentionPolicy())

    def test_verify_rejects_pruning_protected(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        for victim in plan.keep:
            tampered = dataclasses.replace(
                plan,
                keep=tuple(a for a in plan.keep if a != victim),
                prune=(*plan.prune, victim),
            )
            self.assert_violation(tampered, f"deletion: {victim.name}")

    def test_verify_rejects_missing_artifact_and_bad_totals(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assert_violation(
            dataclasses.replace(plan, prune=plan.prune[1:]), "does not match the input"
        )
        self.assert_violation(
            dataclasses.replace(plan, reclaimed_bytes=0), "reclaimed_bytes"
        )
        self.assert_violation(
            dataclasses.replace(plan, retained_bytes=0), "retained_bytes"
        )


class TestValidation(unittest.TestCase):
    def test_invalid_artifacts(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        cases = [
            ("", now, 1, False),
            ("a", datetime(2026, 1, 1), 1, False),
            ("a", "2026-01-01", 1, False),
            ("a", now, -1, False),
            ("a", now, True, False),
            ("a", now, 1.5, False),
            ("a", now, 1, "no"),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(InvalidArtifactError):
                Artifact(*case)

    def test_duplicate_names(self) -> None:
        items = [art("a", 2026, 1, 1), art("a", 2026, 1, 2)]
        with self.assertRaisesRegex(InvalidArtifactError, "duplicate"):
            plan_retention(items, RetentionPolicy())

    def test_utc_overflow(self) -> None:
        early = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
        with self.assertRaises(InvalidArtifactError):
            plan_retention([Artifact("a", early, 1)], RetentionPolicy())

    def test_invalid_policy(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(InvalidPolicyError):
                        RetentionPolicy(**{field: value})


if __name__ == "__main__":
    unittest.main()
