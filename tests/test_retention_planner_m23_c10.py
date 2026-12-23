import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_c10 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def art(
    artifact_id: str, *when: int, size: int = 1, pinned: bool = False
) -> Artifact:
    return Artifact(artifact_id, datetime(*when, tzinfo=timezone.utc), size, pinned)


def ids(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.artifact_id for a in artifacts]


def only(**counts: int) -> RetentionPolicy:
    return RetentionPolicy(min_latest=0, **counts)


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            art("a", 2025, 3, 1, 9, 59, 59),
            art("b", 2025, 3, 1, 10, 0, 0),
            art("c", 2025, 3, 1, 10, 59, 59),
        ]
        plan = plan_retention(items, only(hourly=2))
        self.assertEqual(ids(plan.keep), ["c", "a"])
        self.assertEqual(ids(plan.prune), ["b"])

    def test_daily_boundary_and_gaps(self) -> None:
        items = [
            art("old", 2025, 1, 1, 12),
            art("early", 2025, 3, 1, 0, 0),
            art("late", 2025, 3, 1, 23, 59),
            art("prev", 2025, 2, 28, 23, 59),
        ]
        plan = plan_retention(items, only(daily=3))
        self.assertEqual(ids(plan.keep), ["late", "prev", "old"])
        self.assertEqual(ids(plan.prune), ["early"])

    def test_iso_week_spans_year_boundary(self) -> None:
        items = [
            art("sun", 2024, 12, 29, 23),
            art("mon", 2024, 12, 30, 0),
            art("thu", 2025, 1, 2, 0),
        ]
        plan = plan_retention(items, only(weekly=2))
        self.assertEqual(ids(plan.keep), ["thu", "sun"])
        self.assertEqual(ids(plan.prune), ["mon"])

    def test_monthly_boundary(self) -> None:
        items = [
            art("jan", 2025, 1, 31, 23, 59),
            art("feb1", 2025, 2, 1),
            art("feb2", 2025, 2, 28),
            art("lastyear", 2024, 2, 28),
        ]
        plan = plan_retention(items, only(monthly=3))
        self.assertEqual(ids(plan.keep), ["feb2", "jan", "lastyear"])
        self.assertEqual(ids(plan.prune), ["feb1"])

    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        shifted = Artifact("shifted", datetime(2025, 3, 2, 1, tzinfo=plus_two), 1)
        items = [shifted, art("utc", 2025, 3, 1, 22)]
        plan = plan_retention(items, only(daily=5))
        self.assertEqual(ids(plan.keep), ["shifted"])
        self.assertIs(plan.keep[0], shifted)

    def test_tiers_combine_and_report_reasons(self) -> None:
        items = [art("new", 2025, 3, 2), art("old", 2025, 2, 1)]
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2)
        plan = plan_retention(items, policy, pinned_ids=["new"])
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
            art("a", 2025, 1, 1, size=10, pinned=True),
            art("b", 2025, 1, 2, size=20),
            art("c", 2025, 1, 3, size=30),
            art("d", 2025, 1, 4, size=40),
        ]

    def test_zero_counts_keep_pins_and_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=2))
        self.assertEqual(ids(plan.keep), ["d", "c", "a"])
        self.assertEqual(ids(plan.prune), ["b"])
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(ids(plan.keep), ["d", "a"])
        self.assertEqual(plan.reclaimed_bytes, 50)

    def test_pinned_ids_override_and_unknown_ignored(self) -> None:
        plan = plan_retention(self.items, only(), pinned_ids={"b", "missing"})
        self.assertEqual(ids(plan.keep), ["b", "a"])
        self.assertEqual(plan.reclaimed_bytes, 70)

    def test_everything_pruned_when_nothing_protects(self) -> None:
        plan = plan_retention(self.items[1:], only())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 90)

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy()), RetentionPlan((), (), (), 0)
        )

    def test_ties_and_input_order_are_deterministic(self) -> None:
        items = [art("y", 2025, 1, 1), art("x", 2025, 1, 1)]
        first = plan_retention(items, RetentionPolicy())
        self.assertEqual(ids(first.keep), ["x"])
        self.assertEqual(first, plan_retention(iter(items[::-1]), RetentionPolicy()))


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [art("a", 2025, 1, 1, size=5), art("b", 2025, 1, 2, size=7)]
        self.policy = only()
        self.plan = plan_retention(self.items, self.policy)

    def test_valid_plan(self) -> None:
        self.assertEqual(self.plan.reclaimed_bytes, 12)
        verify_plan(self.plan, self.items, self.policy)

    def test_detects_pruned_pin(self) -> None:
        with self.assertRaisesRegex(RetentionSafetyError, "deletion: a$"):
            verify_plan(self.plan, self.items, self.policy, pinned_ids=["a"])

    def test_detects_pruned_floor(self) -> None:
        with self.assertRaisesRegex(RetentionSafetyError, "deletion: b$"):
            verify_plan(self.plan, self.items, RetentionPolicy())

    def test_detects_pruned_retained_artifact(self) -> None:
        bad = dataclasses.replace(self.plan, reasons=(("a", ("daily",)),))
        with self.assertRaisesRegex(RetentionSafetyError, "deletion: a$"):
            verify_plan(bad, self.items, self.policy)

    def test_detects_incomplete_split(self) -> None:
        bad = dataclasses.replace(
            self.plan, prune=self.plan.prune[:1], reclaimed_bytes=7
        )
        with self.assertRaisesRegex(RetentionSafetyError, "exactly"):
            verify_plan(bad, self.items, self.policy)

    def test_detects_wrong_bytes(self) -> None:
        bad = dataclasses.replace(self.plan, reclaimed_bytes=11)
        with self.assertRaisesRegex(RetentionSafetyError, "reclaimed_bytes"):
            verify_plan(bad, self.items, self.policy)


class TestErrors(unittest.TestCase):
    def assert_invalid(self, artifact: Artifact, message: str) -> None:
        with self.assertRaisesRegex(RetentionError, message):
            plan_retention([artifact], RetentionPolicy())

    def test_invalid_artifacts(self) -> None:
        good = art("a", 2025, 1, 1)
        cases = [
            ({"artifact_id": ""}, "artifact_id"),
            ({"created_at": datetime(2025, 1, 1)}, "timezone-aware"),
            ({"created_at": "2025-01-01"}, "timezone-aware"),
            ({"size_bytes": -1}, "size_bytes"),
            ({"size_bytes": 1.5}, "size_bytes"),
            ({"pinned": "no"}, "pinned"),
        ]
        for change, message in cases:
            with self.subTest(change=change):
                self.assert_invalid(dataclasses.replace(good, **change), message)

    def test_invalid_policy(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value in (-1, True, 1.0):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(RetentionError, name):
                        plan_retention([], RetentionPolicy(**{name: value}))

    def test_duplicate_ids(self) -> None:
        items = [art("a", 2025, 1, 1), art("a", 2025, 1, 2)]
        with self.assertRaisesRegex(RetentionError, "duplicate"):
            plan_retention(items, RetentionPolicy())

    def test_string_pinned_ids(self) -> None:
        with self.assertRaisesRegex(RetentionError, "pinned_ids"):
            plan_retention([], RetentionPolicy(), pinned_ids="abc")


if __name__ == "__main__":
    unittest.main()
