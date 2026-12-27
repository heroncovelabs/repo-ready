import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_152 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *when: int, size: int = 1, pinned: bool = False) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=UTC), size, pinned)


def ids(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.artifact_id for a in artifacts]


def floorless(**counts: int) -> RetentionPolicy:
    return RetentionPolicy(min_latest=0, **counts)


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            art("a", 2025, 3, 1, 9, 59, 59),
            art("b", 2025, 3, 1, 10, 0, 0),
            art("c", 2025, 3, 1, 10, 59, 59),
        ]
        plan = plan_retention(items, floorless(hourly=2))
        self.assertEqual(ids(plan.keep), ["c", "a"])
        self.assertEqual(ids(plan.prune), ["b"])

    def test_daily_boundary_counts_non_empty_buckets(self) -> None:
        items = [
            art("old", 2025, 1, 1, 12),
            art("a", 2025, 3, 1, 23, 59, 59),
            art("b", 2025, 3, 2, 0, 0, 0),
        ]
        self.assertEqual(ids(plan_retention(items, floorless(daily=2)).keep), ["b", "a"])
        self.assertEqual(
            ids(plan_retention(items, floorless(daily=3)).keep), ["b", "a", "old"]
        )

    def test_weekly_uses_iso_weeks_across_new_year(self) -> None:
        items = [
            art("sun", 2024, 12, 29, 23),
            art("mon", 2024, 12, 30),
            art("thu", 2025, 1, 2),
        ]
        plan = plan_retention(items, floorless(weekly=2))
        self.assertEqual(ids(plan.keep), ["thu", "sun"])
        self.assertEqual(ids(plan.prune), ["mon"])

    def test_monthly_boundary(self) -> None:
        items = [
            art("jan1", 2025, 1, 1),
            art("jan31", 2025, 1, 31, 23, 59, 59),
            art("feb", 2025, 2, 1),
        ]
        plan = plan_retention(items, floorless(monthly=2))
        self.assertEqual(ids(plan.keep), ["feb", "jan31"])
        self.assertEqual(ids(plan.prune), ["jan1"])

    def test_tiers_combine_and_report_reasons(self) -> None:
        items = [art("new", 2025, 3, 2, 10), art("old", 2025, 2, 1)]
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2)
        plan = plan_retention(items, policy)
        self.assertEqual(
            plan.reasons,
            (
                ("new", ("latest", "hourly", "daily", "weekly", "monthly")),
                ("old", ("monthly",)),
            ),
        )

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:00+02:00 on 2 March is 23:00 UTC on 1 March.
        local = Artifact("local", datetime(2025, 3, 2, 1, tzinfo=plus_two), 1)
        items = [local, art("utc", 2025, 3, 1, 22)]
        plan = plan_retention(items, floorless(daily=2))
        self.assertEqual(ids(plan.keep), ["local"])
        self.assertIs(plan.keep[0], local)

    def test_equal_timestamps_are_deterministic(self) -> None:
        items = [art("a", 2025, 1, 1), art("b", 2025, 1, 1)]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(ids(plan.keep), ["b"])
        self.assertEqual(plan, plan_retention(reversed(items), RetentionPolicy()))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("d1", 2025, 1, 1, size=10, pinned=True),
            art("d2", 2025, 1, 2, size=200),
            art("d3", 2025, 1, 3, size=3000),
            art("d4", 2025, 1, 4, size=40000),
        ]

    def test_zero_counts_keep_pins_and_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=2))
        self.assertEqual(ids(plan.keep), ["d4", "d3", "d1"])
        self.assertEqual(ids(plan.prune), ["d2"])
        self.assertEqual(
            plan.reasons,
            (("d4", ("latest",)), ("d3", ("latest",)), ("d1", ("pinned",))),
        )
        self.assertEqual(plan.reclaimed_bytes, 200)

    def test_reclaimed_bytes(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(ids(plan.prune), ["d3", "d2"])
        self.assertEqual(plan.reclaimed_bytes, 3200)

    def test_floor_larger_than_inventory(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_no_floor_still_keeps_pins(self) -> None:
        plan = plan_retention(self.items, floorless())
        self.assertEqual(ids(plan.keep), ["d1"])
        self.assertEqual(plan.reclaimed_bytes, 43200)

    def test_pinned_artifact_uses_its_bucket_slot(self) -> None:
        items = [art("pin", 2025, 1, 2, pinned=True), art("x", 2025, 1, 1)]
        plan = plan_retention(items, floorless(daily=1))
        self.assertEqual(ids(plan.keep), ["pin"])

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("pin", 2025, 1, 1, size=5, pinned=True),
            art("mid", 2025, 1, 2, size=7),
            art("new", 2025, 1, 3, size=9),
        ]
        self.plan = plan_retention(self.items, RetentionPolicy())

    def assert_rejected(self, message: str, **changes: object) -> None:
        bad: RetentionPlan = dataclasses.replace(self.plan, **changes)
        with self.assertRaisesRegex(RetentionSafetyError, message):
            verify_plan(bad, self.items)

    def test_valid_plan(self) -> None:
        verify_plan(self.plan, self.items)

    def test_pinned_or_latest_in_prune(self) -> None:
        for victim in (self.items[0], self.items[2]):
            self.assert_rejected(
                f"deletion: {victim.artifact_id}$", prune=(*self.plan.prune, victim)
            )

    def test_stripped_pin_flag_is_detected(self) -> None:
        unpinned = dataclasses.replace(self.items[0], pinned=False)
        self.assert_rejected(
            "deletion: pin$",
            keep=(self.items[2],),
            prune=(self.items[1], unpinned),
        )

    def test_missing_artifact(self) -> None:
        self.assert_rejected("inventory", prune=(), reclaimed_bytes=0)

    def test_wrong_reclaimed_bytes(self) -> None:
        self.assert_rejected("reclaimed_bytes", reclaimed_bytes=8)


class TestValidation(unittest.TestCase):
    def test_naive_timestamp(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            Artifact("a", datetime(2025, 1, 1), 1)

    def test_bad_artifact_fields(self) -> None:
        when = datetime(2025, 1, 1, tzinfo=UTC)
        for args, error in (
            (("", when, 1), ValueError),
            ((1, when, 1), TypeError),
            (("a", "2025-01-01", 1), TypeError),
            (("a", when, -1), ValueError),
            (("a", when, 1.5), TypeError),
            (("a", when, 1, "yes"), TypeError),
        ):
            with self.subTest(args=args), self.assertRaises(error):
                Artifact(*args)  # type: ignore[arg-type]

    def test_bad_policy_counts(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value, error in ((-1, ValueError), (True, TypeError), (1.0, TypeError)):
                with self.subTest(name=name, value=value), self.assertRaises(error):
                    RetentionPolicy(**{name: value})  # type: ignore[arg-type]

    def test_duplicate_id(self) -> None:
        items = [art("a", 2025, 1, 1), art("a", 2025, 1, 2)]
        with self.assertRaisesRegex(ValueError, "duplicate artifact_id: a"):
            plan_retention(items, RetentionPolicy())

    def test_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["a"], RetentionPolicy())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            plan_retention([], None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
