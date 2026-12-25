import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_120 import (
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


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


def tier_only(**counts: int) -> RetentionPolicy:
    return RetentionPolicy(keep_latest=0, **counts)


class TestTiers(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            art("a", 2026, 3, 1, 9, 0, 0),
            art("b", 2026, 3, 1, 9, 59, 59),
            art("c", 2026, 3, 1, 10, 0, 0),
        ]
        plan = plan_retention(items, tier_only(hourly=2))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_daily_boundary_counts_only_occupied_days(self) -> None:
        items = [
            art("old", 2026, 3, 1, 12),
            art("early", 2026, 3, 5, 23, 59, 59),
            art("mid", 2026, 3, 6, 0, 0, 0),
            art("new", 2026, 3, 6, 1),
        ]
        plan = plan_retention(items, tier_only(daily=3))
        self.assertEqual(names(plan.keep), ["new", "early", "old"])
        self.assertEqual(names(plan.prune), ["mid"])

    def test_weekly_uses_iso_weeks(self) -> None:
        items = [
            art("sun", 2025, 12, 28),
            art("mon", 2025, 12, 29),
            art("thu", 2026, 1, 1),
        ]
        plan = plan_retention(items, tier_only(weekly=2))
        self.assertEqual(names(plan.keep), ["thu", "sun"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_monthly_boundary(self) -> None:
        items = [
            art("jan", 2026, 1, 31, 23, 59),
            art("feb1", 2026, 2, 1),
            art("feb2", 2026, 2, 20),
        ]
        plan = plan_retention(items, tier_only(monthly=2))
        self.assertEqual(names(plan.keep), ["feb2", "jan"])
        self.assertEqual(names(plan.prune), ["feb1"])

    def test_tiers_are_combined(self) -> None:
        items = [
            art("jan", 2026, 1, 15),
            art("d1", 2026, 3, 1),
            art("d2", 2026, 3, 2, 8),
            art("h1", 2026, 3, 2, 9),
        ]
        plan = plan_retention(items, tier_only(hourly=2, monthly=2))
        self.assertEqual(names(plan.keep), ["h1", "d2", "jan"])
        self.assertEqual(names(plan.prune), ["d1"])

    def test_non_utc_zone_is_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:00+02:00 on 2 March is 23:00 UTC on 1 March.
        local = Artifact("local", datetime(2026, 3, 2, 1, tzinfo=plus_two), 1)
        items = [local, art("utc", 2026, 3, 1, 12)]
        plan = plan_retention(items, tier_only(daily=2))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("a", 2026, 1, 1, size=100),
            art("b", 2026, 1, 2, size=20),
            art("c", 2026, 1, 3, size=3),
        ]

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["c"])
        self.assertEqual(plan.reclaimed_bytes, 120)

    def test_floor_with_zero_tiers(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(plan.reclaimed_bytes, 100)

    def test_floor_larger_than_inventory(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_all_zero_prunes_everything_unpinned(self) -> None:
        plan = plan_retention(self.items, tier_only())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 123)

    def test_pinned_flag_and_pins_argument(self) -> None:
        items = [art("p", 2025, 1, 1, size=7, pinned=True), *self.items]
        plan = plan_retention(items, tier_only(), pins=(n for n in ["a", "gone"]))
        self.assertEqual(names(plan.keep), ["a", "p"])
        self.assertEqual(names(plan.prune), ["c", "b"])
        self.assertEqual(plan.reclaimed_bytes, 23)

    def test_equal_timestamps_are_deterministic(self) -> None:
        items = [art("y", 2026, 1, 1), art("x", 2026, 1, 1)]
        for order in (items, items[::-1]):
            plan = plan_retention(order, RetentionPolicy())
            self.assertEqual(names(plan.keep), ["x"])

    def test_empty_inventory(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy()), RetentionPlan((), (), 0)
        )

    def test_verify_rejects_pruned_protected(self) -> None:
        a, b, c = self.items
        bad = RetentionPlan((a, b), (c,), 3)
        with self.assertRaisesRegex(RetentionSafetyError, "deletion: c"):
            verify_plan(bad, self.items, RetentionPolicy())

    def test_verify_rejects_pruned_pin(self) -> None:
        a, b, c = self.items
        bad = RetentionPlan((c, b), (a,), 100)
        with self.assertRaisesRegex(RetentionSafetyError, "deletion: a"):
            verify_plan(bad, self.items, RetentionPolicy(), pins=["a"])

    def test_verify_rejects_incomplete_plan(self) -> None:
        a, _, c = self.items
        with self.assertRaisesRegex(RetentionSafetyError, "inventory"):
            verify_plan(RetentionPlan((c,), (a,), 100), self.items, RetentionPolicy())

    def test_verify_rejects_wrong_byte_count(self) -> None:
        a, b, c = self.items
        with self.assertRaisesRegex(RetentionSafetyError, "reclaimed_bytes"):
            verify_plan(
                RetentionPlan((c,), (b, a), 1), self.items, RetentionPolicy()
            )


class TestValidation(unittest.TestCase):
    def test_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_bad_artifact_values(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            Artifact("", when, 1)
        with self.assertRaises(ValueError):
            Artifact("a", when, -1)
        with self.assertRaises(TypeError):
            Artifact("a", when, 1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Artifact("a", "2026-01-01", 1)  # type: ignore[arg-type]

    def test_bad_policy_counts(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.assertRaises(ValueError):
                RetentionPolicy(**{field: -1})
            with self.assertRaises(TypeError):
                RetentionPolicy(**{field: True})

    def test_duplicate_names(self) -> None:
        items = [art("a", 2026, 1, 1), art("a", 2026, 1, 2)]
        with self.assertRaises(ValueError):
            plan_retention(items, RetentionPolicy())

    def test_string_pins(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([], RetentionPolicy(), pins="abc")


if __name__ == "__main__":
    unittest.main()
