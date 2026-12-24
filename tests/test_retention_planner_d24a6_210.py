import dataclasses
import unittest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from repo_ready.retention_planner_d24a6_210 import (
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


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestBuckets(unittest.TestCase):
    def check(self, policy: RetentionPolicy, items: list[Artifact], kept: list[str]) -> None:
        self.assertEqual(names(plan_retention(items, policy).keep), kept)

    def test_hourly_boundary(self) -> None:
        items = [
            art("a", at(2026, 3, 1, 9, 59, 59)),
            art("b", at(2026, 3, 1, 10, 0, 0)),
            art("c", at(2026, 3, 1, 10, 59, 59)),
        ]
        self.check(RetentionPolicy(hourly=2, keep_latest=0), items, ["c", "a"])

    def test_daily_boundary_and_gaps(self) -> None:
        items = [
            art("old", at(2026, 1, 1)),
            art("a", at(2026, 3, 1, 23, 59, 59)),
            art("b", at(2026, 3, 2)),
            art("c", at(2026, 3, 2, 12)),
        ]
        self.check(RetentionPolicy(daily=3, keep_latest=0), items, ["c", "a", "old"])

    def test_weekly_starts_monday(self) -> None:
        items = [
            art("sat", at(2026, 1, 3)),
            art("sun", at(2026, 1, 4, 23, 59, 59)),
            art("mon", at(2026, 1, 5)),
        ]
        self.check(RetentionPolicy(weekly=2, keep_latest=0), items, ["mon", "sun"])

    def test_iso_week_spans_new_year(self) -> None:
        items = [art("dec", at(2024, 12, 30)), art("jan", at(2025, 1, 1))]
        self.check(RetentionPolicy(weekly=5, keep_latest=0), items, ["jan"])

    def test_monthly_boundary(self) -> None:
        items = [
            art("a", at(2025, 3, 15)),
            art("b", at(2026, 2, 28, 23, 59, 59)),
            art("c", at(2026, 3, 1)),
        ]
        self.check(RetentionPolicy(monthly=3, keep_latest=0), items, ["c", "b", "a"])
        self.check(RetentionPolicy(monthly=1, keep_latest=0), items, ["c"])

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            art("a", datetime(2026, 3, 2, 1, tzinfo=plus_two)),  # 2026-03-01 23:00 UTC
            art("b", at(2026, 3, 1, 12)),
        ]
        self.check(RetentionPolicy(daily=2, keep_latest=0), items, ["a"])

    def test_repeated_dst_hour_is_ordered_by_utc(self) -> None:
        zone = ZoneInfo("America/New_York")
        older = art("older", datetime(2026, 11, 1, 1, 50, tzinfo=zone))  # 05:50 UTC
        newer = art("newer", datetime(2026, 11, 1, 1, 10, fold=1, tzinfo=zone))  # 06:10 UTC
        self.check(RetentionPolicy(), [older, newer], ["newer"])
        self.check(RetentionPolicy(daily=1, keep_latest=0), [older, newer], ["newer"])
        unsafe = RetentionPlan((older,), (newer,), (("older", ("latest",)),), 1, 1)
        with self.assertRaisesRegex(RetentionSafetyError, "protected artifacts: newer$"):
            verify_plan(unsafe, [older, newer], RetentionPolicy())

    def test_reasons_combine_across_tiers(self) -> None:
        plan = plan_retention(
            [art("a", at(2026, 3, 1), pinned=True)],
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1),
        )
        self.assertEqual(
            plan.reasons,
            (("a", ("pinned", "latest", "hourly", "daily", "weekly", "monthly")),),
        )


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("v1", at(2026, 1, 1), 100, pinned=True),
            art("v2", at(2026, 1, 2), 200),
            art("v3", at(2026, 1, 3), 300),
            art("v4", at(2026, 1, 4), 400),
        ]

    def test_pins_and_floor_survive_zero_counts(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["v4", "v3", "v1"])
        self.assertEqual(names(plan.prune), ["v2"])
        self.assertEqual(plan.reclaimed_bytes, 200)
        self.assertEqual(plan.retained_bytes, 800)
        self.assertEqual(
            plan.reasons,
            (("v4", ("latest",)), ("v3", ("latest",)), ("v1", ("pinned",))),
        )

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["v4", "v1"])
        self.assertEqual(plan.reclaimed_bytes, 500)

    def test_floor_larger_than_inventory(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_floor_still_keeps_pins(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["v1"])
        self.assertEqual(plan.reclaimed_bytes, 900)

    def test_empty_inventory(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy()), RetentionPlan((), (), (), 0, 0)
        )

    def test_order_independent_with_ties(self) -> None:
        items = [art("b", at(2026, 1, 1)), art("a", at(2026, 1, 1))]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan, plan_retention(iter(items[::-1]), RetentionPolicy()))


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.pin = art("pin", at(2026, 1, 1), 10, pinned=True)
        self.mid = art("mid", at(2026, 1, 2), 20)
        self.new = art("new", at(2026, 1, 3), 30)
        self.items = [self.pin, self.mid, self.new]
        self.policy = RetentionPolicy()
        self.plan = plan_retention(self.items, self.policy)

    def assert_unsafe(self, message: str, **changes: object) -> None:
        bad = dataclasses.replace(self.plan, **changes)
        with self.assertRaisesRegex(RetentionSafetyError, message):
            verify_plan(bad, self.items, self.policy)

    def test_valid_plan(self) -> None:
        verify_plan(self.plan, self.items, self.policy)

    def test_pruned_pin(self) -> None:
        self.assert_unsafe(
            "protected artifacts: pin$", keep=(self.new,), prune=(self.mid, self.pin)
        )

    def test_pruned_floor(self) -> None:
        self.assert_unsafe(
            "protected artifacts: new$", keep=(self.pin,), prune=(self.new, self.mid)
        )

    def test_missing_artifact(self) -> None:
        self.assert_unsafe("inventory", prune=())

    def test_altered_artifact(self) -> None:
        self.assert_unsafe("inventory", prune=(art("mid", at(2026, 1, 2), 99),))

    def test_wrong_totals(self) -> None:
        self.assert_unsafe("reclaimed_bytes", reclaimed_bytes=0)
        self.assert_unsafe("retained_bytes", retained_bytes=0)


class TestValidation(unittest.TestCase):
    def test_naive_timestamp(self) -> None:
        with self.assertRaisesRegex(RetentionError, "timezone-aware"):
            art("a", datetime(2026, 1, 1))

    def test_bad_artifact_fields(self) -> None:
        with self.assertRaisesRegex(RetentionError, "name"):
            art("", at(2026, 1, 1))
        with self.assertRaisesRegex(RetentionError, "size_bytes"):
            art("a", at(2026, 1, 1), -1)
        with self.assertRaisesRegex(RetentionError, "pinned"):
            Artifact("a", at(2026, 1, 1), 1, "no")  # type: ignore[arg-type]

    def test_bad_policy_counts(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            for value in (-1, 1.5, True):
                with self.assertRaisesRegex(RetentionError, field):
                    RetentionPolicy(**{field: value})

    def test_duplicate_names(self) -> None:
        items = [art("a", at(2026, 1, 1), pinned=True), art("a", at(2026, 1, 2))]
        with self.assertRaisesRegex(RetentionError, "duplicate artifact name: a"):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
