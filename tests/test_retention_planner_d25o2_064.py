import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_064 import (
    Artifact,
    KeptArtifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def art(name: str, stamp: str, size: int = 10, pinned: bool = False) -> Artifact:
    """Build an artifact; ``stamp`` is ISO 8601 and defaults to UTC."""
    moment = datetime.fromisoformat(stamp)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return Artifact(name, moment, size, pinned)


def kept(plan: RetentionPlan) -> list[str]:
    return [entry.artifact.name for entry in plan.keep]


def pruned(plan: RetentionPlan) -> list[str]:
    return [item.name for item in plan.prune]


def only(**counts: int) -> RetentionPolicy:
    return RetentionPolicy(keep_latest=0, **counts)


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            art("a", "2025-03-10T09:59:59"),
            art("b", "2025-03-10T10:00:00"),
            art("c", "2025-03-10T10:59:59"),
        ]
        plan = plan_retention(items, only(hourly=2))
        self.assertEqual(kept(plan), ["c", "a"])
        self.assertEqual(pruned(plan), ["b"])

    def test_daily_boundary_and_gaps(self) -> None:
        items = [
            art("old", "2025-01-01T12:00:00"),
            art("eve", "2025-03-09T23:59:59"),
            art("midnight", "2025-03-10T00:00:00"),
            art("noon", "2025-03-10T12:00:00"),
        ]
        plan = plan_retention(items, only(daily=3))
        self.assertEqual(kept(plan), ["noon", "eve", "old"])
        self.assertEqual(pruned(plan), ["midnight"])

    def test_iso_week_spans_new_year(self) -> None:
        items = [
            art("sun", "2024-12-29T23:59:59"),
            art("mon", "2024-12-30T00:00:00"),
            art("wed", "2025-01-01T00:00:00"),
        ]
        plan = plan_retention(items, only(weekly=2))
        self.assertEqual(kept(plan), ["wed", "sun"])
        self.assertEqual(pruned(plan), ["mon"])

    def test_monthly_boundary(self) -> None:
        items = [
            art("jan", "2025-01-31T23:59:59"),
            art("feb1", "2025-02-01T00:00:00"),
            art("feb2", "2025-02-28T00:00:00"),
        ]
        plan = plan_retention(items, only(monthly=2))
        self.assertEqual(kept(plan), ["feb2", "jan"])

    def test_offsets_are_bucketed_in_utc(self) -> None:
        items = [
            art("offset", "2025-03-01T01:00:00+02:00"),  # 2025-02-28T23:00Z
            art("feb", "2025-02-28T22:00:00"),
            art("mar", "2025-03-01T00:00:00"),
        ]
        plan = plan_retention(items, only(monthly=2))
        self.assertEqual(kept(plan), ["mar", "offset"])
        self.assertEqual(pruned(plan), ["feb"])

    def test_tiers_combine_with_ordered_reasons(self) -> None:
        item = art("a", "2025-03-10T10:00:00", pinned=True)
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1)
        plan = plan_retention([item], policy)
        self.assertEqual(
            plan.keep,
            (
                KeptArtifact(
                    item,
                    ("pinned", "latest", "hourly", "daily", "weekly", "monthly"),
                ),
            ),
        )

    def test_same_instant_tie_breaks_by_name(self) -> None:
        items = [art("b", "2025-03-10T10:00:00"), art("a", "2025-03-10T10:00:00")]
        for order in (items, items[::-1]):
            plan = plan_retention(order, only(hourly=1))
            self.assertEqual((kept(plan), pruned(plan)), (["a"], ["b"]))


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("v1", "2025-01-01T00:00:00", 100, pinned=True),
            art("v2", "2025-02-01T00:00:00", 200),
            art("v3", "2025-03-01T00:00:00", 300),
            art("v4", "2025-04-01T00:00:00", 400),
        ]

    def test_zero_counts_keep_pins_and_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(kept(plan), ["v4", "v3", "v1"])
        self.assertEqual(
            [entry.reasons for entry in plan.keep],
            [("latest",), ("latest",), ("pinned",)],
        )
        self.assertEqual(pruned(plan), ["v2"])
        self.assertEqual(plan.reclaimed_bytes, 200)

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(kept(plan), ["v4", "v1"])
        self.assertEqual(plan.reclaimed_bytes, 500)

    def test_all_zero_keeps_only_pins(self) -> None:
        plan = plan_retention(self.items, only())
        self.assertEqual(kept(plan), ["v1"])
        self.assertEqual(pruned(plan), ["v4", "v3", "v2"])
        self.assertEqual(plan.reclaimed_bytes, 900)

    def test_floor_larger_than_inventory(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan, RetentionPlan((), (), 0))

    def test_accepts_generator(self) -> None:
        plan = plan_retention((item for item in self.items), RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 500)


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.pin = art("pin", "2025-01-01T00:00:00", 5, pinned=True)
        self.new = art("new", "2025-02-01T00:00:00", 7)
        self.items = [self.pin, self.new]

    def assert_unsafe(
        self, plan: RetentionPlan, policy: RetentionPolicy, message: str
    ) -> None:
        with self.assertRaisesRegex(RetentionSafetyError, message):
            verify_plan(plan, self.items, policy)

    def test_pruned_pin(self) -> None:
        plan = RetentionPlan((KeptArtifact(self.new, ("latest",)),), (self.pin,), 5)
        self.assert_unsafe(plan, RetentionPolicy(), r"'pin' \(pinned\)")

    def test_pruned_floor_and_tier(self) -> None:
        plan = RetentionPlan((KeptArtifact(self.pin, ("pinned",)),), (self.new,), 7)
        self.assert_unsafe(plan, RetentionPolicy(), r"'new' \(latest\)")
        self.assert_unsafe(plan, only(daily=1), r"'new' \(daily\)")
        verify_plan(plan, self.items, only())

    def test_wrong_bytes(self) -> None:
        plan = RetentionPlan((KeptArtifact(self.pin, ("pinned",)),), (self.new,), 8)
        self.assert_unsafe(plan, only(), "reclaimed_bytes")

    def test_inventory_mismatch(self) -> None:
        missing = RetentionPlan((KeptArtifact(self.pin, ("pinned",)),), (), 0)
        self.assert_unsafe(missing, only(), "inventory")
        unpinned = dataclasses.replace(self.pin, pinned=False)
        altered = RetentionPlan((), (unpinned, self.new), 12)
        self.assert_unsafe(altered, only(), "inventory")


class TestValidation(unittest.TestCase):
    def test_invalid_artifacts(self) -> None:
        now = datetime(2025, 1, 1, tzinfo=timezone.utc)
        early = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
        cases = [
            ("", now, 1, False),
            ("a", datetime(2025, 1, 1), 1, False),
            ("a", "2025-01-01", 1, False),
            ("a", early, 1, False),
            ("a", now, -1, False),
            ("a", now, 1.5, False),
            ("a", now, True, False),
            ("a", now, 1, "no"),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(RetentionError):
                Artifact(*case)  # type: ignore[arg-type]

    def test_invalid_policy(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(RetentionError, field):
                        RetentionPolicy(**{field: value})

    def test_duplicate_names(self) -> None:
        items = [art("a", "2025-01-01T00:00:00"), art("a", "2025-02-01T00:00:00")]
        with self.assertRaisesRegex(RetentionError, "duplicate"):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
