import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_079 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        items = [
            art("a", datetime(2024, 1, 3, 10, 30, tzinfo=UTC), 1),
            art("b", datetime(2024, 1, 3, 10, 10, tzinfo=UTC), 2),
            art("c", datetime(2024, 1, 3, 9, 0, tzinfo=UTC), 4),
            art("d", datetime(2024, 1, 3, 8, 0, tzinfo=UTC), 8),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2))
        self.assertEqual(plan.keep, ("a", "c"))
        self.assertEqual(plan.prune, ("b", "d"))
        self.assertEqual(plan.reasons, {"a": "hourly", "c": "hourly"})
        self.assertEqual(plan.reclaimed_bytes, 2 + 8)

    def test_daily_boundary_uses_utc_midnight(self) -> None:
        items = [
            art("late", datetime(2024, 1, 1, 0, 30, tzinfo=timezone(timedelta(hours=1)))),
            art("prev", datetime(2023, 12, 31, 22, 0, tzinfo=UTC)),
        ]
        # 00:30 at +01:00 is 2023-12-31 23:30 UTC, the same UTC day as 22:00 UTC.
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("late",))
        self.assertEqual(plan.prune, ("prev",))

    def test_weekly_uses_iso_week_boundary(self) -> None:
        items = [
            art("sun", datetime(2024, 1, 7, 12, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 1, 8, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=1))
        self.assertEqual(plan.keep, ("mon",))
        self.assertEqual(plan.prune, ("sun",))

    def test_monthly_boundary(self) -> None:
        items = [
            art("jan", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=1))
        self.assertEqual(plan.keep, ("feb",))
        self.assertEqual(plan.prune, ("jan",))
        plan = plan_retention(items, RetentionPolicy(monthly=2))
        self.assertEqual(plan.keep, ("feb", "jan"))
        self.assertEqual(plan.prune, ())

    def test_tier_reason_order_and_union(self) -> None:
        items = [
            art("n", datetime(2024, 3, 10, 9, tzinfo=UTC)),
            art("m", datetime(2024, 3, 9, 9, tzinfo=UTC)),
            art("o", datetime(2024, 2, 9, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, monthly=2))
        self.assertEqual(plan.keep, ("n", "m", "o"))
        self.assertEqual(plan.reasons["n"], "daily")
        self.assertEqual(plan.reasons["o"], "monthly")


class TestProtection(unittest.TestCase):
    def test_pinned_kept_with_zero_policy(self) -> None:
        items = [
            art("old-pin", datetime(2020, 1, 1, tzinfo=UTC), 5, pinned=True),
            art("old", datetime(2020, 1, 2, tzinfo=UTC), 7),
        ]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(plan.keep, ("old-pin",))
        self.assertEqual(plan.reasons, {"old-pin": "pinned"})
        self.assertEqual(plan.prune, ("old",))
        self.assertEqual(plan.reclaimed_bytes, 7)
        self.assertEqual(plan.protected, ("old-pin",))

    def test_min_latest_floor_with_zero_tiers(self) -> None:
        items = [
            art("a", datetime(2024, 1, 1, tzinfo=UTC), 1),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), 2),
            art("c", datetime(2024, 1, 3, tzinfo=UTC), 4),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(plan.keep, ("c", "b"))
        self.assertEqual(plan.reasons, {"c": "latest", "b": "latest"})
        self.assertEqual(plan.prune, ("a",))
        self.assertEqual(plan.reclaimed_bytes, 1)

    def test_min_latest_larger_than_count(self) -> None:
        items = [art("only", datetime(2024, 1, 1, tzinfo=UTC))]
        plan = plan_retention(items, RetentionPolicy(min_latest=5))
        self.assertEqual(plan.keep, ("only",))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_pinned_artifact_never_pruned_with_tiers(self) -> None:
        items = [
            art("pin", datetime(2024, 1, 1, 1, tzinfo=UTC), 3, pinned=True),
            art("new", datetime(2024, 1, 1, 2, tzinfo=UTC), 5),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=1))
        self.assertEqual(plan.keep, ("new", "pin"))
        self.assertEqual(plan.reasons["pin"], "pinned")
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestReclaimAndEdges(unittest.TestCase):
    def test_mixed_policy_reclaims_only_unprotected_bytes(self) -> None:
        items = [
            art("p", datetime(2024, 1, 1, tzinfo=UTC), 100, pinned=True),
            art("a", datetime(2024, 1, 5, 10, tzinfo=UTC), 1),
            art("b", datetime(2024, 1, 5, 9, tzinfo=UTC), 2),
            art("c", datetime(2024, 1, 4, 10, tzinfo=UTC), 4),
            art("d", datetime(2024, 1, 3, 10, tzinfo=UTC), 8),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=1))
        self.assertEqual(plan.keep, ("a", "c", "p"))
        self.assertEqual(plan.prune, ("b", "d"))
        self.assertEqual(plan.reclaimed_bytes, 2 + 8)
        self.assertEqual(plan.protected, ("a", "p"))
        self.assertTrue(set(plan.prune).isdisjoint(plan.protected))

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3, min_latest=2))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reasons, {})
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_timezone_offsets_order_by_instant(self) -> None:
        plus = timezone(timedelta(hours=5))
        items = [
            art("earlier-instant", datetime(2024, 1, 1, 12, 0, tzinfo=plus), 1),
            art("later-instant", datetime(2024, 1, 1, 9, 0, tzinfo=UTC), 1),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.keep, ("later-instant",))

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("x", datetime(2024, 1, 1), 1)

    def test_invalid_artifact_fields(self) -> None:
        when = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            Artifact("  ", when, 1)
        with self.assertRaises(TypeError):
            Artifact("x", "2024-01-01", 1)
        with self.assertRaises(TypeError):
            Artifact("x", when, True)
        with self.assertRaises(ValueError):
            Artifact("x", when, -1)
        with self.assertRaises(TypeError):
            Artifact("x", when, 1, pinned=1)

    def test_invalid_policy_fields(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=1.5)
        with self.assertRaises(TypeError):
            RetentionPolicy(min_latest=False)

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", when), art("x", when)], RetentionPolicy())

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["nope"], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([], {"hourly": 1})


if __name__ == "__main__":
    unittest.main()
