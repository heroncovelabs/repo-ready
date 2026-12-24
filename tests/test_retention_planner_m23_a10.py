import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_a10 import (
    Artifact,
    KeptArtifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def art(name: str, *when: int, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=timezone.utc), size, pinned)


def kept(plan: RetentionPlan) -> list[str]:
    return [k.artifact.name for k in plan.keep]


def pruned(plan: RetentionPlan) -> list[str]:
    return [a.name for a in plan.prune]


NO_FLOOR = {"min_latest": 0}


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            art("a", 2026, 3, 1, 9, 59, 59),
            art("b", 2026, 3, 1, 10, 0, 0),
            art("c", 2026, 3, 1, 10, 59, 59),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, **NO_FLOOR))
        self.assertEqual(kept(plan), ["c", "a"])
        self.assertEqual(pruned(plan), ["b"])

    def test_daily_boundary_skips_empty_days(self) -> None:
        items = [
            art("old", 2026, 3, 1, 12),
            art("late", 2026, 3, 4, 23, 59, 59),
            art("midnight", 2026, 3, 5, 0, 0),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=3, **NO_FLOOR))
        self.assertEqual(kept(plan), ["midnight", "late", "old"])

    def test_weekly_uses_iso_weeks_across_years(self) -> None:
        items = [
            art("sun", 2026, 12, 27, 23),  # ISO 2026-W52
            art("mon", 2026, 12, 28),  # ISO 2026-W53
            art("jan", 2027, 1, 3, 23),  # ISO 2026-W53
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, **NO_FLOOR))
        self.assertEqual(kept(plan), ["jan", "sun"])
        self.assertEqual(pruned(plan), ["mon"])

    def test_monthly_boundary(self) -> None:
        items = [
            art("dec", 2025, 12, 31, 23, 59),
            art("jan1", 2026, 1, 1),
            art("jan2", 2026, 1, 31),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, **NO_FLOOR))
        self.assertEqual(kept(plan), ["jan2", "dec"])

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus2 = timezone(timedelta(hours=2))
        items = [
            # 2026-03-01 23:30 UTC despite the local date of March 2.
            Artifact("offset", datetime(2026, 3, 2, 1, 30, tzinfo=plus2), 1),
            art("utc", 2026, 3, 1, 23, 45),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=5, **NO_FLOOR))
        self.assertEqual(kept(plan), ["utc"])
        self.assertEqual(pruned(plan), ["offset"])

    def test_reasons_are_combined_in_order(self) -> None:
        item = art("a", 2026, 1, 1, pinned=True)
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


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("a", 2026, 1, 1, size=1, pinned=True),
            art("b", 2026, 1, 2, size=20),
            art("c", 2026, 1, 3, size=300),
            art("d", 2026, 1, 4, size=4000),
        ]

    def test_pinned_and_floor_survive_zero_counts(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=2))
        self.assertEqual(kept(plan), ["d", "c", "a"])
        self.assertEqual(
            [k.reasons for k in plan.keep], [("latest",), ("latest",), ("pinned",)]
        )
        self.assertEqual(pruned(plan), ["b"])
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(kept(plan), ["d", "a"])
        self.assertEqual(plan.reclaimed_bytes, 320)

    def test_no_floor_prunes_all_unpinned(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(**NO_FLOOR))
        self.assertEqual(kept(plan), ["a"])
        self.assertEqual(plan.reclaimed_bytes, 4320)

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=99))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy()), RetentionPlan((), (), 0)
        )

    def test_ties_and_input_order_are_deterministic(self) -> None:
        items = [art("y", 2026, 1, 1), art("x", 2026, 1, 1)]
        policy = RetentionPolicy()
        plan = plan_retention(items, policy)
        self.assertEqual(kept(plan), ["x"])
        self.assertEqual(plan, plan_retention(iter(items[::-1]), policy))

    def test_verify_rejects_deleting_protected(self) -> None:
        policy = RetentionPolicy(min_latest=1)
        a, b, c, d = self.items
        for victim in (a, d):
            prune = tuple(x for x in (victim, b, c))
            keep = tuple(
                KeptArtifact(x, ()) for x in self.items if x not in prune
            )
            bad = RetentionPlan(keep, prune, sum(x.size_bytes for x in prune))
            with self.assertRaisesRegex(RetentionSafetyError, "protected"):
                verify_plan(bad, self.items, policy)

    def test_verify_rejects_missing_artifact_and_wrong_bytes(self) -> None:
        policy = RetentionPolicy()
        good = plan_retention(self.items, policy)
        verify_plan(good, self.items, policy)
        missing = RetentionPlan(good.keep[:1], good.prune, good.reclaimed_bytes)
        wrong = RetentionPlan(good.keep, good.prune, good.reclaimed_bytes + 1)
        for bad in (missing, wrong):
            with self.assertRaises(RetentionSafetyError):
                verify_plan(bad, self.items, policy)


class TestValidation(unittest.TestCase):
    def test_invalid_artifacts(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        cases = [
            ("", now, 1, False),
            ("a", datetime(2026, 1, 1), 1, False),
            ("a", "2026-01-01", 1, False),
            ("a", now, -1, False),
            ("a", now, 1.5, False),
            ("a", now, True, False),
            ("a", now, 1, "yes"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(RetentionError):
                Artifact(*args)  # type: ignore[arg-type]

    def test_invalid_policy(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RetentionError):
                        RetentionPolicy(**{field: value})

    def test_duplicate_names(self) -> None:
        items = [art("a", 2026, 1, 1), art("a", 2026, 1, 2)]
        with self.assertRaisesRegex(RetentionError, "duplicate"):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
