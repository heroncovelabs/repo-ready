import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_058 import (
    Artifact,
    KeptArtifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_retention_plan,
)

UTC = timezone.utc


def art(name: str, *when: int, size: int = 1, pinned: bool = False) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=UTC), size, pinned)


def kept(plan: RetentionPlan) -> list[str]:
    return [k.artifact.name for k in plan.keep]


def pruned(plan: RetentionPlan) -> list[str]:
    return [a.name for a in plan.prune]


class TestBuckets(unittest.TestCase):
    def assert_boundary(self, policy: RetentionPolicy, items: list[Artifact]) -> None:
        """``items`` are new, old-bucket-newest, old-bucket-older."""
        plan = plan_retention(items, policy)
        self.assertEqual(kept(plan), [items[0].name, items[1].name])
        self.assertEqual(pruned(plan), [items[2].name])

    def test_hourly(self) -> None:
        self.assert_boundary(
            RetentionPolicy(hourly=2, min_latest=0),
            [
                art("new", 2026, 3, 1, 11, 0, 0),
                art("edge", 2026, 3, 1, 10, 59, 59),
                art("old", 2026, 3, 1, 10, 0, 0),
            ],
        )

    def test_daily(self) -> None:
        self.assert_boundary(
            RetentionPolicy(daily=2, min_latest=0),
            [
                art("new", 2026, 3, 2, 0, 0, 0),
                art("edge", 2026, 3, 1, 23, 59, 59),
                art("old", 2026, 3, 1, 0, 0, 0),
            ],
        )

    def test_weekly_uses_iso_weeks_across_new_year(self) -> None:
        self.assert_boundary(
            RetentionPolicy(weekly=2, min_latest=0),
            [
                art("new", 2021, 1, 4),
                art("edge", 2021, 1, 3, 23, 59, 59),
                art("old", 2020, 12, 31),
            ],
        )

    def test_monthly(self) -> None:
        self.assert_boundary(
            RetentionPolicy(monthly=2, min_latest=0),
            [
                art("new", 2026, 1, 1),
                art("edge", 2025, 12, 31, 23, 59, 59),
                art("old", 2025, 12, 1),
            ],
        )

    def test_empty_periods_do_not_consume_counts(self) -> None:
        items = [art("a", 2026, 6, 1), art("b", 2026, 1, 1), art("c", 2025, 1, 1)]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(kept(plan), ["a", "b"])

    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:00+02:00 on 2 March is 23:00 UTC on 1 March.
        offset = Artifact("offset", datetime(2026, 3, 2, 1, tzinfo=plus_two), 1)
        items = [offset, art("utc", 2026, 3, 1, 22)]
        plan = plan_retention(items, RetentionPolicy(daily=5, min_latest=0))
        self.assertEqual(kept(plan), ["offset"])
        self.assertEqual(pruned(plan), ["utc"])

    def test_reasons_combine_in_order(self) -> None:
        item = art("a", 2026, 3, 1, pinned=True)
        plan = plan_retention([item], RetentionPolicy(1, 1, 1, 1, 1))
        self.assertEqual(
            plan.keep,
            (
                KeptArtifact(
                    item,
                    ("pinned", "latest", "hourly", "daily", "weekly", "monthly"),
                ),
            ),
        )


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("d1", 2026, 3, 1, size=10, pinned=True),
            art("d2", 2026, 3, 2, size=20),
            art("d3", 2026, 3, 3, size=40),
            art("d4", 2026, 3, 4, size=80),
        ]

    def test_pinned_and_floor_survive_zero_counts(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=2))
        self.assertEqual(kept(plan), ["d4", "d3", "d1"])
        self.assertEqual(
            [k.reasons for k in plan.keep], [("latest",), ("latest",), ("pinned",)]
        )
        self.assertEqual(pruned(plan), ["d2"])
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(kept(plan), ["d4", "d1"])
        self.assertEqual(plan.reclaimed_bytes, 60)

    def test_zero_floor_still_keeps_pinned(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=0))
        self.assertEqual(kept(plan), ["d1"])
        self.assertEqual(plan.reclaimed_bytes, 140)

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy()), RetentionPlan((), (), 0)
        )

    def test_input_order_and_ties_are_deterministic(self) -> None:
        items = [art("b", 2026, 3, 1), art("a", 2026, 3, 1)]
        first = plan_retention(items, RetentionPolicy())
        self.assertEqual(kept(first), ["a"])
        self.assertEqual(pruned(first), ["b"])
        self.assertEqual(first, plan_retention(reversed(items), RetentionPolicy()))


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.pin = art("pin", 2026, 3, 1, size=5, pinned=True)
        self.mid = art("mid", 2026, 3, 2, size=7)
        self.new = art("new", 2026, 3, 3, size=9)
        self.items = [self.pin, self.mid, self.new]
        self.policy = RetentionPolicy()
        self.keep = (
            KeptArtifact(self.new, ("latest",)),
            KeptArtifact(self.pin, ("pinned",)),
        )

    def assert_unsafe(self, plan: RetentionPlan, message: str) -> None:
        with self.assertRaisesRegex(RetentionSafetyError, message):
            verify_retention_plan(plan, self.items, self.policy)

    def test_valid_plan(self) -> None:
        plan = RetentionPlan(self.keep, (self.mid,), 7)
        verify_retention_plan(plan, self.items, self.policy)

    def test_pruned_pinned(self) -> None:
        plan = RetentionPlan(self.keep[:1], (self.mid, self.pin), 12)
        self.assert_unsafe(plan, "protected artifact.*'pin'")

    def test_pruned_floor(self) -> None:
        plan = RetentionPlan(self.keep[1:], (self.new, self.mid), 16)
        self.assert_unsafe(plan, "protected artifact.*'new'")

    def test_missing_artifact(self) -> None:
        self.assert_unsafe(RetentionPlan(self.keep, (), 0), "does not match")

    def test_wrong_bytes(self) -> None:
        plan = RetentionPlan(self.keep, (self.mid,), 8)
        self.assert_unsafe(plan, "reclaimed_bytes")


class TestValidation(unittest.TestCase):
    def test_bad_artifacts(self) -> None:
        now = datetime(2026, 3, 1, tzinfo=UTC)
        cases = [
            ("", now, 1, False),
            ("a", datetime(2026, 3, 1), 1, False),
            ("a", "2026-03-01", 1, False),
            ("a", datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1))), 1, False),
            ("a", now, -1, False),
            ("a", now, 1.5, False),
            ("a", now, True, False),
            ("a", now, 1, "no"),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(RetentionError):
                Artifact(*case)  # type: ignore[arg-type]

    def test_bad_policy(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value in (-1, 1.0, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(RetentionError, field):
                        RetentionPolicy(**{field: value})  # type: ignore[arg-type]

    def test_duplicate_names(self) -> None:
        items = [art("a", 2026, 3, 1), art("a", 2026, 3, 2)]
        with self.assertRaisesRegex(RetentionError, "duplicate"):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
