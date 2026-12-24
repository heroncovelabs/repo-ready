import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_d10 import (
    Artifact,
    RetentionDecision,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_retention_plan,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def art(artifact_id: str, when: datetime, size: int = 1, pinned: bool = False):
    return Artifact(artifact_id, when, size, pinned)


def ids(decisions) -> list[str]:
    return [decision.artifact.id for decision in decisions]


class TestBuckets(unittest.TestCase):
    def assert_kept(self, tier: str, artifacts, expected: list[str]) -> None:
        policy = RetentionPolicy(keep_latest=0, **{tier: 2})
        self.assertEqual(ids(plan_retention(artifacts, policy).keep), expected)

    def test_hourly_boundary(self) -> None:
        items = [
            art("a", utc(2025, 3, 1, 9, 59, 59)),
            art("b", utc(2025, 3, 1, 10, 0, 0)),
            art("c", utc(2025, 3, 1, 10, 59, 59)),
            art("d", utc(2025, 3, 1, 8, 0)),
        ]
        self.assert_kept("hourly", items, ["c", "a"])

    def test_daily_boundary_skips_empty_days(self) -> None:
        items = [
            art("a", utc(2025, 3, 1, 23, 59, 59)),
            art("b", utc(2025, 3, 9, 0, 0)),
            art("c", utc(2025, 3, 9, 12, 0)),
            art("d", utc(2025, 2, 1)),
        ]
        self.assert_kept("daily", items, ["c", "a"])

    def test_weekly_uses_iso_weeks_across_years(self) -> None:
        items = [
            art("sun", utc(2024, 12, 29, 23, 59)),
            art("mon", utc(2024, 12, 30)),
            art("wed", utc(2025, 1, 1)),
            art("old", utc(2024, 12, 20)),
        ]
        self.assert_kept("weekly", items, ["wed", "sun"])

    def test_monthly_boundary(self) -> None:
        items = [
            art("a", utc(2025, 1, 31, 23, 59, 59)),
            art("b", utc(2025, 2, 1)),
            art("c", utc(2025, 2, 28)),
            art("d", utc(2024, 2, 28)),
        ]
        self.assert_kept("monthly", items, ["c", "a"])

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2025-02-28T23:00Z, despite the March local date.
            art("a", datetime(2025, 3, 1, 1, 0, tzinfo=plus_two)),
            art("b", utc(2025, 2, 28, 12)),
        ]
        self.assert_kept("daily", items, ["a"])
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(
            plan.keep[0].to_dict()["created_at"], "2025-02-28T23:00:00+00:00"
        )


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("old-pin", utc(2020, 1, 1), 5, pinned=True),
            art("a", utc(2025, 1, 1), 10),
            art("b", utc(2025, 1, 2), 200),
            art("c", utc(2025, 1, 3), 3000),
        ]

    def test_zero_counts_keep_pins_and_floor(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(ids(plan.keep), ["c", "b", "old-pin"])
        self.assertEqual(ids(plan.prune), ["a"])
        self.assertEqual(plan.keep[2].reasons, ("pinned",))
        self.assertEqual(plan.reclaimed_bytes, 10)
        self.assertEqual(plan.retained_bytes, 3205)

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(ids(plan.keep), ["c", "old-pin"])
        self.assertEqual(plan.reclaimed_bytes, 210)
        self.assertEqual(plan.to_dict()["reclaimed_bytes"], 210)

    def test_zero_floor_keeps_only_pins(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=0))
        self.assertEqual(ids(plan.keep), ["old-pin"])
        self.assertEqual(plan.reclaimed_bytes, 3210)

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=99))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_reasons_are_ordered(self) -> None:
        policy = RetentionPolicy(1, 1, 1, 1, 1)
        plan = plan_retention([art("a", utc(2025, 1, 1), pinned=True)], policy)
        self.assertEqual(
            plan.keep[0].reasons,
            ("pinned", "latest", "hourly", "daily", "weekly", "monthly"),
        )

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_ties_and_input_order(self) -> None:
        items = [art("b", utc(2025, 1, 1)), art("a", utc(2025, 1, 1))]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(ids(plan.keep), ["a"])
        self.assertEqual(plan, plan_retention(reversed(items), RetentionPolicy()))

    def test_verify_rejects_deleting_protected(self) -> None:
        policy = RetentionPolicy()
        for victim in ("old-pin", "c"):
            item = next(a for a in self.items if a.id == victim)
            bad = RetentionPlan(
                keep=tuple(RetentionDecision(a) for a in self.items if a != item),
                prune=(RetentionDecision(item),),
            )
            with self.subTest(victim=victim):
                with self.assertRaisesRegex(RetentionSafetyError, victim):
                    verify_retention_plan(bad, self.items, policy)

    def test_verify_rejects_incomplete_plan(self) -> None:
        with self.assertRaises(RetentionSafetyError):
            verify_retention_plan(
                RetentionPlan((), ()), self.items, RetentionPolicy()
            )


class TestValidation(unittest.TestCase):
    def test_artifact_errors(self) -> None:
        when = utc(2025, 1, 1)
        cases = (
            (TypeError, (1, when, 1)),
            (ValueError, ("", when, 1)),
            (TypeError, ("a", "2025-01-01", 1)),
            (ValueError, ("a", datetime(2025, 1, 1), 1)),
            (TypeError, ("a", when, 1.5)),
            (TypeError, ("a", when, True)),
            (ValueError, ("a", when, -1)),
            (TypeError, ("a", when, 1, "yes")),
        )
        for error, args in cases:
            with self.subTest(args=args), self.assertRaises(error):
                Artifact(*args)

    def test_policy_errors(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{name: -1})
                with self.assertRaises(TypeError):
                    RetentionPolicy(**{name: True})

    def test_plan_input_errors(self) -> None:
        item = art("a", utc(2025, 1, 1))
        with self.assertRaises(ValueError):
            plan_retention([item, item], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([{"id": "a"}], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([item], None)


if __name__ == "__main__":
    unittest.main()
