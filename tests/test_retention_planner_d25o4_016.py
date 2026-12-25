import unittest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from repo_ready.retention_planner_d25o4_016 import (
    Artifact,
    KeptArtifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_retention_plan,
)

UTC = timezone.utc


def art(
    artifact_id: str, *when: int, size: int = 10, pinned: bool = False
) -> Artifact:
    return Artifact(artifact_id, datetime(*when, tzinfo=UTC), size, pinned)


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            art("a", 2026, 3, 1, 9, 0),
            art("b", 2026, 3, 1, 9, 59, 59),
            art("c", 2026, 3, 1, 10, 0),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(plan.keep_ids, ("c", "b"))
        self.assertEqual(plan.prune_ids, ("a",))

    def test_daily_counts_only_non_empty_buckets(self) -> None:
        items = [
            art("a", 2026, 3, 1, 12),
            art("b", 2026, 3, 5, 0, 0),
            art("c", 2026, 3, 9, 23, 59),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(plan.keep_ids, ("c", "b"))

    def test_weekly_uses_iso_weeks_across_years(self) -> None:
        # 2025-12-29 (Mon) through 2026-01-04 (Sun) is one ISO week.
        items = [
            art("sun-before", 2025, 12, 28, 23),
            art("mon", 2025, 12, 29),
            art("sun", 2026, 1, 4, 23),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(plan.keep_ids, ("sun", "sun-before"))
        self.assertEqual(plan.prune_ids, ("mon",))

    def test_monthly_boundary(self) -> None:
        items = [
            art("jan-early", 2026, 1, 1),
            art("jan-late", 2026, 1, 31, 23, 59),
            art("feb", 2026, 2, 1),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=5, keep_latest=0))
        self.assertEqual(plan.keep_ids, ("feb", "jan-late"))

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2026-02-28 23:30 UTC, although March locally.
            Artifact("local-march", datetime(2026, 3, 1, 1, 30, tzinfo=plus_two), 1),
            art("feb", 2026, 2, 28, 12),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(plan.keep_ids, ("local-march",))
        self.assertEqual(plan.prune_ids, ("feb",))

    def test_repeated_dst_hour_is_ordered_by_instant(self) -> None:
        zone = ZoneInfo("America/New_York")
        # 05:30 UTC, then 06:15 UTC although its wall-clock time reads earlier.
        first = Artifact("first", datetime(2026, 11, 1, 1, 30, tzinfo=zone), 1)
        second = Artifact(
            "second", datetime(2026, 11, 1, 1, 15, fold=1, tzinfo=zone), 1
        )
        for policy in (
            RetentionPolicy(keep_latest=1),
            RetentionPolicy(daily=1, keep_latest=0),
        ):
            with self.subTest(policy=policy):
                plan = plan_retention([first, second], policy)
                self.assertEqual(plan.keep_ids, ("second",))
                self.assertEqual(plan.prune_ids, ("first",))
        wrong = RetentionPlan((KeptArtifact(first, ("latest",)),), (second,))
        with self.assertRaises(RetentionSafetyError):
            verify_retention_plan(wrong, RetentionPolicy(keep_latest=1))

    def test_reasons_combine_across_tiers(self) -> None:
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1)
        plan = plan_retention([art("a", 2026, 1, 1, pinned=True)], policy)
        self.assertEqual(
            plan.keep[0].reasons,
            ("pinned", "latest", "hourly", "daily", "weekly", "monthly"),
        )


class TestSafety(unittest.TestCase):
    def test_pinned_and_floor_survive_zero_counts(self) -> None:
        items = [
            art("old-pin", 2020, 1, 1, pinned=True),
            art("b", 2026, 1, 1),
            art("c", 2026, 1, 2),
            art("d", 2026, 1, 3),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=2))
        self.assertEqual(plan.keep_ids, ("d", "c", "old-pin"))
        self.assertEqual(plan.prune_ids, ("b",))

    def test_default_floor_keeps_newest(self) -> None:
        items = [art("a", 2026, 1, 1), art("b", 2026, 1, 2)]
        self.assertEqual(plan_retention(items, RetentionPolicy()).keep_ids, ("b",))

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention([art("a", 2026, 1, 1)], RetentionPolicy(keep_latest=9))
        self.assertEqual(plan.prune, ())

    def test_verify_rejects_pinned_in_prune(self) -> None:
        plan = RetentionPlan((), (art("p", 2026, 1, 1, pinned=True),))
        with self.assertRaises(RetentionSafetyError):
            verify_retention_plan(plan, RetentionPolicy(keep_latest=0))

    def test_verify_rejects_floor_in_prune(self) -> None:
        plan = RetentionPlan((), (art("a", 2026, 1, 1),))
        with self.assertRaises(RetentionSafetyError):
            verify_retention_plan(plan, RetentionPolicy(keep_latest=1))

    def test_verify_rejects_id_both_kept_and_pruned(self) -> None:
        a = art("a", 2026, 1, 1)
        plan = RetentionPlan((KeptArtifact(a, ("latest",)),), (a,))
        with self.assertRaises(RetentionSafetyError):
            verify_retention_plan(plan, RetentionPolicy(keep_latest=0))


class TestBytesAndOutput(unittest.TestCase):
    def test_reclaimed_bytes_and_to_dict(self) -> None:
        items = [
            art("a", 2026, 1, 1, size=100),
            art("b", 2026, 1, 2, size=20),
            art("c", 2026, 1, 3, size=3),
        ]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 120)
        self.assertEqual(plan.retained_bytes, 3)
        self.assertEqual(
            plan.to_dict(),
            {
                "keep": [{"id": "c", "reasons": ["latest"]}],
                "prune": ["b", "a"],
                "reclaimed_bytes": 120,
                "retained_bytes": 3,
            },
        )

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_input_order_and_ties_are_deterministic(self) -> None:
        items = [art("a", 2026, 1, 1), art("b", 2026, 1, 1)]
        forward = plan_retention(items, RetentionPolicy())
        backward = plan_retention(reversed(items), RetentionPolicy())
        self.assertEqual(forward, backward)
        self.assertEqual(forward.keep_ids, ("b",))


class TestValidation(unittest.TestCase):
    def test_artifact_errors(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        for args, error in (
            ((1, now, 1), TypeError),
            (("", now, 1), ValueError),
            (("a", "2026-01-01", 1), TypeError),
            (("a", datetime(2026, 1, 1), 1), ValueError),
            (("a", now, 1.5), TypeError),
            (("a", now, -1), ValueError),
            (("a", now, 1, "yes"), TypeError),
        ):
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
        a = art("a", 2026, 1, 1)
        with self.assertRaises(ValueError):
            plan_retention([a, a], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([{"id": "a"}], RetentionPolicy())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            plan_retention([a], None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
