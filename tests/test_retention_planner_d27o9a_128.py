import itertools
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_128 import (
    BuildArtifact,
    KeptArtifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_retention_plan,
)


def artifact(artifact_id: str, when: str, size: int = 1, pinned: bool = False) -> BuildArtifact:
    return BuildArtifact(artifact_id, datetime.fromisoformat(when), size, pinned)


def policy(**counts: int) -> RetentionPolicy:
    """A policy without the safety floor unless ``min_latest`` is given."""
    return RetentionPolicy(**{"min_latest": 0, **counts})


class TestTimestamps(unittest.TestCase):
    def test_offsets_are_normalized_to_utc(self) -> None:
        parsed = artifact("a", "2024-03-01T01:30:00+02:00")
        self.assertEqual(parsed.created_at.isoformat(), "2024-02-29T23:30:00+00:00")
        self.assertIs(parsed.created_at.tzinfo, timezone.utc)

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            artifact("a", "2024-03-01T00:00:00")

    def test_buckets_use_the_utc_day_not_the_local_day(self) -> None:
        # Local dates are both March 1st; in UTC they fall on different days.
        items = [
            artifact("feb", "2024-03-01T01:30:00+02:00"),
            artifact("mar", "2024-03-01T02:30:00+02:00"),
        ]
        self.assertEqual(plan_retention(items, policy(daily=2)).keep_ids, ("mar", "feb"))
        self.assertEqual(plan_retention(items, policy(monthly=2)).keep_ids, ("mar", "feb"))

    def test_ordering_compares_instants_across_offsets(self) -> None:
        items = [
            artifact("older", "2024-03-01T12:00:00+05:00"),
            artifact("newer", "2024-03-01T08:00:00+00:00"),
        ]
        self.assertEqual(plan_retention(items, policy(min_latest=1)).keep_ids, ("newer",))


class TestBuckets(unittest.TestCase):
    def test_boundaries_split_buckets(self) -> None:
        cases = {
            "hourly": ("2024-05-15T10:59:59.999999+00:00", "2024-05-15T11:00:00+00:00"),
            "daily": ("2024-05-15T23:59:59.999999+00:00", "2024-05-16T00:00:00+00:00"),
            "weekly": ("2024-05-19T23:59:59.999999+00:00", "2024-05-20T00:00:00+00:00"),
            "monthly": ("2024-05-31T23:59:59.999999+00:00", "2024-06-01T00:00:00+00:00"),
        }
        for period, (before, after) in cases.items():
            with self.subTest(period=period):
                items = [artifact("before", before), artifact("after", after)]
                plan = plan_retention(items, policy(**{period: 2}))
                self.assertEqual(plan.keep_ids, ("after", "before"))
                plan = plan_retention(items, policy(**{period: 1}))
                self.assertEqual((plan.keep_ids, plan.prune_ids), (("after",), ("before",)))

    def test_only_newest_in_each_bucket_is_kept(self) -> None:
        cases = {
            "hourly": ("2024-05-15T10:00:00+00:00", "2024-05-15T10:59:59+00:00"),
            "daily": ("2024-05-15T00:00:00+00:00", "2024-05-15T23:59:59+00:00"),
            "weekly": ("2024-05-13T00:00:00+00:00", "2024-05-19T23:59:59+00:00"),
            "monthly": ("2024-05-01T00:00:00+00:00", "2024-05-31T23:59:59+00:00"),
        }
        for period, (first, last) in cases.items():
            with self.subTest(period=period):
                items = [artifact("first", first), artifact("last", last)]
                plan = plan_retention(items, policy(**{period: 5}))
                self.assertEqual(plan.keep, (KeptArtifact(items[1], (period,)),))
                self.assertEqual(plan.prune_ids, ("first",))

    def test_iso_week_spans_new_year(self) -> None:
        items = [
            artifact("sunday", "2024-12-29T12:00:00+00:00"),
            artifact("monday", "2024-12-30T12:00:00+00:00"),
            artifact("new-year", "2025-01-01T12:00:00+00:00"),
        ]
        plan = plan_retention(items, policy(weekly=5))
        self.assertEqual(plan.keep_ids, ("new-year", "sunday"))
        self.assertEqual(plan.prune_ids, ("monday",))

    def test_empty_buckets_do_not_consume_the_count(self) -> None:
        items = [
            artifact("old", "2023-01-01T00:00:00+00:00"),
            artifact("new", "2024-05-15T00:00:00+00:00"),
        ]
        self.assertEqual(plan_retention(items, policy(daily=2)).keep_ids, ("new", "old"))

    def test_all_periods_combine(self) -> None:
        items = [
            artifact("a", "2024-05-15T12:30:00+00:00"),
            artifact("b", "2024-05-15T12:10:00+00:00"),
            artifact("c", "2024-05-15T11:00:00+00:00"),
            artifact("d", "2024-05-14T09:00:00+00:00"),
            artifact("e", "2024-05-10T09:00:00+00:00"),
            artifact("f", "2024-05-09T09:00:00+00:00"),
            artifact("g", "2024-04-02T09:00:00+00:00"),
        ]
        plan = plan_retention(items, policy(hourly=2, daily=2, weekly=2, monthly=2))
        self.assertEqual(
            {kept.artifact.id: kept.reasons for kept in plan.keep},
            {
                "a": ("hourly", "daily", "weekly", "monthly"),
                "c": ("hourly",),
                "d": ("daily",),
                "e": ("weekly",),
                "g": ("monthly",),
            },
        )
        self.assertEqual(plan.prune_ids, ("b", "f"))

    def test_plan_is_independent_of_input_order(self) -> None:
        items = [
            artifact("b", "2024-05-15T12:00:00+00:00"),
            artifact("a", "2024-05-15T12:00:00+00:00"),
            artifact("c", "2024-05-15T11:00:00+00:00"),
        ]
        for ordering in itertools.permutations(items):
            plan = plan_retention(ordering, policy(hourly=1))
            self.assertEqual((plan.keep_ids, plan.prune_ids), (("a",), ("b", "c")))


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2024, 5, 15, tzinfo=timezone.utc)
        # a0 is the newest; a4, the oldest, is pinned.
        self.items = [
            BuildArtifact(f"a{n}", start - timedelta(minutes=n), 10**n, pinned=n == 4)
            for n in range(5)
        ]

    def test_pins_and_floor_survive_zero_counts(self) -> None:
        plan = plan_retention(self.items, policy(min_latest=2))
        self.assertEqual(
            [(kept.artifact.id, kept.reasons) for kept in plan.keep],
            [("a0", ("latest",)), ("a1", ("latest",)), ("a4", ("pinned",))],
        )
        self.assertEqual(plan.prune_ids, ("a2", "a3"))

    def test_pin_survives_without_a_floor(self) -> None:
        self.assertEqual(plan_retention(self.items, policy()).keep_ids, ("a4",))

    def test_default_policy_keeps_the_newest(self) -> None:
        self.assertEqual(plan_retention(self.items, RetentionPolicy()).keep_ids, ("a0", "a4"))

    def test_pin_overrides_a_lost_bucket(self) -> None:
        items = [
            artifact("winner", "2024-05-15T12:30:00+00:00"),
            artifact("pinned", "2024-05-15T12:10:00+00:00", pinned=True),
        ]
        plan = plan_retention(items, policy(hourly=1))
        self.assertEqual(plan.keep_ids, ("winner", "pinned"))
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_inventory_keeps_everything(self) -> None:
        plan = plan_retention(self.items, policy(min_latest=99))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_protected_artifacts_are_never_pruned(self) -> None:
        for hourly, daily, floor in itertools.product(range(3), range(3), range(6)):
            with self.subTest(hourly=hourly, daily=daily, floor=floor):
                plan = plan_retention(
                    self.items, policy(hourly=hourly, daily=daily, min_latest=floor)
                )
                protected = {"a4"} | {a.id for a in self.items[:floor]}
                self.assertTrue(protected.isdisjoint(plan.prune_ids))

    def test_verify_rejects_pruning_protected_artifacts(self) -> None:
        for victim in ("a0", "a4"):
            with self.subTest(victim=victim):
                plan = RetentionPlan(
                    keep=tuple(KeptArtifact(a, ("daily",)) for a in self.items if a.id != victim),
                    prune=tuple(a for a in self.items if a.id == victim),
                )
                with self.assertRaisesRegex(RetentionSafetyError, victim):
                    verify_retention_plan(plan, self.items, policy(min_latest=1))

    def test_verify_rejects_overlapping_or_incomplete_plans(self) -> None:
        kept = tuple(KeptArtifact(a, ("daily",)) for a in self.items)
        for plan in (RetentionPlan(kept, (self.items[2],)), RetentionPlan(kept[:-1], ())):
            with self.assertRaisesRegex(RetentionSafetyError, "exactly once"):
                verify_retention_plan(plan, self.items, policy())


class TestBytesAndValidation(unittest.TestCase):
    def test_reclaimed_bytes_count_only_pruned_artifacts(self) -> None:
        items = [
            artifact("new", "2024-05-15T12:00:00+00:00", 1),
            artifact("mid", "2024-05-14T12:00:00+00:00", 20),
            artifact("old", "2024-05-13T12:00:00+00:00", 300),
            artifact("pin", "2024-05-12T12:00:00+00:00", 4000, pinned=True),
        ]
        plan = plan_retention(items, policy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 320)
        self.assertEqual(plan.retained_bytes, 4001)
        self.assertEqual(
            plan.to_dict(),
            {
                "keep": [
                    {"id": "new", "reasons": ["latest"]},
                    {"id": "pin", "reasons": ["pinned"]},
                ],
                "prune": ["mid", "old"],
                "retained_bytes": 4001,
                "reclaimed_bytes": 320,
            },
        )

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual(plan, RetentionPlan((), ()))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_rejects_invalid_counts(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    RetentionPolicy(**{name: -1})
                for bad in (True, 1.5, None):
                    with self.assertRaisesRegex(TypeError, name):
                        RetentionPolicy(**{name: bad})

    def test_rejects_invalid_artifacts(self) -> None:
        now = datetime(2024, 5, 15, tzinfo=timezone.utc)
        for args in ((" ", now, 1), ("a", now, -1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                BuildArtifact(*args)
        for args in ((1, now, 1), ("a", "2024-05-15", 1), ("a", now, 1.5), ("a", now, 1, "no")):
            with self.subTest(args=args), self.assertRaises(TypeError):
                BuildArtifact(*args)

    def test_rejects_invalid_plan_input(self) -> None:
        item = artifact("a", "2024-05-15T00:00:00+00:00")
        with self.assertRaisesRegex(ValueError, "duplicate artifact id: 'a'"):
            plan_retention([item, item], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention(["a"], RetentionPolicy())  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            plan_retention([item], None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
