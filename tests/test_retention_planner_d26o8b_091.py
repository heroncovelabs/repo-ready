import itertools
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_091 import (
    Artifact,
    KeptArtifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_retention_plan,
)


def art(artifact_id: str, stamp: str, size: int = 1, pinned: bool = False) -> Artifact:
    """Build an artifact from an ISO timestamp, read as UTC unless it has an offset."""
    created_at = datetime.fromisoformat(stamp)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return Artifact(artifact_id, created_at, size, pinned)


def reasons(plan: RetentionPlan) -> dict[str, tuple[str, ...]]:
    return {kept.artifact.id: kept.reasons for kept in plan.keep}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            Artifact("a", datetime(2025, 1, 1), 1)

    def test_offsets_are_normalized_to_utc(self) -> None:
        artifact = art("a", "2025-03-01T01:30:00+02:00")
        self.assertEqual(artifact.created_at.isoformat(), "2025-02-28T23:30:00+00:00")

    def test_buckets_use_utc_not_local_dates(self) -> None:
        # Both are March 1st locally, but the first is February 28th in UTC.
        plan = plan_retention(
            [art("feb", "2025-03-01T01:30:00+02:00"), art("mar", "2025-03-01T03:00:00+02:00")],
            RetentionPolicy(daily=2, monthly=2),
        )
        self.assertEqual(
            reasons(plan),
            {"mar": ("latest", "daily", "monthly"), "feb": ("daily", "monthly")},
        )


class TestBuckets(unittest.TestCase):
    def assert_boundary(self, tier: str, first: str, last: str, following: str) -> None:
        """``first``/``last`` share a bucket; ``following`` opens the next one."""
        plan = plan_retention(
            [art("first", first), art("last", last), art("following", following)],
            RetentionPolicy(**{tier: 2}),
        )
        self.assertEqual(reasons(plan), {"following": ("latest", tier), "last": (tier,)})
        self.assertEqual(plan.prune_ids, ("first",))

    def test_hour_boundary(self) -> None:
        self.assert_boundary(
            "hourly", "2025-01-01T10:00:00", "2025-01-01T10:59:59.999999", "2025-01-01T11:00:00"
        )

    def test_day_boundary(self) -> None:
        self.assert_boundary(
            "daily", "2025-01-01T00:00:00", "2025-01-01T23:59:59.999999", "2025-01-02T00:00:00"
        )

    def test_week_boundary_is_monday(self) -> None:
        self.assert_boundary(
            "weekly", "2025-01-06T00:00:00", "2025-01-12T23:59:59.999999", "2025-01-13T00:00:00"
        )

    def test_iso_week_spans_new_year(self) -> None:
        self.assert_boundary(
            "weekly", "2024-12-30T00:00:00", "2025-01-05T23:59:59.999999", "2025-01-06T00:00:00"
        )

    def test_month_boundary_in_leap_year(self) -> None:
        self.assert_boundary(
            "monthly", "2024-02-01T00:00:00", "2024-02-29T23:59:59.999999", "2024-03-01T00:00:00"
        )

    def test_same_month_of_different_years_is_distinct(self) -> None:
        plan = plan_retention(
            [art("old", "2024-01-15"), art("new", "2025-01-15")], RetentionPolicy(monthly=2)
        )
        self.assertEqual(plan.keep_ids, ("new", "old"))

    def test_empty_buckets_do_not_consume_the_count(self) -> None:
        plan = plan_retention(
            [art("a", "2025-01-01"), art("b", "2025-01-02"), art("c", "2025-06-01")],
            RetentionPolicy(daily=2),
        )
        self.assertEqual(plan.keep_ids, ("c", "b"))
        self.assertEqual(plan.prune_ids, ("a",))


class TestClassification(unittest.TestCase):
    def test_all_tiers_combine(self) -> None:
        plan = plan_retention(
            [
                art("a", "2025-03-19T12:30:00"),
                art("b", "2025-03-19T12:10:00"),
                art("c", "2025-03-19T11:00:00"),
                art("d", "2025-03-18T09:00:00"),
                art("e", "2025-03-17T09:00:00"),
                art("f", "2025-03-14T09:00:00"),
                art("g", "2025-03-03T09:00:00"),
                art("h", "2025-02-20T09:00:00"),
                art("i", "2025-01-20T09:00:00"),
            ],
            RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2),
        )
        self.assertEqual(
            reasons(plan),
            {
                "a": ("latest", "hourly", "daily", "weekly", "monthly"),
                "c": ("hourly",),
                "d": ("daily",),
                "f": ("weekly",),
                "h": ("monthly",),
            },
        )
        self.assertEqual(plan.prune_ids, ("b", "e", "g", "i"))

    def test_counts_are_configurable(self) -> None:
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        artifacts = [Artifact(f"d{n}", start + timedelta(days=n), 1) for n in range(6)]
        for count in range(1, 8):
            with self.subTest(count=count):
                plan = plan_retention(artifacts, RetentionPolicy(daily=count))
                self.assertEqual(len(plan.keep), min(count, 6))
                self.assertEqual(len(plan.prune), 6 - min(count, 6))

    def test_plan_is_independent_of_input_order(self) -> None:
        artifacts = [
            art("a", "2025-01-01"),
            art("b", "2025-01-01"),
            art("c", "2025-01-02"),
            art("d", "2025-01-03"),
        ]
        plans = {
            plan_retention(order, RetentionPolicy(daily=3))
            for order in itertools.permutations(artifacts)
        }
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans.pop().prune_ids, ("a",))

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=1))
        self.assertEqual(plan, RetentionPlan((), ()))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("a", "2025-01-01", 100, pinned=True),
            art("b", "2025-01-02", 200),
            art("c", "2025-01-03", 400),
            art("d", "2025-01-04", 800),
        ]

    def test_pins_and_floor_survive_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(min_latest=2))
        self.assertEqual(
            reasons(plan), {"d": ("latest",), "c": ("latest",), "a": ("pinned",)}
        )
        self.assertEqual(plan.prune_ids, ("b",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts[1:], RetentionPolicy())
        self.assertEqual(plan.keep_ids, ("d",))

    def test_floor_larger_than_input_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(min_latest=10))
        self.assertEqual(plan.prune, ())

    def test_pin_overrides_bucket_without_displacing_its_newest(self) -> None:
        plan = plan_retention(
            [
                art("pin", "2025-01-01T01:00:00", pinned=True),
                art("mid", "2025-01-01T02:00:00"),
                art("end", "2025-01-01T03:00:00"),
                art("next", "2025-01-02T00:00:00"),
            ],
            RetentionPolicy(daily=2),
        )
        self.assertEqual(
            reasons(plan),
            {"next": ("latest", "daily"), "end": ("daily",), "pin": ("pinned",)},
        )
        self.assertEqual(plan.prune_ids, ("mid",))

    def test_byte_reclamation(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 600)
        self.assertEqual(plan.retained_bytes, 900)
        self.assertEqual(
            plan.to_dict(),
            {
                "keep": [
                    {"id": "d", "reasons": ["latest"]},
                    {"id": "a", "reasons": ["pinned"]},
                ],
                "prune": ["c", "b"],
                "reclaimed_bytes": 600,
                "retained_bytes": 900,
            },
        )

    def test_protected_artifacts_are_never_pruned(self) -> None:
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        artifacts = [
            Artifact(f"n{n:03}", start + timedelta(hours=7 * n), n, pinned=n % 11 == 0)
            for n in range(120)
        ]
        total = sum(artifact.size_bytes for artifact in artifacts)
        for hourly, daily, weekly, monthly in itertools.product((0, 3), repeat=4):
            for floor in (1, 5):
                policy = RetentionPolicy(hourly, daily, weekly, monthly, floor)
                with self.subTest(policy=policy):
                    plan = plan_retention(artifacts, policy)
                    protected = {a.id for a in artifacts if a.pinned}
                    protected.update(a.id for a in artifacts[-floor:])
                    self.assertTrue(protected.isdisjoint(plan.prune_ids))
                    self.assertLessEqual(protected, set(plan.keep_ids))
                    self.assertEqual(plan.reclaimed_bytes + plan.retained_bytes, total)


class TestVerification(unittest.TestCase):
    def setUp(self) -> None:
        self.pinned = art("pinned", "2025-01-01", pinned=True)
        self.old = art("old", "2025-01-02")
        self.new = art("new", "2025-01-03")
        self.artifacts = [self.pinned, self.old, self.new]

    def verify(self, keep: list[Artifact], prune: list[Artifact]) -> None:
        plan = RetentionPlan(
            tuple(KeptArtifact(artifact, ("daily",)) for artifact in keep), tuple(prune)
        )
        verify_retention_plan(plan, self.artifacts, RetentionPolicy())

    def test_accepts_safe_plan(self) -> None:
        self.verify([self.new, self.pinned], [self.old])

    def test_rejects_pruning_protected_artifacts(self) -> None:
        cases = {
            "pinned": ([self.new, self.old], [self.pinned]),
            "new": ([self.old, self.pinned], [self.new]),
            "old": ([self.new, self.old, self.pinned], [self.old]),
        }
        for name, (keep, prune) in cases.items():
            with self.subTest(name=name):
                with self.assertRaisesRegex(RetentionSafetyError, f"deletion: {name}$"):
                    self.verify(keep, prune)

    def test_pin_state_comes_from_the_artifacts_not_the_plan(self) -> None:
        with self.assertRaisesRegex(RetentionSafetyError, "deletion: pinned$"):
            self.verify([self.new, self.old], [art("pinned", "2025-01-01")])

    def test_rejects_incomplete_or_altered_plans(self) -> None:
        for prune in ([], [self.old, self.old], [art("old", "2025-01-02", 999)]):
            with self.subTest(prune=prune):
                with self.assertRaisesRegex(RetentionSafetyError, "exactly once"):
                    self.verify([self.new, self.pinned], prune)


class TestValidation(unittest.TestCase):
    def test_policy_rejects_invalid_counts(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    RetentionPolicy(**{name: -1})
                for bad in (True, 1.5, "1", None):
                    with self.assertRaisesRegex(TypeError, name):
                        RetentionPolicy(**{name: bad})

    def test_safety_floor_cannot_be_disabled(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_latest must be at least 1"):
            RetentionPolicy(min_latest=0)

    def test_artifact_rejects_invalid_fields(self) -> None:
        now = datetime(2025, 1, 1, tzinfo=timezone.utc)
        for args, error in (
            ((1, now, 1), TypeError),
            ((" ", now, 1), ValueError),
            (("a", "2025-01-01", 1), TypeError),
            (("a", now, -1), ValueError),
            (("a", now, 1.5), TypeError),
            (("a", now, 1, "yes"), TypeError),
        ):
            with self.subTest(args=args), self.assertRaises(error):
                Artifact(*args)

    def test_rejects_duplicates_and_foreign_items(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate artifact id: 'a'"):
            plan_retention([art("a", "2025-01-01"), art("a", "2025-01-02")], RetentionPolicy())
        with self.assertRaisesRegex(TypeError, "expected Artifact, got str"):
            plan_retention(["a"], RetentionPolicy())  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
