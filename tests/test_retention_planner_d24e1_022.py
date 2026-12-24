import itertools
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_022 import (
    Artifact,
    RetentionDecision,
    RetentionPlan,
    RetentionPolicy,
    parse_artifact,
    plan_retention,
    verify_retention_plan,
)


def art(artifact_id: str, stamp: str, size: int = 1, pinned: bool = False) -> dict:
    return {"id": artifact_id, "created_at": stamp, "size_bytes": size, "pinned": pinned}


def policy(**counts: int) -> RetentionPolicy:
    """A policy with the safety floor off unless a test asks for it."""
    return RetentionPolicy(**{"keep_latest": 0, **counts})


class TestBuckets(unittest.TestCase):
    def assert_keeps(self, artifacts, rules, expected) -> None:
        self.assertEqual(plan_retention(artifacts, rules).keep_ids, expected)

    def test_hour_boundary(self) -> None:
        artifacts = [
            art("a", "2026-03-01T09:00:00Z"),
            art("b", "2026-03-01T09:59:59.999999Z"),
            art("c", "2026-03-01T10:00:00Z"),
        ]
        self.assert_keeps(artifacts, policy(hourly=5), ("c", "b"))

    def test_day_boundary_is_utc_not_local(self) -> None:
        artifacts = [
            # 2026-03-01T23:30Z, although the local date is 2 March.
            art("a", "2026-03-02T01:30:00+02:00"),
            art("b", "2026-03-01T22:00:00Z"),
            # 2026-03-02T00:30Z, although the local date is 1 March.
            art("c", "2026-03-01T19:30:00-05:00"),
        ]
        self.assert_keeps(artifacts, policy(daily=5), ("c", "a"))

    def test_iso_week_spans_year_end(self) -> None:
        artifacts = [
            art("sun", "2026-12-27T23:59:59Z"),
            art("mon", "2026-12-28T00:00:00Z"),
            art("jan", "2027-01-03T12:00:00Z"),
            art("next", "2027-01-04T00:00:00Z"),
        ]
        self.assert_keeps(artifacts, policy(weekly=5), ("next", "jan", "sun"))

    def test_month_boundary_and_same_month_of_other_year(self) -> None:
        artifacts = [
            art("old", "2025-03-15T00:00:00Z"),
            art("feb", "2026-02-28T23:59:59Z"),
            art("mar1", "2026-03-01T00:00:00Z"),
            art("mar2", "2026-03-15T00:00:00Z"),
        ]
        self.assert_keeps(artifacts, policy(monthly=5), ("mar2", "feb", "old"))

    def test_counts_apply_to_non_empty_buckets(self) -> None:
        artifacts = [
            art("a", "2020-01-01T00:00:00Z"),
            art("b", "2021-06-01T00:00:00Z"),
            art("c", "2026-03-01T00:00:00Z"),
        ]
        self.assert_keeps(artifacts, policy(daily=2), ("c", "b"))

    def test_tiers_combine_and_record_reasons(self) -> None:
        plan = plan_retention(
            [
                art("jan", "2026-01-10T00:00:00Z"),
                art("feb", "2026-02-10T00:00:00Z"),
                art("d1", "2026-03-09T08:00:00Z"),
                art("d2", "2026-03-10T08:00:00Z"),
                art("h1", "2026-03-10T09:00:00Z"),
            ],
            RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=2),
        )
        self.assertEqual(
            {d.artifact.id: d.reasons for d in plan.keep},
            {
                "h1": ("latest", "hourly", "daily", "weekly", "monthly"),
                "d2": ("hourly",),
                "d1": ("daily",),
                "feb": ("monthly",),
            },
        )
        self.assertEqual(plan.prune_ids, ("jan",))


class TestProtection(unittest.TestCase):
    ARTIFACTS = [
        art("old", "2026-01-01T00:00:00Z", 100, pinned=True),
        art("mid", "2026-02-01T00:00:00Z", 20),
        art("new", "2026-03-01T00:00:00Z", 3),
    ]

    def test_pins_survive_zero_counts(self) -> None:
        plan = plan_retention(self.ARTIFACTS, policy())
        self.assertEqual(plan.keep_ids, ("old",))
        self.assertEqual(plan.keep[0].reasons, ("pinned",))
        self.assertEqual(plan.reclaimed_bytes, 23)

    def test_pinned_ids_override_unpinned_flag(self) -> None:
        plan = plan_retention(self.ARTIFACTS, policy(), pinned_ids=["mid"])
        self.assertEqual(plan.keep_ids, ("mid", "old"))
        self.assertEqual(plan.reclaimed_bytes, 3)

    def test_latest_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.ARTIFACTS, policy(keep_latest=2))
        self.assertEqual(plan.keep_ids, ("new", "mid", "old"))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_default_policy_never_empties_the_set(self) -> None:
        plan = plan_retention([art("a", "2026-01-01T00:00:00Z")], RetentionPolicy())
        self.assertEqual(plan.keep_ids, ("a",))

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.ARTIFACTS, policy(keep_latest=10))
        self.assertEqual(plan.prune, ())

    def test_verify_rejects_unsafe_plans(self) -> None:
        artifacts = [parse_artifact(raw) for raw in self.ARTIFACTS]
        old, mid, new = artifacts

        def plan(keep, prune) -> RetentionPlan:
            return RetentionPlan(
                tuple(RetentionDecision(a) for a in keep),
                tuple(RetentionDecision(a) for a in prune),
            )

        verify_retention_plan(plan([new, old], [mid]), artifacts, RetentionPolicy())
        for bad, pins in (
            (plan([new, mid], [old]), ()),
            (plan([old, mid], [new]), ()),
            (plan([new, old], [mid]), ("mid",)),
            (plan([new, old], []), ()),
            (plan([new, old, mid], [mid]), ()),
        ):
            with self.subTest(bad=bad, pins=pins), self.assertRaises(ValueError):
                verify_retention_plan(bad, artifacts, RetentionPolicy(), pinned_ids=pins)

    def test_verify_rejects_stale_plan(self) -> None:
        plan = plan_retention(self.ARTIFACTS, policy())
        artifacts = [parse_artifact(raw) for raw in self.ARTIFACTS]
        artifacts[1] = Artifact("mid", artifacts[1].created_at, 20, pinned=True)
        with self.assertRaises(ValueError):
            verify_retention_plan(plan, artifacts, policy())


class TestPlanContract(unittest.TestCase):
    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(
            plan.to_dict(), {"keep": [], "prune": [], "kept_bytes": 0, "reclaimed_bytes": 0}
        )

    def test_to_dict_and_byte_totals(self) -> None:
        plan = plan_retention(
            [art("a", "2026-01-01T00:00:00Z", 10), art("b", "2026-01-02T00:00:00Z", 7)],
            RetentionPolicy(),
        )
        self.assertEqual(
            plan.to_dict(),
            {
                "keep": [{"id": "b", "size_bytes": 7, "reasons": ["latest"]}],
                "prune": [{"id": "a", "size_bytes": 10, "reasons": []}],
                "kept_bytes": 7,
                "reclaimed_bytes": 10,
            },
        )

    def test_ties_and_input_order_are_deterministic(self) -> None:
        artifacts = [art(name, "2026-01-01T00:00:00Z") for name in "cab"]
        for perm in itertools.permutations(artifacts):
            plan = plan_retention(perm, RetentionPolicy(daily=1))
            self.assertEqual(plan.keep_ids, ("a",))
            self.assertEqual(plan.prune_ids, ("b", "c"))

    def test_aware_datetimes_are_normalized_to_utc(self) -> None:
        local = datetime(2026, 1, 1, 1, tzinfo=timezone(timedelta(hours=3)))
        artifact = Artifact("a", local, 1)
        self.assertEqual(artifact.created_at, datetime(2025, 12, 31, 22, tzinfo=timezone.utc))
        self.assertIs(artifact.created_at.tzinfo, timezone.utc)

    def test_rejects_invalid_artifacts(self) -> None:
        good = art("a", "2026-01-01T00:00:00Z")
        for change, error in (
            ({"id": ""}, ValueError),
            ({"id": 1}, TypeError),
            ({"created_at": "2026-01-01T00:00:00"}, ValueError),
            ({"created_at": "yesterday"}, ValueError),
            ({"created_at": 0}, TypeError),
            ({"size_bytes": -1}, ValueError),
            ({"size_bytes": True}, TypeError),
            ({"pinned": "false"}, TypeError),
            ({"pined": True}, ValueError),
        ):
            with self.subTest(change=change), self.assertRaises(error):
                parse_artifact({**good, **change})

    def test_rejects_invalid_policy(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{name: -1})
                with self.assertRaises(TypeError):
                    RetentionPolicy(**{name: 1.5})

    def test_rejects_invalid_arguments(self) -> None:
        one = art("a", "2026-01-01T00:00:00Z")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan_retention([one, one], RetentionPolicy())
        with self.assertRaisesRegex(ValueError, "match no artifact"):
            plan_retention([one], RetentionPolicy(), pinned_ids=["ghost"])
        with self.assertRaises(TypeError):
            plan_retention([one], RetentionPolicy(), pinned_ids="a")
        with self.assertRaises(TypeError):
            plan_retention(one, RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([one], {"daily": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
