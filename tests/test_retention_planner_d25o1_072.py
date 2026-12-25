import dataclasses
import itertools
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_072 import (
    Artifact,
    KeptArtifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_retention_plan,
)


def art(artifact_id: str, created_at: str, size: int = 1, pinned: bool = False) -> Artifact:
    """Build an artifact from an ISO timestamp, taken as UTC if it has no offset."""
    parsed = datetime.fromisoformat(created_at)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return Artifact(artifact_id, parsed, size, pinned)


def policy(**counts: int) -> RetentionPolicy:
    """Build a policy with the latest-N floor off unless requested."""
    return RetentionPolicy(**{"min_latest": 0, **counts})


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            Artifact("a", datetime(2024, 1, 1), 1)

    def test_rejects_bad_artifact_fields(self) -> None:
        now = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for args, error in (
            ((1, now, 1), TypeError),
            ((" ", now, 1), ValueError),
            (("a", "2024-01-01", 1), TypeError),
            (("a", now, 1.5), TypeError),
            (("a", now, True), TypeError),
            (("a", now, -1), ValueError),
            (("a", now, 1, "yes"), TypeError),
        ):
            with self.subTest(args=args), self.assertRaises(error):
                Artifact(*args)

    def test_rejects_bad_policy_counts(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    RetentionPolicy(**{name: -1})
                for bad in (True, 1.0, "1", None):
                    with self.assertRaisesRegex(TypeError, name):
                        RetentionPolicy(**{name: bad})

    def test_rejects_bad_plan_arguments(self) -> None:
        item = art("a", "2024-01-01")
        with self.assertRaisesRegex(ValueError, "duplicate artifact id: 'a'"):
            plan_retention([item, item], policy())
        with self.assertRaises(TypeError):
            plan_retention(["a"], policy())
        with self.assertRaises(TypeError):
            plan_retention([item], {"daily": 1})


class TestTiers(unittest.TestCase):
    def test_each_tier_keeps_newest_of_most_recent_buckets(self) -> None:
        cases = {
            "hourly": ("2024-05-15T12:50", "2024-05-15T12:10", "2024-05-15T11:30", "2024-05-15T10:30"),
            "daily": ("2024-05-15T12:00", "2024-05-15T01:00", "2024-05-14T12:00", "2024-05-13T12:00"),
            "weekly": ("2024-05-15T12:00", "2024-05-13T12:00", "2024-05-08T12:00", "2024-05-01T12:00"),
            "monthly": ("2024-05-15T12:00", "2024-05-01T12:00", "2024-04-15T12:00", "2024-03-15T12:00"),
        }
        for tier, stamps in cases.items():
            with self.subTest(tier=tier):
                artifacts = [art(name, stamp) for name, stamp in zip("abcd", stamps)]
                plan = plan_retention(artifacts, policy(**{tier: 2}))
                self.assertEqual(plan.keep_ids, ("a", "c"))
                self.assertEqual(plan.prune_ids, ("b", "d"))
                self.assertEqual({kept.reasons for kept in plan.keep}, {(tier,)})

    def test_combined_tiers_report_all_reasons(self) -> None:
        artifacts = [
            art("a", "2024-05-15T12:00"),
            art("b", "2024-05-15T11:00"),
            art("c", "2024-05-14T12:00"),
            art("d", "2024-05-13T12:00"),
            art("e", "2024-05-08T12:00"),
            art("f", "2024-04-20T12:00"),
            art("g", "2024-04-10T12:00"),
        ]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, min_latest=1)
        )
        self.assertEqual(
            {kept.artifact.id: kept.reasons for kept in plan.keep},
            {
                "a": ("latest", "hourly", "daily", "weekly", "monthly"),
                "b": ("hourly",),
                "c": ("daily",),
                "e": ("weekly",),
                "f": ("monthly",),
            },
        )
        self.assertEqual(plan.prune_ids, ("d", "g"))

    def test_empty_buckets_do_not_consume_counts(self) -> None:
        artifacts = [art("a", "2024-05-15"), art("b", "2024-03-01"), art("c", "2023-01-01")]
        self.assertEqual(plan_retention(artifacts, policy(daily=2)).keep_ids, ("a", "b"))

    def test_count_larger_than_history_keeps_every_bucket(self) -> None:
        artifacts = [art("a", "2024-05-15"), art("b", "2024-05-14")]
        self.assertEqual(plan_retention(artifacts, policy(daily=99)).prune, ())

    def test_result_is_independent_of_input_order(self) -> None:
        artifacts = [
            art("b", "2024-05-15T12:00"),
            art("a", "2024-05-15T12:00"),
            art("c", "2024-05-14T12:00"),
        ]
        for ordering in itertools.permutations(artifacts):
            plan = plan_retention(iter(ordering), policy(daily=1))
            self.assertEqual(plan.keep_ids, ("a",))
            self.assertEqual(plan.prune_ids, ("b", "c"))

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestBucketBoundaries(unittest.TestCase):
    def assert_buckets(self, tier: str, before: str, start: str, same_bucket: bool) -> None:
        plan = plan_retention([art("old", before), art("new", start)], policy(**{tier: 2}))
        self.assertEqual(plan.prune_ids, ("old",) if same_bucket else ())

    def test_adjacent_instants_across_a_boundary_are_separate(self) -> None:
        for tier, before, start in (
            ("hourly", "2024-05-15T11:59:59.999999", "2024-05-15T12:00:00"),
            ("daily", "2024-05-14T23:59:59.999999", "2024-05-15T00:00:00"),
            ("weekly", "2024-05-12T23:59:59.999999", "2024-05-13T00:00:00"),
            ("monthly", "2024-02-29T23:59:59.999999", "2024-03-01T00:00:00"),
        ):
            with self.subTest(tier=tier):
                self.assert_buckets(tier, before, start, same_bucket=False)

    def test_first_and_last_instants_of_a_bucket_are_together(self) -> None:
        for tier, first, last in (
            ("hourly", "2024-05-15T12:00:00", "2024-05-15T12:59:59.999999"),
            ("daily", "2024-05-15T00:00:00", "2024-05-15T23:59:59.999999"),
            ("weekly", "2024-05-13T00:00:00", "2024-05-19T23:59:59.999999"),
            ("monthly", "2024-02-01T00:00:00", "2024-02-29T23:59:59.999999"),
        ):
            with self.subTest(tier=tier):
                self.assert_buckets(tier, first, last, same_bucket=True)

    def test_iso_week_spans_new_year(self) -> None:
        self.assert_buckets("weekly", "2024-12-30", "2025-01-05", same_bucket=True)

    def test_same_period_of_different_years_is_separate(self) -> None:
        self.assert_buckets("monthly", "2023-05-15", "2024-05-15", same_bucket=False)
        self.assert_buckets("weekly", "2023-05-17", "2024-05-15", same_bucket=False)


class TestUtcTimestamps(unittest.TestCase):
    def test_timestamps_are_normalized_to_utc(self) -> None:
        item = art("a", "2024-05-15T01:30:00+02:00")
        self.assertEqual(item.created_at.isoformat(), "2024-05-14T23:30:00+00:00")
        self.assertEqual(item.created_at.utcoffset(), timedelta(0))

    def test_buckets_use_utc_not_local_dates(self) -> None:
        # Different local dates, same UTC day.
        same_day = [art("a", "2024-05-15T01:30:00+02:00"), art("b", "2024-05-14T10:00:00")]
        self.assertEqual(plan_retention(same_day, policy(daily=2)).prune_ids, ("b",))
        # Same local date, different UTC days.
        two_days = [
            art("a", "2024-05-15T03:00:00+02:00"),
            art("b", "2024-05-15T01:00:00+02:00"),
        ]
        self.assertEqual(plan_retention(two_days, policy(daily=2)).prune_ids, ())

    def test_order_follows_instants_across_offsets(self) -> None:
        artifacts = [
            art("earlier", "2024-05-15T13:00:00+05:00"),
            art("later", "2024-05-15T09:00:00-05:00"),
        ]
        plan = plan_retention(artifacts, policy(min_latest=1))
        self.assertEqual(plan.keep_ids, ("later",))


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("a", "2024-05-15", 10),
            art("b", "2024-05-14", 20),
            art("c", "2024-05-13", 40),
            art("old", "2020-01-01", 80, pinned=True),
        ]

    def test_pins_and_floor_survive_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(min_latest=2))
        self.assertEqual(
            [(kept.artifact.id, kept.reasons) for kept in plan.keep],
            [("a", ("latest",)), ("b", ("latest",)), ("old", ("pinned",))],
        )
        self.assertEqual(plan.prune_ids, ("c",))

    def test_default_policy_keeps_newest(self) -> None:
        self.assertEqual(
            plan_retention(self.artifacts, RetentionPolicy()).keep_ids, ("a", "old")
        )

    def test_pin_survives_with_everything_disabled(self) -> None:
        self.assertEqual(plan_retention(self.artifacts, policy()).keep_ids, ("old",))

    def test_pin_overrides_losing_its_bucket(self) -> None:
        artifacts = [
            art("new", "2024-05-15T12:00"),
            art("pin", "2024-05-15T11:00", pinned=True),
            art("loser", "2024-05-15T10:00"),
        ]
        plan = plan_retention(artifacts, policy(daily=1))
        self.assertEqual(plan.keep_ids, ("new", "pin"))
        self.assertEqual(plan.prune_ids, ("loser",))

    def test_floor_larger_than_inventory_keeps_all(self) -> None:
        self.assertEqual(
            plan_retention(self.artifacts, RetentionPolicy(min_latest=9)).prune, ()
        )

    def test_reclaimed_bytes_count_only_pruned_artifacts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 60)
        self.assertEqual(plan.retained_bytes, 90)
        self.assertEqual(
            plan.to_dict(),
            {
                "keep": [
                    {"id": "a", "reasons": ["latest"]},
                    {"id": "old", "reasons": ["pinned"]},
                ],
                "prune": ["b", "c"],
                "reclaimed_bytes": 60,
                "retained_bytes": 90,
            },
        )

    def test_protected_artifacts_are_never_pruned_for_any_policy(self) -> None:
        total = sum(artifact.size_bytes for artifact in self.artifacts)
        for hourly, daily, weekly, monthly, floor in itertools.product(range(3), repeat=5):
            plan = plan_retention(
                self.artifacts, RetentionPolicy(hourly, daily, weekly, monthly, floor)
            )
            protected = {"old", *("a", "b", "c")[:floor]}
            self.assertTrue(protected.isdisjoint(plan.prune_ids))
            self.assertEqual(plan.reclaimed_bytes + plan.retained_bytes, total)


class TestVerifyRetentionPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.pin = art("pin", "2024-05-13", pinned=True)
        self.new = art("new", "2024-05-15")
        self.mid = art("mid", "2024-05-14")
        self.artifacts = [self.pin, self.new, self.mid]

    def forged(self, rules: RetentionPolicy, *pruned: Artifact) -> RetentionPlan:
        return RetentionPlan(
            policy=rules,
            keep=tuple(KeptArtifact(a, ()) for a in self.artifacts if a not in pruned),
            prune=pruned,
        )

    def test_accepts_safe_plan(self) -> None:
        verify_retention_plan(self.forged(RetentionPolicy(), self.mid), self.artifacts)

    def test_rejects_protected_artifacts_in_prune_set(self) -> None:
        for rules, victim, reason in (
            (policy(), self.pin, "pinned"),
            (policy(min_latest=1), self.new, "latest"),
            (policy(daily=2), self.mid, "daily"),
        ):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(
                    RetentionSafetyError, rf"'{victim.id}' \({reason}\)"
                ):
                    verify_retention_plan(self.forged(rules, victim), self.artifacts)

    def test_rejects_incomplete_or_overlapping_plan(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        for bad in (
            dataclasses.replace(plan, prune=()),
            dataclasses.replace(plan, keep=plan.keep + (KeptArtifact(self.mid, ()),)),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(
                RetentionSafetyError, "exactly once"
            ):
                verify_retention_plan(bad, self.artifacts)

    def test_rejects_plan_with_stale_pin_state(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        repinned = [self.pin, self.new, dataclasses.replace(self.mid, pinned=True)]
        with self.assertRaises(RetentionSafetyError):
            verify_retention_plan(plan, repinned)


if __name__ == "__main__":
    unittest.main()
