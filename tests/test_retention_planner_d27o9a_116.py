import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_116 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def build(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 1, 1, 12), 1)

    def test_aware_timestamp_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifact = build("a", at(2026, 3, 1, 1, 30, tz=plus_two))
        self.assertEqual(artifact.created_at, at(2026, 2, 28, 23, 30))
        self.assertEqual(artifact.created_at.tzinfo, UTC)

    def test_buckets_use_utc_not_local_offset(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            build("feb-early", at(2026, 2, 28, 22, 0)),
            build("feb-late-local-march", at(2026, 3, 1, 1, 30, tz=plus_two)),
            build("march", at(2026, 3, 1, 0, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"march", "feb-late-local-march"})
        self.assertEqual(names(plan.prune), {"feb-early"})

    def test_negative_size_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build("bad", at(2026, 1, 1), size=-1)


class TestBucketBoundaries(unittest.TestCase):
    def keep_two_buckets(self, tier: str, older: datetime, newer: datetime) -> RetentionPlan:
        artifacts = [build("older", older), build("newer", newer)]
        return plan_retention(artifacts, RetentionPolicy(keep_latest=0, **{tier: 2}))

    def test_hour_boundary_splits_buckets(self) -> None:
        plan = self.keep_two_buckets("hourly", at(2026, 5, 1, 10, 59, 59), at(2026, 5, 1, 11, 0, 0))
        self.assertEqual(names(plan.keep), {"older", "newer"})

    def test_same_hour_keeps_only_newest(self) -> None:
        plan = self.keep_two_buckets("hourly", at(2026, 5, 1, 10, 0, 0), at(2026, 5, 1, 10, 59, 59))
        self.assertEqual(names(plan.keep), {"newer"})
        self.assertEqual(names(plan.prune), {"older"})

    def test_day_boundary_splits_buckets(self) -> None:
        plan = self.keep_two_buckets("daily", at(2026, 5, 1, 23, 59, 59), at(2026, 5, 2, 0, 0, 0))
        self.assertEqual(names(plan.keep), {"older", "newer"})

    def test_iso_week_boundary_splits_sunday_and_monday(self) -> None:
        plan = self.keep_two_buckets("weekly", at(2026, 12, 27, 23, 59), at(2026, 12, 28, 0, 0))
        self.assertEqual(names(plan.keep), {"older", "newer"})

    def test_same_iso_week_keeps_only_newest(self) -> None:
        plan = self.keep_two_buckets("weekly", at(2026, 12, 21, 0, 0), at(2026, 12, 27, 23, 59))
        self.assertEqual(names(plan.keep), {"newer"})

    def test_month_boundary_splits_buckets(self) -> None:
        plan = self.keep_two_buckets("monthly", at(2026, 1, 31, 23, 59, 59), at(2026, 2, 1, 0, 0, 0))
        self.assertEqual(names(plan.keep), {"older", "newer"})


class TestGfsClassification(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2026, 1, 1)
        # One build every six hours for 70 days.
        self.artifacts = [build(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(280)]

    def test_tiers_combine_into_keep_set(self) -> None:
        policy = RetentionPolicy(hourly=4, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(self.artifacts, policy)
        hourly = {name for name, why in plan.reasons.items() if "hourly" in why}
        daily = {name for name, why in plan.reasons.items() if "daily" in why}
        weekly = {name for name, why in plan.reasons.items() if "weekly" in why}
        monthly = {name for name, why in plan.reasons.items() if "monthly" in why}
        self.assertEqual(hourly, {"b279", "b278", "b277", "b276"})
        self.assertEqual(len(daily), 7)
        self.assertEqual(len(weekly), 4)
        self.assertEqual(monthly, {"b279", "b235", "b123"})
        self.assertEqual(names(plan.keep), hourly | daily | weekly | monthly)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(self.artifacts))
        self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_gaps_do_not_consume_slots(self) -> None:
        artifacts = [
            build("day1", at(2026, 4, 1, 12)),
            build("day5", at(2026, 4, 5, 12)),
            build("day10", at(2026, 4, 10, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"day10", "day5"})

    def test_input_order_does_not_matter(self) -> None:
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2)
        forward = plan_retention(self.artifacts, policy)
        backward = plan_retention(list(reversed(self.artifacts)), policy)
        self.assertEqual(forward, backward)

    def test_duplicate_names_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([build("x", at(2026, 1, 1)), build("x", at(2026, 1, 2))], RetentionPolicy())

    def test_negative_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestSafetyRules(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [build(f"a{i}", at(2026, 6, 1) + timedelta(days=i)) for i in range(10)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), {"a9", "a8", "a7"})
        self.assertEqual(plan.protected, {"a9", "a8", "a7"})
        self.assertEqual(plan.reasons["a9"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a9"})

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [*self.artifacts, build("release", at(2025, 1, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_kept_when_outside_every_bucket(self) -> None:
        artifacts = [*self.artifacts, build("old-pin", at(2020, 1, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, monthly=1, keep_latest=1))
        self.assertIn("old-pin", names(plan.keep))
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = build("pin", at(2026, 1, 1), pinned=True)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = build("latest", at(2026, 1, 1))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_prune_set(self) -> None:
        artifacts = [
            build("new", at(2026, 7, 3), size=1_000),
            build("mid", at(2026, 7, 2), size=2_500),
            build("old", at(2026, 7, 1), size=4_000),
            build("pin", at(2026, 6, 1), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [build("a", at(2026, 7, 1), size=10), build("b", at(2026, 7, 2), size=20)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=1, keep_latest=2))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
