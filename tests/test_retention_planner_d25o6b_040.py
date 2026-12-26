import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_040 import (
    Artifact,
    RetentionPolicy,
    RetentionSafetyError,
    bucket_key,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-03-01 01:30 +02:00 is still February in UTC.
        late_feb = art("late-feb", datetime(2026, 3, 1, 1, 30, tzinfo=plus_two))
        early_feb = art("early-feb", datetime(2026, 2, 28, 10, tzinfo=UTC))
        self.assertEqual(bucket_key("monthly", late_feb.created_at), (2026, 2))

        plan = plan_retention([early_feb, late_feb], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late-feb"])
        self.assertEqual(names(plan.prune), ["early-feb"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 20:00 -05:00 is 01:00 UTC the next day, newer than 23:00 UTC.
        newer = art("newer", datetime(2026, 5, 1, 20, tzinfo=minus_five))
        older = art("older", datetime(2026, 5, 1, 23, tzinfo=UTC))
        plan = plan_retention([older, newer], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["newer"])


class TestBucketBoundaries(unittest.TestCase):
    def assert_boundary(self, granularity: str, before: datetime, after: datetime) -> None:
        artifacts = [art("before", before), art("after", after)]
        one = plan_retention(artifacts, RetentionPolicy(keep_latest=0, **{granularity: 1}))
        self.assertEqual(names(one.keep), ["after"])
        two = plan_retention(artifacts, RetentionPolicy(keep_latest=0, **{granularity: 2}))
        self.assertEqual(names(two.keep), ["after", "before"])
        self.assertEqual(two.reasons["before"], (granularity,))

    def test_hour_boundary(self) -> None:
        self.assert_boundary(
            "hourly", datetime(2026, 6, 1, 9, 59, 59, tzinfo=UTC), datetime(2026, 6, 1, 10, tzinfo=UTC)
        )

    def test_day_boundary(self) -> None:
        self.assert_boundary(
            "daily", datetime(2026, 6, 1, 23, 59, 59, tzinfo=UTC), datetime(2026, 6, 2, tzinfo=UTC)
        )

    def test_iso_week_boundary(self) -> None:
        # Sunday 2026-12-27 ends ISO week 52; Monday 2026-12-28 starts week 53.
        self.assert_boundary(
            "weekly", datetime(2026, 12, 27, 23, 59, tzinfo=UTC), datetime(2026, 12, 28, tzinfo=UTC)
        )

    def test_month_boundary(self) -> None:
        self.assert_boundary(
            "monthly", datetime(2026, 1, 31, 23, 59, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)
        )

    def test_same_bucket_keeps_only_newest(self) -> None:
        artifacts = [art(f"b{m}", datetime(2026, 6, 1, 10, m, tzinfo=UTC)) for m in (0, 15, 30)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b30"])
        self.assertEqual(names(plan.prune), ["b15", "b0"])


class TestGfsClassification(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        # One artifact every 6 hours for 70 days.
        self.artifacts = [art(f"build-{i:03d}", start + timedelta(hours=6 * i)) for i in range(280)]

    def test_counts_per_granularity(self) -> None:
        policy = RetentionPolicy(hourly=4, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(self.artifacts, policy)
        for granularity, count in (("hourly", 4), ("daily", 7), ("weekly", 4), ("monthly", 3)):
            tagged = [n for n, why in plan.reasons.items() if granularity in why]
            self.assertEqual(len(tagged), count, granularity)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(self.artifacts))
        self.assertEqual(set(plan.reasons), set(names(plan.keep)))

    def test_rules_overlap_on_newest(self) -> None:
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, keep_latest=1)
        plan = plan_retention(self.artifacts, policy)
        self.assertEqual(names(plan.keep), ["build-279"])
        self.assertEqual(plan.reasons["build-279"], ("latest", "hourly", "daily", "weekly", "monthly"))

    def test_input_order_does_not_matter(self) -> None:
        policy = RetentionPolicy(daily=5, monthly=2)
        forward = plan_retention(self.artifacts, policy)
        backward = plan_retention(list(reversed(self.artifacts)), policy)
        self.assertEqual(forward, backward)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention(self.artifacts + [self.artifacts[0]], RetentionPolicy())
        with self.assertRaises(ValueError):
            bucket_key("yearly", self.artifacts[0].created_at)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 3, 1, tzinfo=UTC)
        self.artifacts = [art(f"a{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_still_keep_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("release", datetime(2025, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_survives_being_outside_every_bucket(self) -> None:
        pinned = art("old-pin", datetime(2026, 3, 1, 1, tzinfo=UTC), pinned=True)
        plan = plan_retention(self.artifacts + [pinned], RetentionPolicy(daily=2, keep_latest=1))
        self.assertIn("old-pin", names(plan.keep))
        self.assertNotIn("old-pin", names(plan.prune))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        tampered = dataclasses.replace(plan, prune=plan.prune + plan.keep)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered)

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        pinned = art("pin", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(dataclasses.replace(plan, prune=plan.prune + (pinned,)))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_and_retained_bytes(self) -> None:
        start = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]
        artifacts[0] = dataclasses.replace(artifacts[0], pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        # Kept: a4 (latest, 50) and a0 (pinned, 10); pruned: a1..a3 (20 + 30 + 40).
        self.assertEqual(names(plan.prune), ["a3", "a2", "a1"])
        self.assertEqual(plan.reclaimed_bytes, 90)
        self.assertEqual(plan.retained_bytes, 60)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", datetime(2026, 3, 1, tzinfo=UTC), size=500)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", datetime(2026, 3, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
