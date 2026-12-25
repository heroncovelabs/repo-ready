import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_097 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in items]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("naive", datetime(2026, 1, 1, 12, 0))

    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 00:30 at +02:00 is 22:30 UTC on the previous day.
        artifacts = [
            art("local", datetime(2026, 1, 1, 0, 30, tzinfo=plus_two)),
            art("utc", datetime(2026, 1, 1, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc", "local"])
        self.assertEqual(plan.prune, ())

    def test_same_instant_in_different_offsets_shares_a_bucket(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("east", datetime(2026, 3, 10, 7, 0, tzinfo=minus_five)),
            art("utc", datetime(2026, 3, 10, 12, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc"])
        self.assertEqual(names(plan.prune), ["east"])


class TestBucketBoundaries(unittest.TestCase):
    def assert_split(self, before: datetime, after: datetime, policy: RetentionPolicy) -> None:
        extra = before - timedelta(seconds=1)
        artifacts = [art("extra", extra), art("before", before), art("after", after)]
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["extra"])

    def test_hour_boundary(self) -> None:
        self.assert_split(
            datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC),
            datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC),
            RetentionPolicy(hourly=2, keep_latest=0),
        )

    def test_day_boundary(self) -> None:
        self.assert_split(
            datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC),
            datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC),
            RetentionPolicy(daily=2, keep_latest=0),
        )

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        self.assert_split(
            datetime(2026, 5, 3, 23, 59, 59, tzinfo=UTC),  # Sunday
            datetime(2026, 5, 4, 0, 0, 0, tzinfo=UTC),  # Monday
            RetentionPolicy(weekly=2, keep_latest=0),
        )

    def test_month_boundary(self) -> None:
        self.assert_split(
            datetime(2026, 1, 31, 23, 59, 59, tzinfo=UTC),
            datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC),
            RetentionPolicy(monthly=2, keep_latest=0),
        )

    def test_newest_artifact_of_each_bucket_is_kept(self) -> None:
        artifacts = [
            art(f"d{day}h{hour}", datetime(2026, 6, day, hour, tzinfo=UTC))
            for day in (1, 2, 3)
            for hour in (6, 18)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d3h18", "d2h18"])
        self.assertEqual(plan.reasons["d3h18"], ("daily",))

    def test_combined_gfs_policy(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i:03d}", start + timedelta(hours=6 * i)) for i in range(240)]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        kept = set(names(plan.keep))
        for label, count in (("hourly", 3), ("daily", 7), ("weekly", 4), ("monthly", 3)):
            tagged = [name for name, why in plan.reasons.items() if label in why]
            self.assertEqual(len(tagged), count, label)
        self.assertEqual(len(kept) + len(plan.prune), 240)
        self.assertTrue(kept.isdisjoint(names(plan.prune)))


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 2, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i)) for i in range(6)]

    def test_safety_floor_survives_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4"])
        self.assertEqual(plan.reasons["b5"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))

    def test_default_policy_keeps_latest_one(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b5"])

    def test_pinned_override_survives_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old"])
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertNotIn("old", names(plan.prune))

    def test_pinned_artifact_does_not_consume_floor(self) -> None:
        artifacts = self.artifacts + [art("old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["b5", "old"])

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        floor = art("f", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"c{i}", start + timedelta(hours=5 * i), pinned=i % 7 == 0) for i in range(100)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, keep_latest=5),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertTrue(pruned.isdisjoint(plan.protected))
            self.assertFalse(any(a.pinned for a in plan.prune))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 4, 1, tzinfo=UTC)
        artifacts = [
            art("new", start + timedelta(days=3), size=1_000),
            art("mid", start + timedelta(days=2), size=2_500),
            art("pin", start + timedelta(days=1), size=9_999, pinned=True),
            art("old", start, size=4_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_reclaimed_when_everything_is_kept(self) -> None:
        start = datetime(2026, 4, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", start + timedelta(days=i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("neg", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when), art("a", when)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
