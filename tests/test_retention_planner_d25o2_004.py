import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_004 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *when: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 3, 1, 10, 5),
            art("b", 2026, 3, 1, 10, 45),
            art("c", 2026, 3, 1, 11, 15),
            art("d", 2026, 3, 1, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d", "c"])
        self.assertEqual(names(plan.prune), ["b", "a"])

    def test_counts_combine_across_granularities(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"build-{i:03d}", start + timedelta(days=i), 10) for i in range(90)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, weekly=3, monthly=3, keep_latest=0))
        # Daily: Mar 31, 30, 29.  Weekly (ISO): Tue Mar 31, Sun Mar 29, Sun Mar 22.
        # Monthly: Mar 31, Feb 28, Jan 31.
        self.assertEqual(
            names(plan.keep),
            ["build-089", "build-088", "build-087", "build-080", "build-058", "build-030"],
        )
        self.assertEqual(plan.reasons["build-089"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["build-087"], ("daily", "weekly"))
        self.assertEqual(plan.reasons["build-080"], ("weekly",))
        self.assertEqual(len(plan.prune), 84)

    def test_counts_skip_empty_periods(self) -> None:
        artifacts = [art("jan", 2026, 1, 15), art("apr", 2026, 4, 15), art("jun", 2026, 6, 15)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jun", "apr"])

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"x{i}", 2026, 5, 1 + i, 9) for i in range(6)]
        policy = RetentionPolicy(daily=2, weekly=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy))

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestUtcTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 3, 1, 12), 1)

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("morning", 2026, 3, 1, 10),
            # 2026-03-02 01:30+05:00 is 2026-03-01 20:30 UTC: same UTC day as "morning".
            art("late", 2026, 3, 2, 1, 30, tz=plus_five),
            art("prev-day", 2026, 2, 28, 23),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "prev-day"])
        self.assertEqual(names(plan.prune), ["morning"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("utc", 2026, 3, 1, 12),
            # 05:00-08:00 is 13:00 UTC, so it is newer despite the earlier wall clock.
            art("pacific", 2026, 3, 1, 5, tz=minus_eight),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["pacific"])


class TestBucketBoundaries(unittest.TestCase):
    def assert_distinct_buckets(self, policy: RetentionPolicy, older: Artifact, newer: Artifact) -> None:
        plan = plan_retention([older, newer], policy)
        self.assertEqual(names(plan.keep), [newer.name, older.name])

    def assert_same_bucket(self, policy: RetentionPolicy, older: Artifact, newer: Artifact) -> None:
        plan = plan_retention([older, newer], policy)
        self.assertEqual(names(plan.keep), [newer.name])

    def test_hour_boundary(self) -> None:
        policy = RetentionPolicy(hourly=2, keep_latest=0)
        self.assert_distinct_buckets(policy, art("a", 2026, 3, 1, 10, 59, 59), art("b", 2026, 3, 1, 11))
        self.assert_same_bucket(policy, art("a", 2026, 3, 1, 11), art("b", 2026, 3, 1, 11, 59, 59))

    def test_day_boundary(self) -> None:
        policy = RetentionPolicy(daily=2, keep_latest=0)
        self.assert_distinct_buckets(policy, art("a", 2026, 3, 1, 23, 59, 59), art("b", 2026, 3, 2))
        self.assert_same_bucket(policy, art("a", 2026, 3, 2), art("b", 2026, 3, 2, 23, 59, 59))

    def test_iso_week_boundary(self) -> None:
        policy = RetentionPolicy(weekly=2, keep_latest=0)
        # 2026-03-08 is a Sunday, 2026-03-09 a Monday.
        self.assert_distinct_buckets(policy, art("sun", 2026, 3, 8, 23, 59), art("mon", 2026, 3, 9))
        self.assert_same_bucket(policy, art("mon", 2026, 3, 9), art("sun", 2026, 3, 15, 23, 59))

    def test_iso_week_spanning_new_year(self) -> None:
        policy = RetentionPolicy(weekly=2, keep_latest=0)
        # 2025-12-31 and 2026-01-01 both fall in ISO week 2026-W01.
        self.assert_same_bucket(policy, art("dec", 2025, 12, 31), art("jan", 2026, 1, 1))

    def test_month_boundary(self) -> None:
        policy = RetentionPolicy(monthly=2, keep_latest=0)
        self.assert_distinct_buckets(policy, art("jan", 2026, 1, 31, 23, 59, 59), art("feb", 2026, 2, 1))
        self.assert_same_bucket(policy, art("feb1", 2026, 2, 1), art("feb28", 2026, 2, 28, 23))


class TestSafetyProtection(unittest.TestCase):
    def test_latest_floor_survives_zero_counts(self) -> None:
        artifacts = [art(f"n{i}", 2026, 3, 1, i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["n4", "n3"])
        self.assertEqual(plan.protected, frozenset({"n4", "n3"}))
        self.assertEqual(plan.reasons["n4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", 2026, 1, 1), art("new", 2026, 2, 1)]
        self.assertEqual(names(plan_retention(artifacts, RetentionPolicy()).keep), ["new"])

    def test_pinned_kept_with_zero_counts_and_no_floor(self) -> None:
        artifacts = [art("old-pinned", 2025, 1, 1, pinned=True), art("a", 2026, 3, 1), art("b", 2026, 3, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertIn("old-pinned", plan.protected)

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("early", 2026, 3, 1, 8, pinned=True),
            art("late", 2026, 3, 1, 20),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "early"])
        self.assertEqual(plan.prune, ())

    def test_pinned_does_not_consume_bucket_slots(self) -> None:
        artifacts = [art("pin", 2026, 3, 3, pinned=True), art("d2", 2026, 3, 2), art("d1", 2026, 3, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(plan.reasons["pin"], ("pinned", "daily"))
        self.assertEqual(names(plan.keep), ["pin", "d2"])
        self.assertEqual(names(plan.prune), ["d1"])

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=7 * i), 1, pinned=i % 13 == 0) for i in range(200)
        ]
        for policy in (RetentionPolicy(keep_latest=0), RetentionPolicy(hourly=3, daily=2, keep_latest=5)):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(artifact.pinned for artifact in plan.prune))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("keep-me", 2026, 3, 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("latest", 2026, 3, 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))

    def test_verify_plan_rejects_overlap(self) -> None:
        a = art("a", 2026, 3, 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(a,), prune=(a,)))


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            art("new", 2026, 3, 3, size=1_000),
            art("mid", 2026, 3, 2, size=2_500),
            art("old", 2026, 3, 1, size=4_000),
            art("pin", 2026, 2, 1, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 6_500)
        self.assertEqual(plan.retained_bytes, 10_999)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"h{i}", 2026, 3, 1, i, size=50) for i in range(4)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=10))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 200)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", 2026, 3, 1, size=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("dup", 2026, 3, 1), art("dup", 2026, 3, 2)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
