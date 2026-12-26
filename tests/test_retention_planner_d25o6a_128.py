import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_128 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimezones(unittest.TestCase):
    def test_buckets_use_utc_not_local_date(self) -> None:
        # 23:30 on the 10th at UTC-5 is 04:30 UTC on the 11th: same UTC day as "b".
        local = timezone(timedelta(hours=-5))
        a = art("a", datetime(2026, 3, 10, 23, 30, tzinfo=local))
        b = art("b", utc(2026, 3, 11, 10, 0))
        plan = plan_retention([a, b], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_offset_moves_artifact_into_previous_utc_day(self) -> None:
        # 00:30 on the 1st at UTC+2 is 22:30 UTC on the 31st: a distinct day.
        plus_two = timezone(timedelta(hours=2))
        a = art("a", datetime(2026, 1, 1, 0, 30, tzinfo=plus_two))
        b = art("b", utc(2026, 1, 1, 1, 0))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b", "a"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)


class TestBucketBoundaries(unittest.TestCase):
    def check_boundary(self, policy_field: str, before: datetime, after: datetime) -> None:
        artifacts = [art("before", before), art("after", after)]
        one = plan_retention(artifacts, RetentionPolicy(keep_latest=0, **{policy_field: 1}))
        self.assertEqual(names(one.keep), ["after"])
        two = plan_retention(artifacts, RetentionPolicy(keep_latest=0, **{policy_field: 2}))
        self.assertEqual(names(two.keep), ["after", "before"])

    def test_hour_boundary(self) -> None:
        self.check_boundary("hourly", utc(2026, 5, 1, 10, 59, 59), utc(2026, 5, 1, 11, 0, 0))

    def test_day_boundary(self) -> None:
        self.check_boundary("daily", utc(2026, 5, 1, 23, 59, 59), utc(2026, 5, 2, 0, 0, 0))

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        self.check_boundary("weekly", utc(2026, 5, 3, 23, 59, 59), utc(2026, 5, 4, 0, 0, 0))

    def test_month_boundary(self) -> None:
        self.check_boundary("monthly", utc(2026, 1, 31, 23, 59, 59), utc(2026, 2, 1, 0, 0, 0))

    def test_iso_week_spans_new_year(self) -> None:
        # 2026-12-31 and 2027-01-01 both fall in ISO week 2026-W53.
        artifacts = [art("dec31", utc(2026, 12, 31, 12)), art("jan1", utc(2027, 1, 1, 12))]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1"])

    def test_newest_artifact_in_bucket_is_kept(self) -> None:
        artifacts = [art(f"h{h}", utc(2026, 5, 1, h)) for h in range(0, 24, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h18"])


class TestClassification(unittest.TestCase):
    def test_daily_count_limits_buckets(self) -> None:
        artifacts = [art(f"d{d}", utc(2026, 5, d, 12)) for d in range(1, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d5", "d4", "d3"])
        self.assertEqual(names(plan.prune), ["d2", "d1"])

    def test_combined_gfs_policy(self) -> None:
        start = utc(2026, 1, 1)
        artifacts = [art(f"a{i:03d}", start + timedelta(hours=12 * i)) for i in range(180)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # Newest is a179 at 2026-03-31 12:00; months Mar, Feb, Jan keep their newest.
        self.assertEqual(plan.reasons["a179"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a178"], ("hourly",))
        self.assertEqual(plan.reasons["a177"], ("daily",))
        self.assertEqual(plan.reasons["a175"], ("daily", "weekly"))  # Sunday 2026-03-29 12:00
        self.assertEqual(plan.reasons["a117"], ("monthly",))  # 2026-02-28 12:00
        self.assertEqual(plan.reasons["a061"], ("monthly",))  # 2026-01-31 12:00
        self.assertEqual(len(plan.keep) + len(plan.prune), 180)
        self.assertEqual(len(plan.keep), 6)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", utc(2026, 1, 1)), art("a", utc(2026, 1, 2))], RetentionPolicy())

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [art(f"d{d}", utc(2026, 5, d)) for d in range(1, 6)]

    def test_default_policy_keeps_latest_one(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["d5"])

    def test_safety_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["d5", "d4"])
        self.assertEqual(plan.reasons["d4"], ("latest",))

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("release", utc(2020, 1, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertNotIn("release", names(plan.prune))

    def test_pinned_kept_outside_bucket_winner(self) -> None:
        # "early" loses the daily bucket to "late" but is pinned, so stays.
        artifacts = [art("early", utc(2026, 5, 1, 1), pinned=True), art("late", utc(2026, 5, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "early"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", utc(2026, 1, 1), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("latest", utc(2026, 1, 1))
        plan = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("new", utc(2026, 5, 3), size=1_000),
            art("mid", utc(2026, 5, 2), size=2_500),
            art("old", utc(2026, 5, 1), size=4_000),
            art("pin", utc(2026, 4, 1), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 6_500)
        self.assertEqual(plan.retained_bytes, 10_999)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art(f"d{d}", utc(2026, 5, d), size=10) for d in range(1, 4)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", utc(2026, 1, 1), -1)


if __name__ == "__main__":
    unittest.main()
