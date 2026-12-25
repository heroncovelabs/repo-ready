import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_091 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz=UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_offset_timestamps_are_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifact = art("a", 2026, 3, 1, 1, 30, tz=plus_two)
        self.assertEqual(artifact.created_at, datetime(2026, 2, 28, 23, 30, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_daily_buckets_use_utc_days_not_local_days(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 2026-03-01 21:00 at UTC-5 is 2026-03-02 02:00 UTC: same UTC day as "b".
        artifacts = [
            art("a", 2026, 3, 1, 21, tz=minus_five),
            art("b", 2026, 3, 2, 1),
            art("c", 2026, 3, 1, 12),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1), 1)


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            art("h10_59", 2026, 1, 1, 10, 59, 59),
            art("h11_00", 2026, 1, 1, 11, 0, 0),
            art("h10_00", 2026, 1, 1, 10, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11_00", "h10_59"])
        self.assertEqual(names(plan.prune), ["h10_00"])

    def test_day_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 1, 1, 23, 59, 59),
            art("after", 2026, 1, 2, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_iso_week_boundary_between_sunday_and_monday(self) -> None:
        artifacts = [
            art("mon", 2026, 1, 5, 0),  # Monday, ISO week 2
            art("sun", 2026, 1, 4, 23),  # Sunday, ISO week 1
            art("thu", 2026, 1, 1, 12),  # Thursday, ISO week 1
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["thu"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("mar1", 2026, 3, 1, 0),
            art("feb28", 2026, 2, 28, 23, 59),
            art("feb1", 2026, 2, 1, 0),
            art("jan", 2026, 1, 15),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar1", "feb28"])
        self.assertEqual(names(plan.prune), ["feb1", "jan"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 31, 23, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:02d}", start - timedelta(hours=6 * i), 10) for i in range(130)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b00"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b01"], ("hourly",))
        self.assertEqual(plan.reasons["b04"], ("daily",))
        self.assertEqual(plan.reasons["b08"], ("daily",))
        # 2026-01-25 23:00 is the newest artifact of ISO week 4.
        self.assertEqual(plan.reasons["b24"], ("weekly",))
        # 2025-12-31 23:00 is the newest artifact of December.
        self.assertEqual(plan.reasons["b124"], ("monthly",))
        self.assertEqual(names(plan.keep), ["b00", "b01", "b04", "b08", "b24", "b124"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 130)
        self.assertEqual(set(names(plan.keep)), set(plan.reasons))

    def test_result_is_independent_of_input_order(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, 1 + i % 5, i % 24) for i in range(20)]
        policy = RetentionPolicy(hourly=3, daily=2, keep_latest=1)
        self.assertEqual(
            plan_retention(artifacts, policy).to_dict(),
            plan_retention(reversed(artifacts), policy).to_dict(),
        )


class TestSafetyAndPins(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, 1, i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons, {"a4": ("latest",), "a3": ("latest",)})

    def test_pinned_artifact_survives_zero_counts(self) -> None:
        artifacts = [
            art("old", 2025, 1, 1, pinned=True),
            art("mid", 2026, 1, 1),
            art("new", 2026, 6, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old"])
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"old"}))

    def test_pinned_overrides_losing_bucket_representative(self) -> None:
        artifacts = [
            art("late", 2026, 1, 1, 18),
            art("early", 2026, 1, 1, 6, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "early"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        floor = art("f", 2026, 1, 2)
        with self.assertRaises(RetentionError):
            verify_plan(RetentionPlan((), (pinned,), {}, frozenset()))
        with self.assertRaises(RetentionError):
            verify_plan(RetentionPlan((), (floor,), {}, frozenset({"f"})))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"a{i}", start + timedelta(hours=7 * i), i, pinned=i % 9 == 0)
            for i in range(60)
        ]
        for keep_latest in range(4):
            plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=keep_latest))
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("a", 2026, 1, 3, size=1_000),
            art("b", 2026, 1, 2, size=2_500),
            art("c", 2026, 1, 1, size=4_000, pinned=True),
            art("d", 2025, 12, 31, size=7),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["b", "d"])
        self.assertEqual(plan.reclaimed_bytes, 2_507)
        self.assertEqual(plan.to_dict()["reclaimed_bytes"], 2_507)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art("a", 2026, 1, 1, size=50), art("b", 2026, 1, 2, size=60)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            art("a", 2026, 1, 1, size=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
