import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_028 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_offset_timestamp_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifact = Artifact("a", at(2026, 1, 1, 1, tz=plus_two), 1)
        self.assertEqual(artifact.created_at, at(2025, 12, 31, 23))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_daily_bucket_uses_utc_date(self) -> None:
        # 01:30 at UTC+2 is 23:30 UTC on the previous day, so these two
        # artifacts fall into different UTC days.
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            Artifact("late", at(2026, 1, 2, 1, 30, tz=plus_two), 1),
            Artifact("early", at(2026, 1, 2, 0, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])
        self.assertEqual(plan.prune, ())


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("h10-00", at(2026, 3, 1, 10, 0), 1),
            Artifact("h10-59", at(2026, 3, 1, 10, 59, 59), 1),
            Artifact("h11-00", at(2026, 3, 1, 11, 0), 1),
            Artifact("h09-30", at(2026, 3, 1, 9, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-00", "h10-59"])
        self.assertEqual(names(plan.prune), ["h10-00", "h09-30"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("before", at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("midnight", at(2026, 3, 2, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "before"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            Artifact("sun", at(2026, 3, 8, 23), 1),  # Sunday, ISO week 10
            Artifact("sat", at(2026, 3, 7, 12), 1),  # Saturday, ISO week 10
            Artifact("mon", at(2026, 3, 9, 0), 1),  # Monday, ISO week 11
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_boundary_across_year(self) -> None:
        artifacts = [
            Artifact("dec-1", at(2025, 12, 1), 1),
            Artifact("dec-31", at(2025, 12, 31, 23, 59), 1),
            Artifact("jan-1", at(2026, 1, 1), 1),
            Artifact("nov", at(2025, 11, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan-1", "dec-31"])
        self.assertEqual(names(plan.prune), ["dec-1", "nov"])

    def test_combined_policy_records_reasons(self) -> None:
        start = at(2026, 3, 31, 12)
        artifacts = [Artifact(f"b{i:03d}", start - timedelta(hours=6 * i), 1) for i in range(200)]
        policy = RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b000"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b001"], ("hourly",))
        self.assertEqual(plan.reasons["b002"], ("hourly",))
        # b003 (2026-03-30 18:00) is the newest artifact of the previous day.
        self.assertEqual(plan.reasons["b003"], ("daily",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertFalse(set(names(plan.keep)) & set(names(plan.prune)))
        # b122 is 2026-03-01 00:00; February's newest artifact is b123.
        self.assertNotIn("b122", plan.reasons)
        self.assertEqual(plan.reasons["b123"], ("monthly",))

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2026, 3, 1) + timedelta(hours=5 * i), 1) for i in range(20)]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy))

    def test_zero_counts_keep_only_latest_floor(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2026, 3, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))


class TestPinnedAndProtected(unittest.TestCase):
    def test_pinned_kept_with_all_counts_zero(self) -> None:
        artifacts = [
            Artifact("old-release", at(2020, 1, 1), 10, pinned=True),
            Artifact("other", at(2021, 1, 1), 20),
            Artifact("newest", at(2026, 1, 1), 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-release"])
        self.assertEqual(plan.reasons["old-release"], ("pinned",))
        self.assertEqual(names(plan.prune), ["newest", "other"])

    def test_pinned_overrides_bucket_loss(self) -> None:
        artifacts = [
            Artifact("newer", at(2026, 3, 1, 10, 30), 1),
            Artifact("older-pinned", at(2026, 3, 1, 10, 0), 1, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "older-pinned"])
        self.assertIn("older-pinned", plan.protected)

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = Artifact("p", at(2026, 1, 1), 1, pinned=True)
        with self.assertRaises(RetentionError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = Artifact("l", at(2026, 1, 1), 1)
        with self.assertRaises(RetentionError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"})))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        artifacts = [
            Artifact(f"a{i}", at(2026, 1, 1) + timedelta(hours=7 * i), 1, pinned=i % 13 == 0)
            for i in range(150)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=5),
            RetentionPolicy(hourly=4, daily=7, weekly=4, monthly=3, keep_latest=3),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertLessEqual({a.name for a in artifacts if a.pinned}, plan.protected)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep-latest", at(2026, 3, 3), 1_000),
            Artifact("pinned", at(2026, 3, 1), 4_096, pinned=True),
            Artifact("prune-a", at(2026, 3, 2), 250),
            Artifact("prune-b", at(2026, 2, 28), 750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["prune-a", "prune-b"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [Artifact("only", at(2026, 3, 1), 123)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", at(2026, 1, 1), -1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("a", at(2026, 1, 1), 1), Artifact("a", at(2026, 1, 2), 1)]
        with self.assertRaises(RetentionError):
            plan_retention(artifacts, RetentionPolicy())
