import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_091 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz=UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class ArtifactValidationTests(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 10)

    def test_timestamp_normalised_to_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifact = art("a", 2026, 1, 1, 3, tz=plus_five)
        self.assertEqual(artifact.created_at, datetime(2025, 12, 31, 22, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_negative_size_and_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", 2026, 1, 1, size=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


class GfsClassificationTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", 2026, 3, 1, 10, 5),
            art("h10b", 2026, 3, 1, 10, 55),
            art("h11", 2026, 3, 1, 11, 0),
            art("h09", 2026, 3, 1, 9, 59, 59),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a", "h09"])

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 3, 1, 23, 59, 59),
            art("after", 2026, 3, 2, 0, 0, 0),
            art("earlier", 2026, 3, 1, 12),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_offset_timestamps_bucketed_in_utc(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        # 2026-03-01 18:00 at -08:00 is 2026-03-02 02:00 UTC, the same day as "utc".
        artifacts = [
            art("local", 2026, 3, 1, 18, tz=minus_eight),
            art("utc", 2026, 3, 2, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_weekly_bucket_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sun", 2026, 3, 1, 23),  # Sunday, ISO week 9
            art("mon", 2026, 3, 2, 0),  # Monday, ISO week 10
            art("sat", 2026, 2, 28, 12),  # Saturday, ISO week 9
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            art("jan31", 2026, 1, 31, 23, 59),
            art("feb1", 2026, 2, 1, 0, 0),
            art("jan15", 2026, 1, 15),
            art("dec", 2025, 12, 20),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])
        self.assertEqual(names(plan.prune), ["jan15", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 3, 31, 23, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:02d}", start - timedelta(hours=12 * i), 10) for i in range(70)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b00"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b01"], ("hourly",))
        self.assertEqual(plan.reasons["b02"], ("daily",))
        # 2026-03-29 23:00 is the Sunday ending the previous ISO week.
        self.assertEqual(plan.reasons["b04"], ("daily", "weekly"))
        self.assertNotIn("b05", plan.reasons)
        # Newest artifact of February 2026 is 2026-02-28 23:00 (b62).
        self.assertEqual(plan.reasons["b62"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 70)
        self.assertFalse(set(names(plan.keep)) & set(names(plan.prune)))

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"a{d}", 2026, 3, d) for d in range(1, 10)]
        policy = RetentionPolicy(daily=3)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward.to_dict(), backward.to_dict())


class SafetyTests(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{d}", 2026, 3, d) for d in range(1, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a5", "a4"])
        self.assertEqual(plan.reasons["a5"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"a5", "a4"}))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        plan = plan_retention([art("old", 2026, 1, 1), art("new", 2026, 1, 2)], RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [
            art("old-pinned", 2025, 1, 1, pinned=True),
            art("mid", 2025, 6, 1),
            art("new", 2026, 1, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(names(plan.prune), ["new", "mid"])

    def test_pinned_in_same_bucket_as_newer_artifact_is_kept(self) -> None:
        artifacts = [
            art("pinned", 2026, 3, 1, 8, pinned=True),
            art("newer", 2026, 3, 1, 20),
            art("other", 2026, 3, 1, 9),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "pinned"])
        self.assertEqual(names(plan.prune), ["other"])

    def test_no_protected_artifact_is_pruned(self) -> None:
        start = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i}", start - timedelta(hours=7 * i), 1, pinned=i % 9 == 0)
            for i in range(200)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=3))
        pruned = set(names(plan.prune))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(a.pinned for a in plan.prune))
        self.assertTrue({"b0", "b1", "b2"} <= plan.protected)

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        floor = art("f", 2026, 1, 2)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan((), (pinned,), {}, frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan((), (floor,), {}, frozenset({"f"})))


class ReclaimedBytesTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("new", 2026, 3, 3, size=1_000),
            art("mid", 2026, 3, 2, size=2_500),
            art("old", 2026, 3, 1, size=4_000),
            art("pin", 2026, 2, 1, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 6_500)
        self.assertEqual(plan.to_dict()["reclaimed_bytes"], 6_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"a{d}", 2026, 3, d, size=50) for d in range(1, 4)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
