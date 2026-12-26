import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_164 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", at(2026, 1, 1), -1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("a", at(2026, 1, 1), 1), Artifact("a", at(2026, 1, 2), 1)]
        with self.assertRaises(RetentionError):
            plan_retention(artifacts, RetentionPolicy())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestTimezones(unittest.TestCase):
    def test_offsets_normalized_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            Artifact("dec31-early", at(2025, 12, 31, 22, 0), 1),
            # 00:30 at +02:00 is 22:30 UTC on Dec 31, not Jan 1.
            Artifact("dec31-late", at(2026, 1, 1, 0, 30, tz=plus_two), 1),
            Artifact("jan01", at(2026, 1, 1, 0, 10), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan01", "dec31-late"])
        self.assertEqual(names(plan.prune), ["dec31-early"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            Artifact("utc-noon", at(2026, 3, 1, 12, 0), 1),
            # 08:00 at -05:00 is 13:00 UTC, so this one is the newest.
            Artifact("ny-morning", at(2026, 3, 1, 8, 0, tz=minus_five), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["ny-morning"])


class TestBucketBoundaries(unittest.TestCase):
    def keep_names(self, artifacts: list[Artifact], **counts: int) -> list[str]:
        policy = RetentionPolicy(keep_latest=0, **counts)
        return names(plan_retention(artifacts, policy).keep)

    def test_hourly_boundary(self) -> None:
        artifacts = [
            Artifact("10:00", at(2026, 5, 4, 10, 0, 0), 1),
            Artifact("10:59", at(2026, 5, 4, 10, 59, 59), 1),
            Artifact("11:00", at(2026, 5, 4, 11, 0, 0), 1),
        ]
        self.assertEqual(self.keep_names(artifacts, hourly=2), ["11:00", "10:59"])

    def test_daily_boundary(self) -> None:
        artifacts = [
            Artifact("d1-early", at(2026, 5, 4, 0, 0, 0), 1),
            Artifact("d1-late", at(2026, 5, 4, 23, 59, 59), 1),
            Artifact("d2", at(2026, 5, 5, 0, 0, 0), 1),
        ]
        self.assertEqual(self.keep_names(artifacts, daily=5), ["d2", "d1-late"])

    def test_weekly_boundary_is_monday(self) -> None:
        artifacts = [
            Artifact("mon", at(2026, 5, 4, 0, 0), 1),  # Monday, ISO week 19
            Artifact("sun", at(2026, 5, 10, 23, 59), 1),  # Sunday, ISO week 19
            Artifact("next-mon", at(2026, 5, 11, 0, 0), 1),  # Monday, ISO week 20
        ]
        self.assertEqual(self.keep_names(artifacts, weekly=5), ["next-mon", "sun"])

    def test_weekly_iso_year_boundary(self) -> None:
        artifacts = [
            Artifact("2026-01-01", at(2026, 1, 1), 1),  # ISO 2026-W01
            Artifact("2025-12-29", at(2025, 12, 29), 1),  # also ISO 2026-W01
            Artifact("2025-12-28", at(2025, 12, 28), 1),  # ISO 2025-W52
        ]
        self.assertEqual(self.keep_names(artifacts, weekly=5), ["2026-01-01", "2025-12-28"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            Artifact("jan-1", at(2026, 1, 1, 0, 0, 0), 1),
            Artifact("jan-31", at(2026, 1, 31, 23, 59, 59), 1),
            Artifact("feb-1", at(2026, 2, 1, 0, 0, 0), 1),
        ]
        self.assertEqual(self.keep_names(artifacts, monthly=5), ["feb-1", "jan-31"])

    def test_count_limits_number_of_buckets(self) -> None:
        artifacts = [Artifact(f"day{d}", at(2026, 5, d, 12), 1) for d in range(1, 6)]
        self.assertEqual(self.keep_names(artifacts, daily=3), ["day5", "day4", "day3"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        artifacts = [
            Artifact("now", at(2026, 3, 10, 12), 1),
            Artifact("hour-ago", at(2026, 3, 10, 11), 1),
            Artifact("yesterday", at(2026, 3, 9, 12), 1),
            Artifact("last-month", at(2026, 2, 15, 12), 1),
            Artifact("old", at(2026, 1, 15, 12), 1),
        ]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), ["now", "hour-ago", "yesterday", "last-month"])
        self.assertEqual(names(plan.prune), ["old"])
        self.assertEqual(plan.reasons["now"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["hour-ago"], ("hourly",))
        self.assertEqual(plan.reasons["yesterday"], ("daily",))
        self.assertEqual(plan.reasons["last-month"], ("monthly",))


class TestSafetyFloor(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            Artifact(f"build{i}", at(2026, 4, 1) + timedelta(hours=i), 10) for i in range(5)
        ]

    def test_latest_n_kept_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["build4", "build3"])
        self.assertEqual(plan.protected, frozenset({"build4", "build3"}))
        self.assertEqual(plan.reasons["build4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["build4"])

    def test_keep_latest_larger_than_input_keeps_all(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=50))
        self.assertEqual(plan.prune, ())


class TestPinnedOverrides(unittest.TestCase):
    def test_pinned_kept_with_zero_counts_and_no_floor(self) -> None:
        artifacts = [
            Artifact("old-pinned", at(2020, 1, 1), 5, pinned=True),
            Artifact("new", at(2026, 1, 1), 5),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(names(plan.prune), ["new"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            Artifact("same-day-older", at(2026, 6, 1, 8), 5, pinned=True),
            Artifact("same-day-newer", at(2026, 6, 1, 20), 5),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["same-day-newer", "same-day-older"])
        self.assertIn("same-day-older", plan.protected)

    def test_pinned_and_latest_reasons_accumulate(self) -> None:
        artifacts = [Artifact("only", at(2026, 6, 1), 5, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1))
        self.assertEqual(plan.reasons["only"], ("pinned", "latest", "daily"))

    def test_no_pinned_or_protected_ever_pruned(self) -> None:
        artifacts = [
            Artifact(f"a{i}", at(2026, 1, 1) + timedelta(hours=7 * i), 1, pinned=i % 4 == 0)
            for i in range(200)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=3, daily=2, keep_latest=5),
            RetentionPolicy(weekly=4, monthly=3, keep_latest=1),
        ):
            plan = plan_retention(artifacts, policy)
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestVerifyPlan(unittest.TestCase):
    def test_rejects_plan_pruning_pinned(self) -> None:
        pinned = Artifact("p", at(2026, 1, 1), 1, pinned=True)
        plan = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_rejects_plan_pruning_protected(self) -> None:
        artifact = Artifact("x", at(2026, 1, 1), 1)
        plan = RetentionPlan(keep=(), prune=(artifact,), reasons={}, protected=frozenset({"x"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep-latest", at(2026, 2, 3), 1_000),
            Artifact("pinned", at(2026, 2, 1), 2_000, pinned=True),
            Artifact("drop-1", at(2026, 2, 2), 300),
            Artifact("drop-2", at(2026, 1, 30), 45),
            Artifact("drop-empty", at(2026, 1, 29), 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop-1", "drop-2", "drop-empty"])
        self.assertEqual(plan.reclaimed_bytes, 345)
        self.assertEqual(plan.retained_bytes, 3_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [Artifact(f"b{d}", at(2026, 2, d), 100) for d in range(1, 4)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=7))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 300)


if __name__ == "__main__":
    unittest.main()
