import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_064 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2024, 1, 1, 12, 0), 1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", BASE, -1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(hours=1))], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30+02:00 on Jan 1 is 23:30 UTC on Dec 31, same UTC day as "dec31".
        artifacts = [
            art("jan1-local", datetime(2024, 1, 1, 1, 30, tzinfo=plus_two)),
            art("dec31", datetime(2023, 12, 31, 10, 0, tzinfo=UTC)),
            art("dec30", datetime(2023, 12, 30, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1-local", "dec30"])
        self.assertEqual(names(plan.prune), ["dec31"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        later = art("later", datetime(2024, 1, 1, 8, 0, tzinfo=minus_five))  # 13:00 UTC
        earlier = art("earlier", datetime(2024, 1, 1, 12, 0, tzinfo=UTC))
        plan = plan_retention([earlier, later], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["later"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h13-00", datetime(2024, 1, 1, 13, 0, tzinfo=UTC)),
            art("h12-59", datetime(2024, 1, 1, 12, 59, 59, tzinfo=UTC)),
            art("h12-00", datetime(2024, 1, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h13-00", "h12-59"])
        self.assertEqual(names(plan.prune), ["h12-00"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d2-00", datetime(2024, 1, 2, 0, 0, tzinfo=UTC)),
            art("d1-2359", datetime(2024, 1, 1, 23, 59, tzinfo=UTC)),
            art("d1-0100", datetime(2024, 1, 1, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2-00", "d1-2359"])

    def test_weekly_boundary_monday_start(self) -> None:
        artifacts = [
            art("mon", datetime(2024, 1, 8, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2024, 1, 7, 23, 0, tzinfo=UTC)),
            art("tue-prev", datetime(2024, 1, 2, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["tue-prev"])

    def test_weekly_uses_iso_year_across_new_year(self) -> None:
        # Dec 31 2024 (Tue) and Jan 2 2025 (Thu) share ISO week 2025-W01.
        artifacts = [
            art("jan2", datetime(2025, 1, 2, tzinfo=UTC)),
            art("dec31", datetime(2024, 12, 31, tzinfo=UTC)),
            art("dec29", datetime(2024, 12, 29, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan2", "dec29"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb1", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("jan1", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
            art("dec15", datetime(2023, 12, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])
        self.assertEqual(names(plan.prune), ["jan1", "dec15"])

    def test_combined_gfs_policy(self) -> None:
        artifacts = [art(f"b{i:03d}", BASE - timedelta(hours=6 * i)) for i in range(200)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b000"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b001"], ("hourly",))
        # b002 is 00:00 on BASE's day; the next distinct UTC days start at b003 and b007.
        self.assertNotIn("b002", plan.reasons)
        self.assertEqual(plan.reasons["b003"], ("daily",))
        self.assertEqual(plan.reasons["b007"], ("daily",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertTrue(plan.prune)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"b{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b0", "b1"])
        self.assertEqual(plan.protected, frozenset({"b0", "b1"}))

    def test_pinned_kept_even_with_zero_counts_and_floor(self) -> None:
        artifacts = [
            art("new", BASE),
            art("old-pinned", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=401)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(names(plan.prune), ["new", "old"])

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("d1-late", datetime(2024, 1, 1, 20, tzinfo=UTC)),
            art("d1-early", datetime(2024, 1, 1, 8, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d1-late", "d1-early"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", BASE, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RuntimeError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", BASE)
        bad = RetentionPlan(keep=(), prune=(latest,), reasons={}, protected=frozenset({"latest"}))
        with self.assertRaises(RuntimeError):
            verify_plan(bad)

    def test_no_protected_artifact_ever_pruned(self) -> None:
        artifacts = [
            art(f"b{i}", BASE - timedelta(hours=5 * i), pinned=(i % 7 == 0)) for i in range(100)
        ]
        for keep_latest in (0, 1, 3):
            plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=keep_latest))
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(artifact.pinned for artifact in plan.prune))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("a", BASE, size=10),
            art("b", BASE - timedelta(days=1), size=200),
            art("c", BASE - timedelta(days=2), size=3_000, pinned=True),
            art("d", BASE - timedelta(days=3), size=40_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["b", "d"])
        self.assertEqual(plan.reclaimed_bytes, 40_200)
        self.assertEqual(plan.retained_bytes, 3_010)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"b{i}", BASE - timedelta(days=i), size=7) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 21)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
