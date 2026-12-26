import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_152 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 12), 10)

    def test_offset_timestamp_bucketed_in_utc(self) -> None:
        # 2026-01-01 00:30 at +02:00 is 2025-12-31 22:30 UTC, same day as "b".
        artifacts = [
            Artifact("a", _at(2026, 1, 1, 0, 30, tz=timezone(timedelta(hours=2))), 1),
            Artifact("b", _at(2025, 12, 31, 20, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["a"])
        self.assertEqual(_names(plan.prune), ["b"])
        self.assertEqual(plan.reasons["a"], ("daily",))

    def test_ordering_uses_utc_instant(self) -> None:
        artifacts = [
            Artifact("east", _at(2026, 3, 1, 12, 0, tz=timezone(timedelta(hours=5))), 1),
            Artifact("utc", _at(2026, 3, 1, 8, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), ["utc"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            Artifact("h11", _at(2026, 5, 4, 11, 0, 0), 1),
            Artifact("h10-late", _at(2026, 5, 4, 10, 59, 59), 1),
            Artifact("h10-early", _at(2026, 5, 4, 10, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h11", "h10-late"])
        self.assertEqual(_names(plan.prune), ["h10-early"])

    def test_day_boundary(self) -> None:
        artifacts = [
            Artifact("tue", _at(2026, 5, 5, 0, 0, 0), 1),
            Artifact("mon", _at(2026, 5, 4, 23, 59, 59), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["tue", "mon"])

    def test_iso_week_boundary(self) -> None:
        artifacts = [
            Artifact("monday", _at(2026, 5, 11, 0, 0), 1),
            Artifact("sunday", _at(2026, 5, 10, 23, 59), 1),
            Artifact("monday-before", _at(2026, 5, 4, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=3, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["monday", "sunday"])
        self.assertEqual(_names(plan.prune), ["monday-before"])

    def test_iso_week_spanning_new_year(self) -> None:
        # 2026-12-31 (Thursday) and 2027-01-03 (Sunday) share ISO week 2026-W53.
        artifacts = [
            Artifact("jan3", _at(2027, 1, 3, 12), 1),
            Artifact("dec31", _at(2026, 12, 31, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["jan3"])

    def test_month_boundary(self) -> None:
        artifacts = [
            Artifact("mar", _at(2026, 3, 1, 0, 0, 0), 1),
            Artifact("feb-end", _at(2026, 2, 28, 23, 59, 59), 1),
            Artifact("feb-start", _at(2026, 2, 1, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=12, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mar", "feb-end"])
        self.assertEqual(_names(plan.prune), ["feb-start"])


class TestTierCounts(unittest.TestCase):
    def setUp(self) -> None:
        start = _at(2026, 1, 1, 6)
        # Two builds per day, 06:00 and 18:00 UTC, for 60 days.
        self.artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=12 * i), 100) for i in range(120)
        ]

    def test_daily_count_keeps_newest_per_day(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["b119", "b117", "b115"])

    def test_tiers_combine(self) -> None:
        policy = RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(self.artifacts, policy)
        # Newest is 2026-03-01 18:00 (Sunday). Hourly: b119, b118. Daily: b119, b117.
        # Weekly: b119 and newest of week ending Sunday 2026-02-22 18:00 (b105).
        # Monthly: b119 and newest of February (b117).
        self.assertEqual(_names(plan.keep), ["b119", "b118", "b117", "b105"])
        self.assertEqual(plan.reasons["b119"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b117"], ("daily", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)

    def test_keep_and_prune_are_disjoint(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=7, weekly=4))
        self.assertFalse(set(_names(plan.keep)) & set(_names(plan.prune)))

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        dup = [Artifact("x", _at(2026, 1, 1), 1), Artifact("x", _at(2026, 1, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(dup, RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            Artifact("new", _at(2026, 6, 3), 10),
            Artifact("mid", _at(2026, 6, 2), 20),
            Artifact("old-pinned", _at(2026, 6, 1), 40, pinned=True),
            Artifact("oldest", _at(2026, 5, 31), 80),
        ]

    def test_zero_counts_keep_latest_floor_and_pinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["new", "mid", "old-pinned"])
        self.assertEqual(_names(plan.prune), ["oldest"])
        self.assertEqual(plan.protected, frozenset({"new", "mid", "old-pinned"}))

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertIn("new", _names(plan.keep))
        self.assertEqual(plan.reasons["new"], ("latest",))

    def test_pinned_kept_with_no_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            Artifact("late", _at(2026, 6, 1, 20), 1),
            Artifact("early-pinned", _at(2026, 6, 1, 8), 1, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["late", "early-pinned"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = self.artifacts[2]
        tampered = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        newest = self.artifacts[0]
        tampered = RetentionPlan(
            keep=(), prune=(newest,), reasons={}, protected=frozenset({"new"})
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 6, 4), 1_000),
            Artifact("b", _at(2026, 6, 3), 2_000),
            Artifact("c", _at(2026, 6, 2), 4_000, pinned=True),
            Artifact("d", _at(2026, 6, 1), 8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["b", "d"])
        self.assertEqual(plan.reclaimed_bytes, 10_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [Artifact("a", _at(2026, 6, 1), 500), Artifact("b", _at(2026, 6, 2), 700)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", _at(2026, 6, 1), -1)


if __name__ == "__main__":
    unittest.main()
