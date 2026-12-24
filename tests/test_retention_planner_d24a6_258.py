import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_258 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact(name="a", created_at=datetime(2026, 1, 1), size_bytes=1)

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 23:30 at UTC-5 on Jan 1 is 04:30 UTC on Jan 2: same UTC day as b.
        minus5 = timezone(timedelta(hours=-5))
        artifacts = [
            art("a", at(2026, 1, 1, 23, 30, tz=minus5)),
            art("b", at(2026, 1, 2, 1, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_ordering_uses_absolute_time(self) -> None:
        plus9 = timezone(timedelta(hours=9))
        artifacts = [
            art("tokyo", at(2026, 3, 1, 10, 0, tz=plus9)),  # 01:00 UTC
            art("utc", at(2026, 3, 1, 2, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"utc"})


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 5, 1, 10, 0)),
            art("h10b", at(2026, 5, 1, 10, 59, 59)),
            art("h11", at(2026, 5, 1, 11, 0)),
            art("h09", at(2026, 5, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a", "h09"})

    def test_daily_midnight_boundary(self) -> None:
        artifacts = [
            art("before", at(2026, 5, 1, 23, 59, 59)),
            art("after", at(2026, 5, 2, 0, 0, 0)),
            art("earlier", at(2026, 5, 1, 8, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})
        self.assertEqual(plan.reasons["before"], ("daily",))

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday (new ISO week).
        artifacts = [
            art("sun", at(2026, 1, 4, 12, 0)),
            art("sat", at(2026, 1, 3, 12, 0)),
            art("mon", at(2026, 1, 5, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_weekly_spans_year_boundary(self) -> None:
        # 2024-12-30 and 2025-01-01 share ISO week 2025-W01.
        artifacts = [
            art("dec30", at(2024, 12, 30, 9, 0)),
            art("jan01", at(2025, 1, 1, 9, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan01"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", at(2026, 1, 31, 23, 59)),
            art("feb01", at(2026, 2, 1, 0, 0)),
            art("jan15", at(2026, 1, 15, 0, 0)),
            art("dec", at(2025, 12, 20, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb01", "jan31"})
        self.assertEqual(names(plan.prune), {"jan15", "dec"})

    def test_tiers_combine(self) -> None:
        start = at(2026, 6, 30, 23, 0)
        artifacts = [art(f"b{i:03d}", start - timedelta(hours=6 * i)) for i in range(200)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        kept = names(plan.keep)
        self.assertTrue({"b000", "b001", "b002"} <= kept)  # hourly
        self.assertIn("b004", kept)  # newest of June 29 (daily)
        self.assertIn("b120", kept)  # newest of May (monthly): May 31 23:00
        self.assertEqual(plan.reasons["b000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertFalse(kept & names(plan.prune))

    def test_counts_beyond_available_buckets(self) -> None:
        artifacts = [art("only", at(2026, 1, 1))]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=10, keep_latest=0))
        self.assertEqual(names(plan.keep), {"only"})

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", at(2026, 1, 1)), art("x", at(2026, 1, 2))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [art(f"b{i}", at(2026, 4, 1) - timedelta(days=i)) for i in range(6)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b0", "b1"})
        self.assertEqual(plan.protected, frozenset({"b0", "b1"}))
        self.assertEqual(plan.reasons["b1"], ("latest",))

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b0"})

    def test_pinned_survives_zero_counts(self) -> None:
        self.artifacts[4] = replace(self.artifacts[4], pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b4"})
        self.assertEqual(plan.reasons["b4"], ("pinned",))
        self.assertIn("b4", plan.protected)

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("new", at(2026, 4, 1, 12, 0)),
            art("old-pinned", at(2026, 4, 1, 8, 0), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"new", "old-pinned"})
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_ever_pruned(self) -> None:
        artifacts = [
            art(f"b{i}", at(2026, 4, 1) - timedelta(hours=7 * i), pinned=i % 5 == 0)
            for i in range(100)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, keep_latest=3),
        ):
            plan = plan_retention(artifacts, policy)
            self.assertFalse(any(artifact.pinned for artifact in plan.prune))
            self.assertFalse(plan.protected & names(plan.prune))

    def test_verify_plan_rejects_protected_deletion(self) -> None:
        pinned = art("p", at(2026, 1, 1), pinned=True)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        floor = art("f", at(2026, 1, 1))
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 2, 3), size=1_000),
            art("drop1", at(2026, 2, 2), size=250),
            art("drop2", at(2026, 2, 1), size=4_096),
            art("pin", at(2026, 1, 1), size=7_777, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 250 + 4_096)
        self.assertEqual(plan.retained_bytes, 1_000 + 7_777)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", at(2026, 2, 1), size=10), art("b", at(2026, 2, 2), size=20)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=1))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", at(2026, 1, 1), size=-1)


if __name__ == "__main__":
    unittest.main()
