import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_185 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(items: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in items}


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", utc(2026, 1, 1, 10, 0)),
            art("b", utc(2026, 1, 1, 10, 59, 59)),
            art("c", utc(2026, 1, 1, 11, 0)),
            art("d", utc(2026, 1, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "b"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_daily_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("late", utc(2026, 1, 1, 23, 59, 59)),
            art("early", utc(2026, 1, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "early"})

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday.
        artifacts = [
            art("sun", utc(2026, 1, 4, 12)),
            art("sat", utc(2026, 1, 3, 12)),
            art("mon", utc(2026, 1, 5, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", utc(2026, 1, 31, 23, 59)),
            art("jan01", utc(2026, 1, 1)),
            art("feb01", utc(2026, 2, 1)),
            art("dec", utc(2025, 12, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb01", "jan31"})

    def test_combined_policy_reasons(self) -> None:
        start = utc(2026, 3, 1)
        artifacts = [art(f"h{i}", start + timedelta(hours=6 * i)) for i in range(20)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, daily=3, keep_latest=0))
        newest = "h19"
        self.assertIn("hourly", plan.reasons[newest])
        self.assertIn("daily", plan.reasons[newest])
        self.assertEqual(len(plan.keep), 3)
        self.assertEqual(len(plan.keep) + len(plan.prune), 20)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-01-02 01:00 at +02:00 is 2026-01-01 23:00 UTC.
        artifacts = [
            art("offset", datetime(2026, 1, 2, 1, 0, tzinfo=plus_two)),
            art("utc", utc(2026, 1, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"offset"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", utc(2026, 1, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_pinned_survives_zero_counts(self) -> None:
        artifacts = [
            art("old", utc(2020, 1, 1), pinned=True),
            art("new", utc(2026, 1, 1)),
            art("mid", utc(2024, 1, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("newer", utc(2026, 1, 1, 10, 30)),
            art("pinned", utc(2026, 1, 1, 10, 5), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newer", "pinned"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        pinned = art("p", utc(2026, 1, 1), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(ValueError):
            verify_plan(bad)
        floor = art("f", utc(2026, 1, 1))
        bad = RetentionPlan(keep=(), prune=(floor,), reasons={}, protected=frozenset({"f"}))
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("a", utc(2026, 1, 1), size=-1)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention(
                [art("a", utc(2026, 1, 1)), art("a", utc(2026, 1, 2))], RetentionPolicy()
            )


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", utc(2026, 1, 3), size=1_000),
            art("pin", utc(2026, 1, 1), size=5_000, pinned=True),
            art("drop1", utc(2026, 1, 2), size=300),
            art("drop2", utc(2025, 12, 31), size=700),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art(f"a{i}", utc(2026, 1, 1 + i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
