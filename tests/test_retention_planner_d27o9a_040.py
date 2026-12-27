import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_040 import (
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
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestBucketing(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 3, 2, 10, 5)),
            art("h10b", at(2026, 3, 2, 10, 50)),
            art("h11", at(2026, 3, 2, 11, 0)),
            art("h09", at(2026, 3, 2, 9, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a", "h09"})

    def test_day_boundary_splits_buckets(self) -> None:
        artifacts = [
            art("before", at(2026, 3, 1, 23, 59, 59)),
            art("after", at(2026, 3, 2, 0, 0, 0)),
            art("older", at(2026, 3, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after", "before"})
        self.assertEqual(plan.reasons["before"], ("daily",))

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        # 2026-03-01 is a Sunday, 2026-03-02 a Monday.
        artifacts = [
            art("sun", at(2026, 3, 1, 23, 0)),
            art("mon", at(2026, 3, 2, 1, 0)),
            art("sat", at(2026, 2, 28, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan31", at(2026, 1, 31, 23, 59)),
            art("feb01", at(2026, 2, 1, 0, 0)),
            art("jan15", at(2026, 1, 15)),
            art("dec", at(2025, 12, 20)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb01", "jan31"})

    def test_periods_combine_and_record_reasons(self) -> None:
        start = at(2026, 3, 31, 12)
        artifacts = [art(f"d{i}", start - timedelta(days=i)) for i in range(40)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # Daily: d0..d2. Weekly: d0 (week of Mar 30) and d1 (Mar 29, previous ISO week).
        # Monthly: d0 (March) and d31 (Feb 28).
        self.assertEqual(names(plan.keep), {"d0", "d1", "d2", "d31"})
        self.assertEqual(plan.reasons["d0"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d31"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 on Jan 1 is 23:30 UTC on Dec 31.
        local = art("local", at(2026, 1, 1, 1, 30, tz=plus_two))
        utc_same_day = art("utc", at(2025, 12, 31, 22, 0))
        plan = plan_retention([local, utc_same_day], RetentionPolicy(daily=5, monthly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_ordering_uses_absolute_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        later = art("later", at(2026, 5, 1, 8, 0, tz=minus_five))  # 13:00 UTC
        earlier = art("earlier", at(2026, 5, 1, 12, 0))
        plan = plan_retention([earlier, later], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"later"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 1, 1), 1)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2026, 6, 1)
        self.artifacts = [
            art(f"b{i}", start - timedelta(hours=i), size=10 * (i + 1), pinned=(i == 7))
            for i in range(10)
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b0", "b1", "b7"})
        self.assertEqual(plan.protected, frozenset({"b0", "b1", "b7"}))
        self.assertEqual(plan.reasons["b7"], ("pinned",))
        self.assertEqual(plan.reasons["b0"], ("latest",))

    def test_pinned_survives_even_without_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b7"})

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("new", at(2026, 6, 1, 10, 30)),
            art("old-pinned", at(2026, 6, 1, 10, 5), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"new", "old-pinned"})
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        for keep_latest in range(0, 12):
            plan = plan_retention(self.artifacts, RetentionPolicy(hourly=1, keep_latest=keep_latest))
            pruned = names(plan.prune)
            self.assertFalse(pruned & plan.protected)
            self.assertNotIn("b7", pruned)

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("p", at(2026, 1, 1), pinned=True)
        floor = art("f", at(2026, 1, 2))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))

    def test_negative_counts_and_duplicates_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        dup = [art("x", at(2026, 1, 1)), art("x", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(dup, RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("a", at(2026, 2, 1, 3), size=1_000),
            art("b", at(2026, 2, 1, 2), size=2_500),
            art("c", at(2026, 2, 1, 1), size=4_000, pinned=True),
            art("d", at(2026, 2, 1, 0), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"b", "d"})
        self.assertEqual(plan.reclaimed_bytes, 10_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 2, 1, i), size=50) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
