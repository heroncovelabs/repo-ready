import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_091 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_offsets_normalised_to_utc_before_bucketing(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        minus_five = timezone(timedelta(hours=-5))
        late = art("late", 2026, 3, 1, 23, 30, tz=minus_five)
        early = art("early", 2026, 3, 2, 1, 0)
        plan = plan_retention([late, early], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_offset_timestamp_shares_utc_hour_bucket(self) -> None:
        # 12:10 at UTC+02:00 is 10:10 UTC, the same hour as 10:50 UTC.
        plus_two = timezone(timedelta(hours=2))
        a = art("a", 2026, 3, 1, 12, 10, tz=plus_two)
        b = art("b", 2026, 3, 1, 10, 50)
        plan = plan_retention([a, b], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b"})


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", 2026, 5, 1, 10, 0),
            art("h10b", 2026, 5, 1, 10, 59, 59),
            art("h11", 2026, 5, 1, 11, 0),
            art("h09", 2026, 5, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a", "h09"})

    def test_day_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("before", 2026, 5, 1, 23, 59, 59),
            art("after", 2026, 5, 2, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        # 2026-05-03 is a Sunday, 2026-05-04 a Monday.
        artifacts = [
            art("sat", 2026, 5, 2, 12),
            art("sun", 2026, 5, 3, 23, 59),
            art("mon", 2026, 5, 4, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_iso_week_spans_year_end(self) -> None:
        # 2025-12-29 (Mon) through 2026-01-04 (Sun) is ISO week 2026-W01.
        artifacts = [art("dec", 2025, 12, 30), art("jan", 2026, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", 2026, 1, 31, 23, 59),
            art("feb-start", 2026, 2, 1, 0, 0),
            art("feb-mid", 2026, 2, 15),
            art("dec", 2025, 12, 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-mid", "jan-end"})
        self.assertEqual(names(plan.prune), {"feb-start", "dec"})

    def test_combined_policy_records_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(240)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=4, daily=7, weekly=4, monthly=3))
        newest = artifacts[-1].name
        self.assertIn("latest", plan.reasons[newest])
        self.assertIn("hourly", plan.reasons[newest])
        self.assertIn("monthly", plan.reasons[newest])
        months = {a.created_at.month for a in plan.keep if "monthly" in plan.reasons[a.name]}
        self.assertEqual(len(months), 3)
        self.assertEqual(len(plan.keep) + len(plan.prune), 240)
        self.assertEqual(names(plan.keep) & names(plan.prune), set())


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{d}", 2026, 6, d) for d in range(1, 6)]
        policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, keep_latest=2)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), {"a5", "a4"})
        self.assertEqual(plan.reasons["a5"], ("latest",))

    def test_pinned_kept_with_zero_counts_and_zero_floor(self) -> None:
        artifacts = [art("old", 2020, 1, 1, pinned=True), art("new", 2026, 1, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("same-hour-old", 2026, 5, 1, 10, 0, pinned=True),
            art("same-hour-new", 2026, 5, 1, 10, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"same-hour-old", "same-hour-new"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", 2020, 1, 1, pinned=True)
        newest = art("n", 2026, 1, 1)
        bad = RetentionPlan(keep=(newest,), prune=(pinned,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [pinned, newest], RetentionPolicy())

    def test_verify_plan_rejects_pruned_latest(self) -> None:
        older = art("o", 2020, 1, 1)
        newest = art("n", 2026, 1, 1)
        bad = RetentionPlan(keep=(older,), prune=(newest,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [older, newest], RetentionPolicy(keep_latest=1))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2025, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"x{i}", start + timedelta(hours=13 * i), i, pinned=i % 17 == 0) for i in range(500)
        ]
        for keep_latest in (0, 1, 5):
            plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=keep_latest))
            pruned = names(plan.prune)
            self.assertFalse(any(a.pinned for a in plan.prune))
            latest = sorted(artifacts, key=lambda a: a.created_at, reverse=True)[:keep_latest]
            self.assertEqual(names(tuple(latest)) & pruned, set())

    def test_invalid_policy_and_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=True)
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


class TestBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 1, 3, size=1_000),
            art("drop1", 2026, 1, 2, size=250),
            art("drop2", 2026, 1, 1, size=4_096),
            art("pin", 2025, 1, 1, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 4_346)
        self.assertEqual(plan.retained_bytes, 10_999)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", 2026, 1, 1, size=7), art("b", 2026, 1, 2, size=9)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 16)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
