import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_164 import (
    REASON_LATEST,
    REASON_PINNED,
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1, 12), 10)

    def test_timestamps_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifact = Artifact("a", _at(2026, 1, 2, 1, 30, tz=plus_two), 10)
        self.assertEqual(artifact.created_at, _at(2026, 1, 1, 23, 30))
        self.assertEqual(artifact.created_at.tzinfo, UTC)

    def test_offsets_bucket_by_utc_day(self) -> None:
        # 01:30 at +02:00 is still 2026-01-01 in UTC, same day as "utc".
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            Artifact("utc", _at(2026, 1, 1, 22), 1),
            Artifact("offset", _at(2026, 1, 2, 1, 30, tz=plus_two), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["offset"])
        self.assertEqual(_names(plan.prune), ["utc"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 3, 1, 9, 59, 59), 1),
            Artifact("b", _at(2026, 3, 1, 10, 0, 0), 1),
            Artifact("c", _at(2026, 3, 1, 10, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["c", "a"])
        self.assertEqual(_names(plan.prune), ["b"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after", _at(2026, 3, 2, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-03-08 is a Sunday, 2026-03-09 a Monday.
        artifacts = [
            Artifact("mon", _at(2026, 3, 2, 8), 1),
            Artifact("sun", _at(2026, 3, 8, 23), 1),
            Artifact("next_mon", _at(2026, 3, 9, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["next_mon", "sun"])
        self.assertEqual(_names(plan.prune), ["mon"])

    def test_iso_week_spans_year_end(self) -> None:
        # 2025-12-29 (Mon) and 2026-01-01 (Thu) share ISO week 2026-W01.
        artifacts = [
            Artifact("dec", _at(2025, 12, 29, 12), 1),
            Artifact("jan", _at(2026, 1, 1, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["jan"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            Artifact("jan_end", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb_start", _at(2026, 2, 1, 0, 0), 1),
            Artifact("feb_mid", _at(2026, 2, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["feb_mid", "jan_end"])

    def test_count_limits_number_of_buckets(self) -> None:
        artifacts = [
            Artifact(f"d{day}", _at(2026, 4, day, 12), 1) for day in range(1, 8)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["d7", "d6", "d5"])
        self.assertEqual(len(plan.prune), 4)

    def test_rules_combine_and_record_reasons(self) -> None:
        start = _at(2026, 1, 1)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 1)
            for i in range(4 * 90)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        newest = plan.keep[0]
        self.assertEqual(
            plan.reasons[newest.name],
            (REASON_LATEST, "hourly", "daily", "weekly", "monthly"),
        )
        monthly = [a for a in plan.keep if "monthly" in plan.reasons[a.name]]
        self.assertEqual([a.created_at.month for a in monthly], [3, 2, 1])
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 5, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons["a4"], (REASON_LATEST,))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 5, 1, i), 1) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), ["a2"])

    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            Artifact("old_pinned", _at(2020, 1, 1), 100, pinned=True),
            Artifact("mid", _at(2025, 1, 1), 100),
            Artifact("new", _at(2026, 1, 1), 100),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["old_pinned"])
        self.assertEqual(plan.reasons["old_pinned"], (REASON_PINNED,))
        self.assertEqual(plan.protected_names, frozenset({"old_pinned"}))

    def test_pinned_overrides_bucket_rules(self) -> None:
        # Both share one day; the daily rule keeps only the newer one.
        artifacts = [
            Artifact("morning", _at(2026, 6, 1, 8), 1, pinned=True),
            Artifact("evening", _at(2026, 6, 1, 20), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["evening", "morning"])
        self.assertEqual(plan.prune, ())

    def test_verify_rejects_pruned_pinned(self) -> None:
        pinned = Artifact("p", _at(2026, 1, 1), 1, pinned=True)
        newest = Artifact("n", _at(2026, 2, 1), 1)
        bad = RetentionPlan(keep=(newest,), prune=(pinned,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan([pinned, newest], bad, RetentionPolicy(keep_latest=1))

    def test_verify_rejects_pruned_latest(self) -> None:
        old = Artifact("old", _at(2026, 1, 1), 1)
        newest = Artifact("new", _at(2026, 2, 1), 1)
        bad = RetentionPlan(keep=(old,), prune=(newest,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan([old, newest], bad, RetentionPolicy(keep_latest=1))

    def test_verify_rejects_unclassified_artifact(self) -> None:
        a = Artifact("a", _at(2026, 1, 1), 1)
        b = Artifact("b", _at(2026, 1, 2), 1)
        bad = RetentionPlan(keep=(b,), prune=())
        with self.assertRaises(RetentionSafetyError):
            verify_plan([a, b], bad, RetentionPolicy())

    def test_never_prunes_protected_across_many_policies(self) -> None:
        start = _at(2026, 1, 1)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=7 * i), i, pinned=i % 17 == 0)
            for i in range(200)
        ]
        for counts in [(0, 0, 0, 0), (1, 1, 1, 1), (24, 7, 4, 12), (3, 0, 2, 0)]:
            for floor in (0, 1, 5):
                hourly, daily, weekly, monthly = counts
                policy = RetentionPolicy(hourly, daily, weekly, monthly, floor)
                plan = plan_retention(artifacts, policy)
                pruned = {a.name for a in plan.prune}
                self.assertFalse(any(a.pinned for a in plan.prune))
                self.assertTrue(plan.protected_names.isdisjoint(pruned))
                self.assertEqual(len(plan.protected_names), 12 + floor)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 7, 1, 1), 1_000),
            Artifact("b", _at(2026, 7, 1, 2), 2_500, pinned=True),
            Artifact("c", _at(2026, 7, 1, 3), 4_000),
            Artifact("d", _at(2026, 7, 1, 4), 8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 7, i + 1), 10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", _at(2026, 1, 1), -1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 1, 1), 1),
            Artifact("a", _at(2026, 1, 2), 1),
        ]
        with self.assertRaises(RetentionError):
            plan_retention(artifacts, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
