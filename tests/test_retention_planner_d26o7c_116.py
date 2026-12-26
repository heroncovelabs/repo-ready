import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_116 import (
    Artifact,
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
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 12), 1)

    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-01-02 01:30 at +02:00 is 2026-01-01 23:30 UTC: same UTC day as "a".
        artifacts = [
            Artifact("a", _at(2026, 1, 1, 10), 1),
            Artifact("b", _at(2026, 1, 2, 1, 30, tz=plus_two), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["b"])
        self.assertEqual(_names(plan.prune), ["a"])

    def test_results_ordered_newest_first(self) -> None:
        artifacts = [Artifact(f"h{h}", _at(2026, 1, 1, h), 1) for h in (3, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h3", "h2", "h1"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("10:05", _at(2026, 1, 1, 10, 5), 1),
            Artifact("10:59", _at(2026, 1, 1, 10, 59, 59), 1),
            Artifact("11:00", _at(2026, 1, 1, 11, 0), 1),
            Artifact("09:30", _at(2026, 1, 1, 9, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["11:00", "10:59"])
        self.assertEqual(_names(plan.prune), ["10:05", "09:30"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after", _at(2026, 3, 2, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday; 2026-01-05 is the Monday starting the next ISO week.
        artifacts = [
            Artifact("sun", _at(2026, 1, 4, 23), 1),
            Artifact("sat", _at(2026, 1, 3, 12), 1),
            Artifact("mon", _at(2026, 1, 5, 1), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["sat"])

    def test_weekly_spans_year_boundary(self) -> None:
        # 2024-12-30 and 2025-01-01 both fall in ISO week 2025-W01.
        artifacts = [
            Artifact("dec30", _at(2024, 12, 30, 8), 1),
            Artifact("jan01", _at(2025, 1, 1, 8), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["jan01"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            Artifact("jan31", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb01", _at(2026, 2, 1, 0, 0), 1),
            Artifact("jan15", _at(2026, 1, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["feb01", "jan31"])

    def test_counts_combine_with_reasons(self) -> None:
        start = _at(2026, 1, 1)
        artifacts = [Artifact(f"d{i}", start + timedelta(days=i), 1) for i in range(40)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["d39", "d38", "d37", "d30"])
        self.assertEqual(plan.reasons["d39"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["d30"], ("monthly",))

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 1, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 1, 1, i), 1) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), ["a2"])

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [
            Artifact("old-release", _at(2020, 6, 1), 10, pinned=True),
            Artifact("new", _at(2026, 1, 1), 10),
            Artifact("mid", _at(2025, 1, 1), 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["old-release"])
        self.assertEqual(plan.reasons["old-release"], ("pinned",))
        self.assertNotIn("old-release", _names(plan.prune))

    def test_pinned_outside_bucket_window_is_kept(self) -> None:
        artifacts = [Artifact(f"h{h}", _at(2026, 1, 1, h), 1, pinned=(h == 0)) for h in range(6)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h5", "h4", "h0"])

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = Artifact("p", _at(2026, 1, 1), 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = Artifact("l", _at(2026, 1, 1), 1)
        plan = RetentionPlan(keep=(), prune=(latest,), reasons={"l": ("latest",)})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = _at(2025, 1, 1)
        artifacts = [
            Artifact(f"a{i}", start + timedelta(hours=7 * i), 1, pinned=(i % 11 == 0))
            for i in range(300)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=5),
            RetentionPolicy(hourly=3, daily=2, weekly=2, monthly=1, keep_latest=0),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(_names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("x", _at(2026, 1, 1), 1), Artifact("x", _at(2026, 1, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep", _at(2026, 1, 3), 100),
            Artifact("pin", _at(2026, 1, 1), 5000, pinned=True),
            Artifact("drop1", _at(2026, 1, 2), 250),
            Artifact("drop2", _at(2025, 12, 1), 750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.retained_bytes, 5100)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [Artifact("only", _at(2026, 1, 1), 42)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("bad", _at(2026, 1, 1), -1)


if __name__ == "__main__":
    unittest.main()
