import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_c10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _art(name: str, *args: int, size: int = 100, pinned: bool = False, tz=UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def _names(artifacts) -> list[str]:
    return [a.name for a in artifacts]


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            _art("a", 2026, 1, 1, 10, 5),
            _art("b", 2026, 1, 1, 10, 45),
            _art("c", 2026, 1, 1, 11, 0),
            _art("d", 2026, 1, 1, 9, 59),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["c", "b"])
        self.assertEqual(_names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons, {"c": ("hourly",), "b": ("hourly",)})

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            _art("before", 2026, 3, 1, 23, 59, 59),
            _art("after", 2026, 3, 2, 0, 0, 0),
            _art("earlier", 2026, 3, 1, 8, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["earlier"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 is the following Monday.
        artifacts = [
            _art("sun", 2026, 1, 4, 23, 0),
            _art("mon", 2026, 1, 5, 0, 0),
            _art("sat", 2026, 1, 3, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["sat"])

    def test_weekly_iso_week_spans_year_boundary(self) -> None:
        # 2024-12-30 (Mon) and 2025-01-01 (Wed) share ISO week 2025-W01.
        artifacts = [_art("dec", 2024, 12, 30, 9), _art("jan", 2025, 1, 1, 9)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["jan"])
        self.assertEqual(_names(plan.prune), ["dec"])

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            _art("jan-end", 2026, 1, 31, 23, 59),
            _art("feb-start", 2026, 2, 1, 0, 0),
            _art("jan-mid", 2026, 1, 15),
            _art("dec", 2025, 12, 31),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["feb-start", "jan-end"])
        self.assertEqual(_names(plan.prune), ["jan-mid", "dec"])

    def test_combined_gfs_schedule_records_all_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"d{i:02d}", start + timedelta(days=i), 10) for i in range(60)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        # Newest is 2026-03-01 (Sun); dailies: Mar 1, Feb 28, Feb 27.
        # Weeklies: Mar 1 (W09), Feb 22 (W08). Monthlies: Mar 1, Feb 28.
        self.assertEqual(_names(plan.keep), ["d59", "d58", "d57", "d52"])
        self.assertEqual(plan.reasons["d59"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["d52"], ("weekly",))
        self.assertEqual(len(plan.prune), 56)

    def test_timezone_aware_timestamps_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at UTC+2 is 23:30 UTC the previous day.
        artifacts = [
            _art("local", 2026, 5, 2, 1, 30, tz=plus_two),
            _art("utc", 2026, 5, 1, 22, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["local"])
        self.assertEqual(_names(plan.prune), ["utc"])

    def test_ordering_uses_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 20:00 at UTC-5 is 01:00 UTC next day, newer than 23:00 UTC.
        artifacts = [_art("utc", 2026, 5, 1, 23, 0), _art("est", 2026, 5, 1, 20, 0, tz=minus_five)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), ["est"])

    def test_naive_timestamp_rejected(self) -> None:
        artifact = Artifact("naive", datetime(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([artifact], RetentionPolicy())

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        artifacts = [_art(f"a{i}", 2026, 1, 1, i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons, {"a4": ("latest",), "a3": ("latest",)})

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [
            _art("old-pinned", 2020, 1, 1, pinned=True),
            _art("new", 2026, 1, 1),
            _art("mid", 2023, 1, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["old-pinned"])
        self.assertEqual(_names(plan.prune), ["new", "mid"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pinned_artifact_outside_buckets_is_kept(self) -> None:
        artifacts = [
            _art("newest", 2026, 1, 1, 12, 30),
            _art("pinned", 2026, 1, 1, 12, 10, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["newest", "pinned"])
        self.assertEqual(plan.prune, ())

    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            _art("keep", 2026, 1, 3, size=1000),
            _art("drop1", 2026, 1, 2, size=250),
            _art("drop2", 2026, 1, 1, size=4096),
            _art("pin", 2025, 1, 1, size=10**9, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 250 + 4096)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        plan = plan_retention([_art("only", 2026, 1, 1, size=500)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan_retention([], RetentionPolicy()).reclaimed_bytes, 0)

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=7 * i), i, pinned=i % 11 == 0)
            for i in range(200)
        ]
        for counts in [(0, 0, 0, 0), (3, 2, 1, 1), (24, 7, 4, 12)]:
            for floor in (0, 1, 5):
                policy = RetentionPolicy(*counts, keep_latest=floor)
                plan = plan_retention(artifacts, policy)
                pruned = set(_names(plan.prune))
                self.assertFalse(pruned & plan.protected)
                self.assertFalse(any(a.pinned for a in plan.prune))
                self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        pinned = _art("pinned", 2026, 1, 1, pinned=True)
        latest = _art("latest", 2026, 1, 2)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(
                RetentionPlan(keep=(), prune=(latest,), reasons={}, protected=frozenset({"latest"}))
            )

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([_art("x", 2026, 1, 1), _art("x", 2026, 1, 2)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([_art("neg", 2026, 1, 1, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
