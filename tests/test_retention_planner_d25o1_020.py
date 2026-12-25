import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_020 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def _artifact(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            _artifact("a", datetime(2024, 1, 1, 12))

    def test_offset_timestamps_bucketed_in_utc(self) -> None:
        # 2024-01-01 01:30 at +02:00 is 2023-12-31 23:30 UTC: same UTC day as "b".
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            _artifact("a", _at(2024, 1, 1, 1, 30, tz=plus_two)),
            _artifact("b", _at(2023, 12, 31, 22, 0)),
            _artifact("c", _at(2023, 12, 30, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(_names(plan.keep), ["a", "c"])
        self.assertEqual(_names(plan.prune), ["b"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            _artifact("early", _at(2024, 3, 1, 10, 0)),
            # 06:00 at -05:00 is 11:00 UTC, so it is the newest.
            _artifact("late", _at(2024, 3, 1, 6, 0, tz=minus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), ["late"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            _artifact("h10_00", _at(2024, 5, 1, 10, 0)),
            _artifact("h09_59", _at(2024, 5, 1, 9, 59, 59)),
            _artifact("h09_00", _at(2024, 5, 1, 9, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2))
        self.assertEqual(_names(plan.keep), ["h10_00", "h09_59"])
        self.assertEqual(plan.reasons["h09_59"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            _artifact("midnight", _at(2024, 5, 2, 0, 0)),
            _artifact("before", _at(2024, 5, 1, 23, 59)),
            _artifact("morning", _at(2024, 5, 1, 8, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(_names(plan.keep), ["midnight", "before"])
        self.assertEqual(_names(plan.prune), ["morning"])

    def test_weekly_boundary_uses_iso_weeks(self) -> None:
        # 2024-05-06 is a Monday; 2024-05-05 is the Sunday ending the prior ISO week.
        artifacts = [
            _artifact("monday", _at(2024, 5, 6, 0, 0)),
            _artifact("sunday", _at(2024, 5, 5, 23, 0)),
            _artifact("saturday", _at(2024, 5, 4, 12, 0)),
            _artifact("older_week", _at(2024, 4, 28, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2))
        self.assertEqual(_names(plan.keep), ["monday", "sunday"])
        self.assertEqual(_names(plan.prune), ["saturday", "older_week"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            _artifact("mar1", _at(2024, 3, 1, 0, 0)),
            _artifact("feb29", _at(2024, 2, 29, 23, 59)),
            _artifact("feb1", _at(2024, 2, 1, 0, 0)),
            _artifact("jan", _at(2024, 1, 15, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2))
        self.assertEqual(_names(plan.keep), ["mar1", "feb29"])

    def test_periods_combine_and_record_reasons(self) -> None:
        start = _at(2024, 6, 30, 23, 0)
        artifacts = [_artifact(f"b{i:02d}", start - timedelta(hours=6 * i)) for i in range(40)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2))
        self.assertEqual(plan.reasons["b00"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b01"], ("hourly",))
        self.assertIn("daily", plan.reasons["b04"])
        self.assertIn("daily", plan.reasons["b08"])
        # b28 is 2024-06-23 23:00, the newest artifact of the previous ISO week.
        self.assertEqual(plan.reasons["b28"], ("weekly",))
        self.assertEqual(_names(plan.keep), ["b00", "b01", "b04", "b08", "b28"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(set(_names(plan.keep)) & set(_names(plan.prune)))


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [_artifact(f"a{i}", _at(2024, 1, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_keep_latest_must_be_positive(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(keep_latest=0)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_pinned_artifacts_override_zero_counts(self) -> None:
        artifacts = [
            _artifact("new", _at(2024, 1, 3)),
            _artifact("mid", _at(2024, 1, 2)),
            _artifact("old_pinned", _at(2023, 1, 1), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), ["new", "old_pinned"])
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))
        self.assertEqual(_names(plan.prune), ["mid"])

    def test_pinned_artifact_also_fills_its_bucket(self) -> None:
        artifacts = [
            _artifact("d3", _at(2024, 1, 3), pinned=True),
            _artifact("d2", _at(2024, 1, 2)),
            _artifact("d1", _at(2024, 1, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(plan.reasons["d3"], ("pinned", "latest", "daily"))
        self.assertEqual(_names(plan.keep), ["d3", "d2"])

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [_artifact("x", _at(2024, 1, 1)), _artifact("x", _at(2024, 1, 2))]
        with self.assertRaises(RetentionError):
            plan_retention(artifacts, RetentionPolicy())

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = _artifact("p", _at(2024, 1, 1), pinned=True)
        latest = _artifact("l", _at(2024, 1, 2))
        bad = RetentionPlan(keep=(latest,), prune=(pinned,), reasons={"l": ("latest",)})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, RetentionPolicy())

    def test_verify_plan_rejects_pruned_latest(self) -> None:
        latest = _artifact("l", _at(2024, 1, 2))
        older = _artifact("o", _at(2024, 1, 1))
        bad = RetentionPlan(keep=(older,), prune=(latest,), reasons={"o": ("daily",)})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, RetentionPolicy())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            _artifact("keep", _at(2024, 1, 4), size=1_000),
            _artifact("drop1", _at(2024, 1, 3), size=250),
            _artifact("pinned", _at(2024, 1, 2), size=9_999, pinned=True),
            _artifact("drop2", _at(2024, 1, 1), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [_artifact(f"a{i}", _at(2024, 1, 1 + i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            _artifact("a", _at(2024, 1, 1), size=-1)


if __name__ == "__main__":
    unittest.main()
