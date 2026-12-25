import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_179 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _artifact(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _artifact("a", datetime(2026, 1, 1, 12))

    def test_offsets_are_normalised_to_utc_for_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        late = _artifact("late", datetime(2026, 3, 2, 1, 30, tzinfo=plus_two))
        early = _artifact("early", datetime(2026, 3, 1, 22, 0, tzinfo=UTC))
        plan = plan_retention([late, early], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["late"])
        self.assertEqual(_names(plan.prune), ["early"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        a = _artifact("a", datetime(2026, 3, 1, 10, 0, tzinfo=minus_five))  # 15:00 UTC
        b = _artifact("b", datetime(2026, 3, 1, 14, 0, tzinfo=UTC))
        plan = plan_retention([b, a], RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), ["a"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            _artifact("h10-05", datetime(2026, 5, 1, 10, 5, tzinfo=UTC)),
            _artifact("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            _artifact("h11-00", datetime(2026, 5, 1, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h11-00", "h10-59"])
        self.assertEqual(_names(plan.prune), ["h10-05"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            _artifact("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            _artifact("after", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
            _artifact("older", datetime(2026, 5, 1, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["older"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            _artifact("sun", datetime(2026, 5, 10, 23, 0, tzinfo=UTC)),  # Sunday
            _artifact("sat", datetime(2026, 5, 9, 12, 0, tzinfo=UTC)),
            _artifact("mon", datetime(2026, 5, 11, 0, 0, tzinfo=UTC)),  # Monday
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["sat"])

    def test_weekly_bucket_spans_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-03 (Sun) share ISO week 2026-W53.
        artifacts = [
            _artifact("dec31", datetime(2026, 12, 31, 12, 0, tzinfo=UTC)),
            _artifact("jan03", datetime(2027, 1, 3, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["jan03"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            _artifact("feb-end", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
            _artifact("mar-start", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
            _artifact("feb-mid", datetime(2026, 2, 14, 0, 0, tzinfo=UTC)),
            _artifact("jan", datetime(2026, 1, 20, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mar-start", "feb-end"])
        self.assertEqual(_names(plan.prune), ["feb-mid", "jan"])

    def test_granularities_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [_artifact(f"d{i:02d}", start + timedelta(days=i)) for i in range(60)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        # daily: d59, d58, d57; weekly: d59 (Sun Mar 1) and d52 (Sun Feb 22);
        # monthly: d59 (March) and d58 (February).
        self.assertEqual(_names(plan.keep), ["d59", "d58", "d57", "d52"])
        self.assertEqual(plan.reasons["d59"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["d57"], ("daily",))
        self.assertEqual(plan.reasons["d52"], ("weekly",))
        self.assertEqual(len(plan.prune), 56)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([_artifact("a", ts), _artifact("a", ts)], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 4, 1, tzinfo=UTC)
        self.artifacts = [_artifact(f"b{i}", start + timedelta(hours=i)) for i in range(5)]

    def test_latest_floor_kept_when_counts_are_zero(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), ["b4"])

    def test_pinned_kept_when_counts_are_zero(self) -> None:
        artifacts = self.artifacts + [
            _artifact("old-pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["old-pin"])
        self.assertEqual(plan.reasons["old-pin"], ("pinned",))
        self.assertNotIn("old-pin", _names(plan.prune))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        # b3 shares the day with b4 and would be pruned by daily=1 without the pin.
        artifacts = [
            _artifact(a.name, a.created_at, pinned=a.name == "b3") for a in self.artifacts
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.reasons["b3"], ("pinned",))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = _artifact("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = self.artifacts[-1]
        bad = RetentionPlan(
            keep=(), prune=(latest,), reasons={}, protected=frozenset({latest.name})
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes_only(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [
            _artifact("new", start + timedelta(hours=3), size=1_000),
            _artifact("pin", start + timedelta(hours=2), size=5_000, pinned=True),
            _artifact("mid", start + timedelta(hours=1), size=250),
            _artifact("old", start, size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        ts = datetime(2026, 6, 1, tzinfo=UTC)
        plan = plan_retention([_artifact("only", ts, size=42)], RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _artifact("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
