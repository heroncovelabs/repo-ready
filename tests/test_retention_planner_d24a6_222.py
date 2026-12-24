import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_222 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _art("a", datetime(2026, 1, 1, 12))

    def test_offset_timestamps_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-01-02 01:30 at +02:00 is 2026-01-01 23:30 UTC, same UTC day as "b".
        a = _art("a", datetime(2026, 1, 2, 1, 30, tzinfo=plus_two))
        b = _art("b", datetime(2026, 1, 1, 10, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["a"])
        self.assertEqual(_names(plan.prune), ["b"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        later = _art("later", datetime(2026, 3, 1, 8, 0, tzinfo=minus_five))  # 13:00 UTC
        earlier = _art("earlier", datetime(2026, 3, 1, 12, 0, tzinfo=UTC))
        plan = plan_retention([earlier, later], RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), ["later"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        arts = [
            _art("h10_59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            _art("h11_00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
            _art("h11_30", datetime(2026, 5, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h11_30", "h10_59"])
        self.assertEqual(_names(plan.prune), ["h11_00"])

    def test_daily_boundary_at_midnight(self) -> None:
        arts = [
            _art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            _art("midnight", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["midnight"])
        plan = plan_retention(arts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["midnight", "before"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-01-04 is a Sunday; 2026-01-05 is a Monday.
        arts = [
            _art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC)),
            _art("sat", datetime(2026, 1, 3, 12, 0, tzinfo=UTC)),
            _art("mon", datetime(2026, 1, 5, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["sat"])

    def test_monthly_boundary(self) -> None:
        arts = [
            _art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            _art("feb01", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            _art("feb15", datetime(2026, 2, 15, tzinfo=UTC)),
            _art("dec", datetime(2025, 12, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["feb15", "jan31"])
        self.assertEqual(_names(plan.prune), ["feb01", "dec"])

    def test_granularities_combine(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        arts = [_art(f"a{i:03d}", start - timedelta(hours=i)) for i in range(24 * 60)]
        policy = RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(arts, policy)
        self.assertEqual(plan.reasons["a000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a002"], ("hourly",))
        # a024 is 2026-06-29 23:00 UTC, the newest artifact of the previous day.
        self.assertEqual(plan.reasons["a024"], ("daily",))
        self.assertNotIn("a023", plan.reasons)
        # Newest artifact in May 2026 is 2026-05-31 23:00 UTC, 30 days back.
        self.assertIn("monthly", plan.reasons[f"a{30 * 24:03d}"])
        self.assertEqual(len(plan.keep) + len(plan.prune), len(arts))

    def test_zero_counts_prune_everything_unprotected(self) -> None:
        arts = [_art(f"a{i}", datetime(2026, 1, 1, i, tzinfo=UTC)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 4)


class TestSafety(unittest.TestCase):
    def test_pinned_preserved_with_zero_counts(self) -> None:
        arts = [
            _art("old_pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            _art("new", datetime(2026, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["old_pinned"])
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))
        self.assertIn("old_pinned", plan.protected)

    def test_pinned_overrides_bucket_loser(self) -> None:
        arts = [
            _art("newer", datetime(2026, 1, 1, 12, tzinfo=UTC)),
            _art("older_pinned", datetime(2026, 1, 1, 8, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["newer", "older_pinned"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        arts = [_art(f"a{i}", datetime(2026, 1, 1, i, tzinfo=UTC)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        arts = [_art(f"a{i}", datetime(2026, 1, 1, i, tzinfo=UTC)) for i in range(3)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), ["a2"])

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = _art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        art = _art("x", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(art,), protected=frozenset({"x"})))

    def test_plan_never_prunes_protected(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        arts = [
            _art(f"a{i}", start + timedelta(hours=7 * i), pinned=(i % 5 == 0)) for i in range(50)
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, keep_latest=3))
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)
            self.assertNotIn(artifact.name, plan.protected)
        verify_plan(plan)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([_art("a", ts), _art("a", ts)], RetentionPolicy())

    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self) -> None:
        arts = [
            _art("keep", datetime(2026, 1, 3, tzinfo=UTC), size=1000),
            _art("pinned", datetime(2026, 1, 1, tzinfo=UTC), size=5000, pinned=True),
            _art("drop1", datetime(2026, 1, 2, tzinfo=UTC), size=250),
            _art("drop2", datetime(2025, 12, 31, tzinfo=UTC), size=750),
        ]
        plan = plan_retention(arts, RetentionPolicy(keep_latest=1))
        self.assertEqual(sorted(_names(plan.prune)), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        arts = [_art("a", datetime(2026, 1, 1, tzinfo=UTC), size=42)]
        self.assertEqual(plan_retention(arts, RetentionPolicy()).reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
