import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_085 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def _names(artifacts: list[Artifact]) -> list[str]:
    return [a.name for a in artifacts]


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            _art("h10a", datetime(2026, 1, 1, 10, 5, tzinfo=UTC)),
            _art("h10b", datetime(2026, 1, 1, 10, 50, tzinfo=UTC)),
            _art("h11", datetime(2026, 1, 1, 11, 0, tzinfo=UTC)),
            _art("h09", datetime(2026, 1, 1, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h11", "h10b"])
        self.assertEqual(_names(plan.prune), ["h10a", "h09"])

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            _art("before", datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC)),
            _art("after", datetime(2026, 1, 2, 0, 0, 0, tzinfo=UTC)),
            _art("earlier", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["earlier"])

    def test_weekly_bucket_boundary_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday (week 2).
        artifacts = [
            _art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC)),
            _art("mon", datetime(2026, 1, 5, 1, 0, tzinfo=UTC)),
            _art("sat", datetime(2026, 1, 3, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(plan.reasons["sun"], ["weekly"])

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            _art("jan-end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            _art("feb-start", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            _art("jan-mid", datetime(2026, 1, 15, tzinfo=UTC)),
            _art("dec", datetime(2025, 12, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["feb-start", "jan-end"])
        self.assertEqual(_names(plan.prune), ["jan-mid", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [_art(f"a{i}", base - timedelta(hours=6 * i)) for i in range(40)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1, keep_latest=0))
        self.assertEqual(plan.reasons["a0"], ["hourly", "daily", "weekly", "monthly"])
        self.assertIn("hourly", plan.reasons["a1"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertTrue(set(_names(plan.keep)).isdisjoint(_names(plan.prune)))

    def test_offset_timestamps_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-01-02 01:30 +02:00 is 2026-01-01 23:30 UTC: same UTC day as "utc".
            _art("offset", datetime(2026, 1, 2, 1, 30, tzinfo=plus_two)),
            _art("utc", datetime(2026, 1, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["offset"])
        self.assertEqual(_names(plan.prune), ["utc"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([_art("naive", datetime(2026, 1, 1))], RetentionPolicy())

    def test_zero_counts_keep_latest_floor(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [_art(f"a{i}", base - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["a0", "a1"])
        self.assertEqual(plan.reasons["a0"], ["latest"])
        self.assertEqual(plan.protected, frozenset({"a0", "a1"}))

    def test_pinned_overrides_zero_counts(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            _art("new", base),
            _art("old-pinned", base - timedelta(days=400), pinned=True),
            _art("old", base - timedelta(days=401)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ["pinned"])
        self.assertEqual(_names(plan.prune), ["new", "old"])

    def test_pinned_outside_tier_window_is_kept(self) -> None:
        base = datetime(2026, 1, 1, 12, tzinfo=UTC)
        artifacts = [
            _art("today", base),
            _art("same-day-pinned", base - timedelta(hours=1), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["today", "same-day-pinned"])
        self.assertEqual(plan.prune, [])

    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            _art("keep", base, size=1_000),
            _art("pin", base - timedelta(days=1), size=5_000, pinned=True),
            _art("drop1", base - timedelta(days=2), size=250),
            _art("drop2", base - timedelta(days=3), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        plan = plan_retention([_art("only", datetime(2026, 1, 1, tzinfo=UTC), size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan_retention([], RetentionPolicy()).reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruned_pinned_or_protected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=[], prune=[_art("p", ts, pinned=True)]))
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=[], prune=[_art("x", ts)], protected=frozenset({"x"})))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([_art("dup", ts), _art("dup", ts)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([_art("neg", ts, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
