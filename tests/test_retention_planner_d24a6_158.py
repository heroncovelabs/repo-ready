import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_158 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _artifact(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def _names(artifacts):
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _artifact("a", datetime(2026, 3, 1, 12, 0))

    def test_offset_timestamp_normalized_to_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifact = _artifact("a", datetime(2026, 3, 2, 1, 0, tzinfo=plus_five))
        self.assertEqual(artifact.created_at, datetime(2026, 3, 1, 20, 0, tzinfo=UTC))
        self.assertEqual(artifact.created_at.tzinfo, UTC)

    def test_daily_bucket_uses_utc_date(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # Local date is March 2, but the UTC date is March 1 like "early".
        late = _artifact("late", datetime(2026, 3, 2, 1, 0, tzinfo=plus_five))
        early = _artifact("early", datetime(2026, 3, 1, 10, 0, tzinfo=UTC))
        plan = plan_retention([early, late], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["late"])
        self.assertEqual(_names(plan.prune), ["early"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            _artifact("h10a", datetime(2026, 3, 1, 10, 0, tzinfo=UTC)),
            _artifact("h10b", datetime(2026, 3, 1, 10, 59, 59, tzinfo=UTC)),
            _artifact("h11", datetime(2026, 3, 1, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h11", "h10b"])
        self.assertEqual(_names(plan.prune), ["h10a"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            _artifact("before", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
            _artifact("after", datetime(2026, 3, 2, 0, 0, tzinfo=UTC)),
            _artifact("older", datetime(2026, 3, 1, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["older"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-03-08 is a Sunday; 2026-03-09 is a Monday.
        artifacts = [
            _artifact("sunday", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),
            _artifact("monday", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),
            _artifact("tuesday_prev", datetime(2026, 3, 3, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["monday", "sunday"])
        self.assertEqual(_names(plan.prune), ["tuesday_prev"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            _artifact("feb_end", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
            _artifact("mar_start", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
            _artifact("feb_mid", datetime(2026, 2, 14, 0, 0, tzinfo=UTC)),
            _artifact("jan", datetime(2026, 1, 31, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mar_start", "feb_end"])
        self.assertEqual(_names(plan.prune), ["feb_mid", "jan"])

    def test_combined_gfs_counts(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            _artifact(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(240)
        ]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        by_reason = {}
        for name, reasons in plan.reasons.items():
            for reason in reasons:
                by_reason.setdefault(reason, []).append(name)
        self.assertEqual(len(by_reason["hourly"]), 3)
        self.assertEqual(len(by_reason["daily"]), 7)
        self.assertEqual(len(by_reason["weekly"]), 4)
        self.assertEqual(len(by_reason["monthly"]), 3)
        self.assertEqual(len(plan.keep) + len(plan.prune), 240)
        self.assertEqual(set(_names(plan.keep)), set(plan.reasons))

    def test_invalid_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=True)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 3, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([_artifact("a", ts), _artifact("a", ts)], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 3, 1, tzinfo=UTC)
        self.artifacts = [
            _artifact(f"b{i}", start + timedelta(days=i), pinned=(i == 0)) for i in range(5)
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["b4", "b3", "b0"])
        self.assertEqual(_names(plan.prune), ["b2", "b1"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertEqual(plan.reasons["b4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b0", "b3", "b4"}))

    def test_pinned_overrides_zero_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["b0"])
        self.assertEqual(_names(plan.prune), ["b4", "b3", "b2", "b1"])

    def test_pinned_kept_outside_retention_window(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=2, keep_latest=1))
        self.assertIn("b0", _names(plan.keep))
        self.assertNotIn("b0", _names(plan.prune))

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = self.artifacts[0]
        plan = RetentionPlan(keep=(), prune=(pinned,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_verify_rejects_pruned_protected_artifact(self) -> None:
        latest = self.artifacts[-1]
        plan = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"b4"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [
            _artifact("a", start, size=1_000),
            _artifact("b", start + timedelta(days=1), size=2_500),
            _artifact("c", start + timedelta(days=2), size=4_000, pinned=True),
            _artifact("d", start + timedelta(days=3), size=7),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["b", "a"])
        self.assertEqual(plan.reclaimed_bytes, 3_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifact = _artifact("only", datetime(2026, 3, 1, tzinfo=UTC), size=10)
        plan = plan_retention([artifact], RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _artifact("a", datetime(2026, 3, 1, tzinfo=UTC), size=-1)


if __name__ == "__main__":
    unittest.main()
