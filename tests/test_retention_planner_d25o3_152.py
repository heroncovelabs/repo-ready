import unittest
from datetime import UTC, datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_152 import (
    REASON_LATEST,
    REASON_PINNED,
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)


def _art(name: str, moment: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=moment, size_bytes=size, pinned=pinned)


def _names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _art("naive", datetime(2026, 1, 1, 12, 0))

    def test_offsets_are_normalized_to_utc_buckets(self) -> None:
        # 23:30 at -05:00 is 04:30 UTC on the next day.
        eastern = timezone(timedelta(hours=-5))
        local = _art("local", datetime(2026, 3, 1, 23, 30, tzinfo=eastern))
        utc = _art("utc", datetime(2026, 3, 2, 4, 45, tzinfo=UTC))
        plan = plan_retention([local, utc], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"utc"})
        self.assertEqual(_names(plan.prune), {"local"})

    def test_ordering_uses_utc_instant(self) -> None:
        plus_ten = timezone(timedelta(hours=10))
        earlier = _art("earlier", datetime(2026, 3, 2, 9, 0, tzinfo=plus_ten))  # 23:00 UTC Mar 1
        later = _art("later", datetime(2026, 3, 2, 0, 0, tzinfo=UTC))
        plan = plan_retention([earlier, later], RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), {"later"})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        a = _art("a", datetime(2026, 5, 1, 9, 59, 59, tzinfo=UTC))
        b = _art("b", datetime(2026, 5, 1, 10, 0, 0, tzinfo=UTC))
        c = _art("c", datetime(2026, 5, 1, 10, 30, 0, tzinfo=UTC))
        plan = plan_retention([a, b, c], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"a", "c"})
        self.assertEqual(_names(plan.prune), {"b"})

    def test_daily_boundary_at_midnight(self) -> None:
        a = _art("a", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC))
        b = _art("b", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"a", "b"})

    def test_daily_count_limits_buckets(self) -> None:
        start = datetime(2026, 5, 1, 12, tzinfo=UTC)
        artifacts = [_art(f"d{i}", start + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"d2", "d3", "d4"})
        self.assertEqual(_names(plan.prune), {"d0", "d1"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        sunday = _art("sun", datetime(2026, 5, 3, 23, 0, tzinfo=UTC))
        monday = _art("mon", datetime(2026, 5, 4, 1, 0, tzinfo=UTC))
        tuesday = _art("tue", datetime(2026, 5, 5, 1, 0, tzinfo=UTC))
        plan = plan_retention([sunday, monday, tuesday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"sun", "tue"})

    def test_monthly_boundary(self) -> None:
        jan_end = _art("jan", datetime(2026, 1, 31, 23, 59, tzinfo=UTC))
        feb_start = _art("feb1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC))
        feb_mid = _art("feb15", datetime(2026, 2, 15, 0, 0, tzinfo=UTC))
        plan = plan_retention([jan_end, feb_start, feb_mid], RetentionPolicy(monthly=12, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"jan", "feb15"})

    def test_granularities_combine(self) -> None:
        now = datetime(2026, 6, 30, 12, tzinfo=UTC)
        artifacts = [_art(f"h{i}", now - timedelta(hours=i)) for i in range(24 * 90)]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # hourly: h0-h2; daily adds newest of Jun 29 (h13); monthly adds May 31 and Apr 30 ends.
        expected = {"h0", "h1", "h2", "h13"}
        may_end = 12 + 29 * 24 + 1  # 2026-05-31 23:00 UTC
        apr_end = may_end + 31 * 24
        expected |= {f"h{may_end}", f"h{apr_end}"}
        self.assertEqual(_names(plan.keep), expected)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_zero_counts_prune_everything_unprotected(self) -> None:
        start = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [_art(f"a{i}", start + timedelta(hours=i)) for i in range(4)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 4)


class TestProtection(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        old_pinned = _art("release", start, pinned=True)
        others = [_art(f"b{i}", start + timedelta(days=i + 1)) for i in range(3)]
        plan = plan_retention([old_pinned, *others], RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), {"release"})
        self.assertIn(REASON_PINNED, plan.reasons["release"])

    def test_pinned_overrides_bucket_loss(self) -> None:
        # Both in the same day; the older one would lose the daily bucket but is pinned.
        older = _art("older", datetime(2026, 1, 1, 1, tzinfo=UTC), pinned=True)
        newer = _art("newer", datetime(2026, 1, 1, 2, tzinfo=UTC))
        plan = plan_retention([older, newer], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"older", "newer"})

    def test_latest_floor_with_zero_counts(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [_art(f"b{i}", start + timedelta(minutes=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), {"b3", "b4"})
        self.assertTrue(all(REASON_LATEST in plan.reasons[a.name] for a in plan.keep))

    def test_default_policy_keeps_newest(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [_art(f"b{i}", start + timedelta(days=i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), {"b2"})

    def test_verify_rejects_pruned_pinned(self) -> None:
        pinned = _art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,))
        with self.assertRaises(ValueError):
            verify_plan(bad, RetentionPolicy(keep_latest=0))

    def test_verify_rejects_pruned_latest(self) -> None:
        a = _art("a", datetime(2026, 1, 1, tzinfo=UTC))
        b = _art("b", datetime(2026, 1, 2, tzinfo=UTC))
        bad = RetentionPlan(keep=(a,), prune=(b,))
        with self.assertRaises(ValueError):
            verify_plan(bad, RetentionPolicy(keep_latest=1))

    def test_duplicate_names_rejected(self) -> None:
        moment = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([_art("x", moment), _art("x", moment)], RetentionPolicy())

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            _art("a", start, size=1_000),
            _art("b", start + timedelta(days=1), size=2_500, pinned=True),
            _art("c", start + timedelta(days=2), size=4_000),
            _art("d", start + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), {"a", "c"})
        self.assertEqual(plan.reclaimed_bytes, 5_000)
        self.assertEqual(plan.retained_bytes, 10_500)

    def test_nothing_reclaimed_when_all_protected(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [_art(f"a{i}", start + timedelta(hours=i), size=10, pinned=True) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
