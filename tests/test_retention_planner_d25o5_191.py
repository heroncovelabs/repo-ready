import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_191 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return [a.name for a in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_offsets_are_normalised_to_utc_buckets(self):
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        minus5 = timezone(timedelta(hours=-5))
        artifacts = [
            art("late-local", datetime(2026, 3, 1, 23, 30, tzinfo=minus5)),
            art("utc-same-day", datetime(2026, 3, 2, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late-local"])
        self.assertEqual(names(plan.prune), ["utc-same-day"])

    def test_ordering_uses_utc_instant_not_wall_clock(self):
        plus9 = timezone(timedelta(hours=9))
        artifacts = [
            art("wall-later", datetime(2026, 3, 1, 18, 0, tzinfo=plus9)),  # 09:00 UTC
            art("utc-newer", datetime(2026, 3, 1, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["utc-newer"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        base = datetime(2026, 5, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("h12-00", base),
            art("h12-59", base.replace(minute=59, second=59)),
            art("h13-00", base.replace(hour=13)),
            art("h11-30", base.replace(hour=11, minute=30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h13-00", "h12-59"])
        self.assertEqual(names(plan.prune), ["h12-00", "h11-30"])

    def test_daily_boundary_at_midnight_utc(self):
        artifacts = [
            art("before", datetime(2026, 5, 10, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 5, 11, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_weekly_boundary_is_iso_monday(self):
        artifacts = [
            art("sunday", datetime(2026, 5, 10, 22, 0, tzinfo=UTC)),
            art("saturday", datetime(2026, 5, 9, 22, 0, tzinfo=UTC)),
            art("monday", datetime(2026, 5, 11, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_weekly_iso_year_boundary(self):
        # 2026-01-01 is a Thursday in ISO week 2026-W01, which starts 2025-12-29.
        artifacts = [
            art("jan1", datetime(2026, 1, 1, tzinfo=UTC)),
            art("dec29", datetime(2025, 12, 29, tzinfo=UTC)),
            art("dec28", datetime(2025, 12, 28, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1", "dec28"])

    def test_monthly_boundary(self):
        artifacts = [
            art("mar1", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb28", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2026, 2, 1, tzinfo=UTC)),
            art("jan15", datetime(2026, 1, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar1", "feb28"])
        self.assertEqual(names(plan.prune), ["feb1", "jan15"])

    def test_tiers_combine_and_record_reasons(self):
        start = datetime(2026, 4, 30, 0, 0, tzinfo=UTC)
        artifacts = [art(f"a{i:02d}", start + timedelta(hours=6 * i)) for i in range(20)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        newest = artifacts[-1].name
        self.assertEqual(plan.reasons[newest], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a03"], ("monthly",))  # newest artifact in April
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))
        for artifact in plan.prune:
            self.assertNotIn(artifact.name, plan.reasons)


class TestSafety(unittest.TestCase):
    def setUp(self):
        start = datetime(2026, 6, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self):
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_default_policy_keeps_newest(self):
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b4"])

    def test_pinned_override_with_zero_counts(self):
        self.artifacts[0] = art("b0", self.artifacts[0].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertNotIn("b0", names(plan.prune))

    def test_pinned_kept_outside_tier_buckets(self):
        old = art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)
        plan = plan_retention([*self.artifacts, old], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b4", "b3", "old-pinned"])

    def test_verify_plan_rejects_protected_in_prune(self):
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        floor = art("f", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            art("neg", datetime(2026, 1, 1, tzinfo=UTC), size=-1)
        dup = [self.artifacts[0], art("b0", datetime(2026, 1, 1, tzinfo=UTC))]
        with self.assertRaises(ValueError):
            plan_retention(dup, RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self):
        start = datetime(2026, 7, 1, tzinfo=UTC)
        artifacts = [
            art("c0", start, size=1_000),
            art("c1", start + timedelta(days=1), size=2_500, pinned=True),
            art("c2", start + timedelta(days=2), size=4_000),
            art("c3", start + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c2", "c0"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self):
        plan = plan_retention([art("only", datetime(2026, 7, 1, tzinfo=UTC))], RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
