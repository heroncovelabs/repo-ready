import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_064 import (
    Artifact,
    RetentionPlan,
    RetentionPlanError,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, ts, size=0, pinned=False):
    return Artifact(name=name, timestamp=ts, size_bytes=size, pinned=pinned)


def names(items):
    return [a.name for a in items]


class TestTimestamps(unittest.TestCase):
    def test_non_utc_aware_timestamp_is_normalised_for_buckets(self):
        # 2024-03-15 01:30 at UTC-5 == 06:30 UTC, same day and hour as 06:10 UTC.
        est = timezone(timedelta(hours=-5))
        a = art("a", datetime(2024, 3, 15, 1, 30, tzinfo=est))
        b = art("b", datetime(2024, 3, 15, 6, 10, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(RetentionPlanError):
            art("x", datetime(2024, 3, 15, 12, 0))

    def test_non_datetime_timestamp_rejected(self):
        with self.assertRaises(RetentionPlanError):
            Artifact(name="x", timestamp="2024-03-15T12:00:00Z")  # type: ignore[arg-type]

    def test_ordering_uses_utc_instant_not_wall_clock(self):
        # Wall clock 23:00 at UTC-5 is 04:00 UTC the next day, so it is newer.
        est = timezone(timedelta(hours=-5))
        late_local = art("late_local", datetime(2024, 3, 14, 23, 0, tzinfo=est))
        early_utc = art("early_utc", datetime(2024, 3, 15, 1, 0, tzinfo=UTC))
        plan = plan_retention([early_utc, late_local], RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), ["late_local"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        items = [
            art("h10a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC)),
            art("h09", datetime(2024, 3, 15, 9, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["h10b", "h09"])
        self.assertEqual(names(plan.prune), ["h10a"])

    def test_hourly_count_limits_buckets(self):
        items = [art(f"h{h}", datetime(2024, 3, 15, h, 0, tzinfo=UTC)) for h in range(5)]
        plan = plan_retention(items, RetentionPolicy(hourly=3, min_latest=0))
        self.assertEqual(names(plan.keep), ["h4", "h3", "h2"])

    def test_daily_boundary_at_utc_midnight(self):
        items = [
            art("d15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC)),
            art("d14", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["d15", "d14"])
        plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["d15"])

    def test_weekly_uses_iso_week_starting_monday(self):
        # 2024-03-10 is Sunday (ISO week 10), 2024-03-11 is Monday (week 11).
        items = [
            art("sun", datetime(2024, 3, 10, 12, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        plan = plan_retention(items, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["mon"])

    def test_iso_week_across_year_boundary(self):
        # 2024-12-30 belongs to ISO week 2025-W01 together with 2025-01-01.
        items = [
            art("dec30", datetime(2024, 12, 30, 9, 0, tzinfo=UTC)),
            art("jan01", datetime(2025, 1, 1, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["jan01"])

    def test_monthly_boundary_and_leap_day(self):
        items = [
            art("feb29", datetime(2024, 2, 29, 23, 0, tzinfo=UTC)),
            art("mar01", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb01", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["mar01", "feb29"])
        self.assertEqual(names(plan.prune), ["feb01"])

    def test_granularities_combine(self):
        items = [
            art("now", BASE),
            art("earlier_today", BASE - timedelta(hours=3)),
            art("yesterday", BASE - timedelta(days=1)),
            art("last_month", datetime(2024, 2, 10, 12, 0, tzinfo=UTC)),
            art("ancient", datetime(2023, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        policy = RetentionPolicy(hourly=1, daily=2, monthly=2, min_latest=0)
        plan = plan_retention(items, policy)
        self.assertEqual(names(plan.keep), ["now", "yesterday", "last_month"])
        self.assertEqual(names(plan.prune), ["earlier_today", "ancient"])
        self.assertEqual(plan.reasons["now"], ("daily", "hourly", "monthly"))


class TestPinsAndFloor(unittest.TestCase):
    def test_pinned_artifact_kept_even_with_zero_counts(self):
        old = art("old_pinned", datetime(2020, 1, 1, tzinfo=UTC), size=10, pinned=True)
        new = art("new", BASE, size=5)
        plan = plan_retention([old, new], RetentionPolicy(min_latest=0))
        self.assertIn("old_pinned", names(plan.keep))
        self.assertEqual(names(plan.prune), ["new"])
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))

    def test_pinned_artifact_occupies_its_bucket_slot(self):
        pinned = art("pinned", BASE, pinned=True)
        other = art("other", BASE - timedelta(minutes=5))
        plan = plan_retention([pinned, other], RetentionPolicy(hourly=1, min_latest=0))
        # The pin is the newest artifact in the newest hour, so it fills that
        # hourly slot; the older artifact in the same hour is pruned.
        self.assertEqual(names(plan.keep), ["pinned"])
        self.assertEqual(names(plan.prune), ["other"])

    def test_latest_floor_kept_with_zero_counts(self):
        items = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(items, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), ["a0", "a1", "a2"])
        self.assertEqual(plan.reasons["a0"], ("latest",))

    def test_default_policy_keeps_only_newest(self):
        items = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(3)]
        plan = plan_retention(items)
        self.assertEqual(names(plan.keep), ["a0"])
        self.assertEqual(names(plan.prune), ["a1", "a2"])

    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(hourly=2, min_latest=2))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_invalid_policy_rejected(self):
        with self.assertRaises(RetentionPlanError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(RetentionPlanError):
            RetentionPolicy(min_latest=True)  # type: ignore[arg-type]

    def test_duplicate_names_rejected(self):
        with self.assertRaises(RetentionPlanError):
            plan_retention([art("x", BASE), art("x", BASE - timedelta(days=1))])


class TestByteReclamationAndSafety(unittest.TestCase):
    def test_reclaimed_bytes_sums_only_pruned(self):
        items = [
            art("keep", BASE, size=100),
            art("prune1", BASE - timedelta(days=1), size=250),
            art("pin", BASE - timedelta(days=2), size=1000, pinned=True),
            art("prune2", BASE - timedelta(days=3), size=40),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 290)
        self.assertEqual(sum(a.size_bytes for a in plan.keep), 1100)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self):
        items = [art("a", BASE, size=7)]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_invalid_size_rejected(self):
        with self.assertRaises(RetentionPlanError):
            art("x", BASE, size=-1)
        with self.assertRaises(RetentionPlanError):
            art("x", BASE, size=1.5)  # type: ignore[arg-type]

    def test_no_pinned_artifact_ever_pruned(self):
        items = [
            art(f"p{i}", BASE - timedelta(days=i * 40), size=i, pinned=(i % 2 == 0))
            for i in range(10)
        ]
        plan = plan_retention(items, RetentionPolicy(daily=0, weekly=0, monthly=0, min_latest=0))
        pruned = set(names(plan.prune))
        for a in items:
            if a.pinned:
                self.assertNotIn(a.name, pruned)
        self.assertEqual(set(names(plan.keep)) | pruned, {a.name for a in items})

    def test_no_latest_floor_artifact_ever_pruned(self):
        items = [art(f"a{i}", BASE - timedelta(days=i * 400)) for i in range(4)]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertNotIn("a0", names(plan.prune))
        self.assertNotIn("a1", names(plan.prune))

    def test_verify_plan_rejects_pinned_in_prune(self):
        pinned = art("p", BASE, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={})
        with self.assertRaises(RetentionPlanError):
            verify_plan(bad)

    def test_verify_plan_rejects_protected_in_prune(self):
        a = art("a", BASE)
        bad = RetentionPlan(keep=(), prune=(a,), reasons={"a": ("latest",)})
        with self.assertRaises(RetentionPlanError):
            verify_plan(bad)

    def test_verify_plan_accepts_valid_plan(self):
        a = art("a", BASE)
        verify_plan(RetentionPlan(keep=(a,), prune=(), reasons={"a": ("latest",)}))


if __name__ == "__main__":
    unittest.main()
