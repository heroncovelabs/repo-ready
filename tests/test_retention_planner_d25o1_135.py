import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_135 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_offset_timestamp_bucketed_in_utc(self) -> None:
        eastern = timezone(timedelta(hours=-5))
        # 23:30 at UTC-5 is 04:30 the next day in UTC, so it shares a UTC day
        # with "b" and only the newer of the two is kept as the daily pick.
        artifacts = [
            art("a", datetime(2026, 3, 1, 23, 30, tzinfo=eastern)),
            art("b", utc(2026, 3, 2, 1, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(plan.keep_names, {"a"})
        self.assertEqual(plan.prune_names, {"b"})

    def test_order_uses_absolute_time_across_offsets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("older", datetime(2026, 3, 1, 12, 0, tzinfo=plus_two)),  # 10:00 UTC
            art("newer", utc(2026, 3, 1, 11, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.keep_names, {"newer"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10a", utc(2026, 5, 1, 10, 0, 0)),
            art("h10b", utc(2026, 5, 1, 10, 59, 59)),
            art("h11", utc(2026, 5, 1, 11, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(plan.keep_names, {"h11", "h10b"})
        self.assertEqual(plan.prune_names, {"h10a"})

    def test_hourly_count_limits_buckets(self) -> None:
        start = utc(2026, 5, 1, 0)
        artifacts = [art(f"h{i}", start + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(plan.keep_names, {"h4", "h3", "h2"})

    def test_daily_midnight_boundary(self) -> None:
        artifacts = [
            art("before", utc(2026, 5, 1, 23, 59, 59)),
            art("after", utc(2026, 5, 2, 0, 0, 0)),
            art("earlier", utc(2026, 5, 1, 8, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(plan.keep_names, {"after", "before"})
        self.assertEqual(plan.prune_names, {"earlier"})

    def test_weekly_iso_boundary(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 starts ISO week 2.
        artifacts = [
            art("sun", utc(2026, 1, 4, 23, 0)),
            art("mon", utc(2026, 1, 5, 0, 0)),
            art("thu", utc(2026, 1, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(plan.keep_names, {"mon", "sun"})
        self.assertEqual(plan.prune_names, {"thu"})

    def test_weekly_iso_year_boundary(self) -> None:
        # 2025-12-31 and 2026-01-01 fall in the same ISO week (2026-W01).
        artifacts = [
            art("dec31", utc(2025, 12, 31, 12, 0)),
            art("jan01", utc(2026, 1, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(plan.keep_names, {"jan01"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan_end", utc(2026, 1, 31, 23, 59, 59)),
            art("feb_start", utc(2026, 2, 1, 0, 0, 0)),
            art("jan_mid", utc(2026, 1, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(plan.keep_names, {"feb_start", "jan_end"})
        self.assertEqual(plan.prune_names, {"jan_mid"})

    def test_combined_gfs_reasons(self) -> None:
        artifacts = [
            art("now", utc(2026, 6, 10, 12)),
            art("yesterday", utc(2026, 6, 9, 12)),
            art("last_month", utc(2026, 5, 20, 12)),
            art("old", utc(2026, 5, 19, 12)),
        ]
        policy = RetentionPolicy(hourly=1, daily=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["now"], ("hourly", "daily", "monthly"))
        self.assertEqual(plan.reasons["yesterday"], ("daily",))
        self.assertEqual(plan.reasons["last_month"], ("monthly",))
        self.assertEqual(plan.prune_names, {"old"})


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("new", utc(2026, 6, 1)),
            art("pinned_old", utc(2020, 1, 1), pinned=True),
            art("old", utc(2021, 1, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep_names, {"pinned_old"})
        self.assertEqual(plan.reasons["pinned_old"], ("pinned",))

    def test_pinned_overrides_gfs_prune(self) -> None:
        artifacts = [
            art("h10a", utc(2026, 5, 1, 10, 5), pinned=True),
            art("h10b", utc(2026, 5, 1, 10, 50)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(plan.keep_names, {"h10a", "h10b"})
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        start = utc(2026, 6, 1)
        artifacts = [art(f"b{i}", start + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(plan.keep_names, {"b4", "b3"})
        self.assertEqual([a.name for a in plan.prune], ["b2", "b1", "b0"])

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("a", utc(2026, 1, 1)), art("b", utc(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.keep_names, {"b"})

    def test_verify_rejects_pruned_pinned(self) -> None:
        pinned = art("p", utc(2026, 1, 1), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), reasons={}))

    def test_verify_rejects_pruned_protected(self) -> None:
        latest = art("l", utc(2026, 1, 1))
        plan = RetentionPlan(keep=(), prune=(latest,), reasons={"l": ("latest",)})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_verify_rejects_overlap(self) -> None:
        a = art("a", utc(2026, 1, 1))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(a,), prune=(a,), reasons={"a": ("daily",)}))

    def test_no_protected_artifact_pruned_across_policies(self) -> None:
        start = utc(2026, 1, 1)
        artifacts = [
            art(f"b{i}", start + timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(60)
        ]
        newest_first = sorted(artifacts, key=lambda a: a.created_at, reverse=True)
        for keep_latest in (0, 1, 3):
            for count in (0, 1, 4):
                policy = RetentionPolicy(count, count, count, count, keep_latest)
                plan = plan_retention(artifacts, policy)
                newest = {a.name for a in newest_first[:keep_latest]}
                self.assertFalse(any(a.pinned for a in plan.prune))
                self.assertFalse(newest & plan.prune_names)
                self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("new", utc(2026, 6, 3), size=1_000),
            art("mid", utc(2026, 6, 2), size=250),
            art("old", utc(2026, 6, 1), size=4_096),
            art("pin", utc(2026, 5, 1), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.prune_names, {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 250 + 4_096)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("a", utc(2026, 6, 1), size=500)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", utc(2026, 1, 1), -1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("a", utc(2026, 1, 1)), art("a", utc(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
