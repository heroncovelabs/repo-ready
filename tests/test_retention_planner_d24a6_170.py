import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_170 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, *args, size=100, pinned=False, tz=UTC):
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned=pinned)


def kept(plan):
    return [a.name for a in plan.keep]


def pruned(plan):
    return [a.name for a in plan.prune]


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_rejects_negative_size_and_counts(self) -> None:
        with self.assertRaises(RetentionError):
            art("a", 2026, 1, 1, size=-1)
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention(
                [art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy()
            )


class TestTimezones(unittest.TestCase):
    def test_buckets_use_utc_instant(self) -> None:
        eastern = timezone(timedelta(hours=-5))
        # 23:30 at UTC-5 is 04:30 UTC on Jan 2, the same UTC day as "b".
        artifacts = [
            art("a", 2026, 1, 1, 23, 30, tz=eastern),
            art("b", 2026, 1, 2, 1, 0),
            art("c", 2026, 1, 1, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(kept(plan), ["a", "c"])
        self.assertEqual(pruned(plan), ["b"])

    def test_orders_mixed_offsets_by_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("local", 2026, 3, 1, 12, 0, tz=plus_two),  # 10:00 UTC
            art("utc", 2026, 3, 1, 11, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(kept(plan), ["utc"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-start", 2026, 5, 1, 10, 0, 0),
            art("h10-end", 2026, 5, 1, 10, 59, 59),
            art("h11-start", 2026, 5, 1, 11, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(kept(plan), ["h11-start", "h10-end"])
        self.assertEqual(pruned(plan), ["h10-start"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 5, 1, 23, 59, 59),
            art("after", 2026, 5, 2, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(kept(plan), ["after", "before"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("mon-prev", 2026, 12, 14),
            art("sun", 2026, 12, 20, 23, 0),
            art("mon", 2026, 12, 21, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(kept(plan), ["mon", "sun"])
        self.assertEqual(pruned(plan), ["mon-prev"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-1", 2026, 1, 1),
            art("jan-31", 2026, 1, 31, 23, 59),
            art("feb-1", 2026, 2, 1),
            art("dec", 2025, 12, 31),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(kept(plan), ["feb-1", "jan-31"])
        self.assertEqual(pruned(plan), ["jan-1", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 6, 30, 23, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i}", start - timedelta(hours=6 * i), 10) for i in range(130)
        ]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b1"], ("hourly",))
        self.assertEqual(plan.reasons["b4"], ("daily",))
        # Sun Jun 28 23:00 is the newest build of the previous ISO week.
        self.assertEqual(plan.reasons["b8"], ("weekly",))
        # Sun May 31 23:00 is the newest May build.
        self.assertEqual(plan.reasons["b120"], ("monthly",))
        self.assertEqual(kept(plan), ["b0", "b1", "b4", "b8", "b120"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 130)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{d}", 2026, 1, d) for d in range(1, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(kept(plan), ["a5", "a4"])
        self.assertEqual(plan.reasons["a5"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"a5", "a4"}))

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [
            art("old-release", 2025, 1, 1, pinned=True),
            art("mid", 2025, 6, 1),
            art("new", 2026, 1, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(kept(plan), ["old-release"])
        self.assertEqual(pruned(plan), ["new", "mid"])
        self.assertEqual(plan.reasons["old-release"], ("pinned",))

    def test_pinned_kept_outside_all_buckets(self) -> None:
        artifacts = [art(f"d{d}", 2026, 4, d) for d in range(1, 11)]
        artifacts.append(art("ancient", 2020, 1, 1, pinned=True))
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=1))
        self.assertEqual(kept(plan), ["d10", "d9", "d8", "ancient"])
        self.assertTrue(all(not a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", 2026, 1, 1)
        bad = RetentionPlan(
            keep=(), prune=(latest,), reasons={}, protected=frozenset({"latest"})
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        artifacts = [
            art("keep", 2026, 2, 3, size=1_000),
            art("drop-1", 2026, 2, 2, size=250),
            art("drop-2", 2026, 2, 1, size=750),
            art("pinned", 2026, 1, 1, size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("a", 2026, 1, 1, size=42)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
