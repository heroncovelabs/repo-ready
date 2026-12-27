import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_052 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(year, month, day, hour=0, minute=0, tz=UTC):
    return datetime(year, month, day, hour, minute, tzinfo=tz)


def names(artifacts):
    return {artifact.name for artifact in artifacts}


class TestRetentionPolicy(unittest.TestCase):
    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", at(2026, 12, 27, 10, 5), 1),
            Artifact("b", at(2026, 12, 27, 10, 55), 1),
            Artifact("c", at(2026, 12, 27, 9, 30), 1),
            Artifact("d", at(2026, 12, 27, 8, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b", "c"})
        self.assertEqual(names(plan.prune), {"a", "d"})
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            Artifact("before", at(2026, 12, 26, 23, 59), 1),
            Artifact("after", at(2026, 12, 27, 0, 0), 1),
            Artifact("older", at(2026, 12, 26, 12, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})
        self.assertEqual(names(plan.prune), {"older"})

    def test_weekly_bucket_boundary_is_iso_monday(self) -> None:
        # 2026-12-27 is a Sunday; 2026-12-28 starts a new ISO week.
        artifacts = [
            Artifact("sunday", at(2026, 12, 27, 23, 0), 1),
            Artifact("monday", at(2026, 12, 28, 1, 0), 1),
            Artifact("saturday", at(2026, 12, 26, 12, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})
        self.assertEqual(names(plan.prune), {"saturday"})

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            Artifact("nov-end", at(2026, 11, 30, 23, 59), 1),
            Artifact("dec-start", at(2026, 12, 1, 0, 0), 1),
            Artifact("nov-mid", at(2026, 11, 15), 1),
            Artifact("oct", at(2026, 10, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"dec-start", "nov-end"})
        self.assertEqual(names(plan.prune), {"nov-mid", "oct"})

    def test_tiers_combine(self) -> None:
        start = at(2026, 12, 27, 12)
        artifacts = [
            Artifact(f"build-{i}", start - timedelta(hours=6 * i), 10) for i in range(40)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertIn("hourly", plan.reasons["build-0"])
        self.assertIn("daily", plan.reasons["build-0"])
        self.assertEqual(plan.reasons["build-1"], ("hourly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertFalse(names(plan.keep) & names(plan.prune))
        self.assertIn("build-39", names(plan.prune))

    def test_timezone_aware_timestamps_normalised_to_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-12-27 02:00+05:00 is 2026-12-26 21:00 UTC: a different UTC day.
        artifacts = [
            Artifact("local", at(2026, 12, 27, 2, tz=plus_five), 1),
            Artifact("utc", at(2026, 12, 27, 1), 1),
            Artifact("utc-older", at(2026, 12, 26, 20), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"utc", "local"})
        self.assertEqual(names(plan.prune), {"utc-older"})
        self.assertEqual([a.name for a in plan.keep], ["utc", "local"])

    def test_naive_timestamp_rejected(self) -> None:
        artifacts = [Artifact("naive", datetime(2026, 12, 27), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [
            Artifact("dup", at(2026, 12, 27), 1),
            Artifact("dup", at(2026, 12, 26), 1),
        ]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestSafetyProtection(unittest.TestCase):
    def test_pinned_kept_even_with_zero_counts(self) -> None:
        artifacts = [
            Artifact("new", at(2026, 12, 27), 1),
            Artifact("pinned-old", at(2025, 1, 1), 1, pinned=True),
            Artifact("old", at(2025, 6, 1), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"pinned-old"})
        self.assertEqual(names(plan.prune), {"new", "old"})
        self.assertEqual(plan.reasons["pinned-old"], ("pinned",))

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            Artifact("newest", at(2026, 12, 27, 10, 50), 1),
            Artifact("same-hour-pinned", at(2026, 12, 27, 10, 10), 1, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newest", "same-hour-pinned"})
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [
            Artifact(f"b{i}", at(2026, 12, 27) - timedelta(days=i), 1) for i in range(5)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b0", "b1"})
        self.assertEqual(plan.reasons["b0"], ("latest",))
        self.assertEqual(plan.protected_names, frozenset({"b0", "b1"}))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [
            Artifact("old", at(2026, 1, 1), 1),
            Artifact("new", at(2026, 12, 1), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        pinned = Artifact("p", at(2026, 12, 27), 1, pinned=True)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        latest = Artifact("l", at(2026, 12, 27), 1)
        plan = RetentionPlan(keep=(), prune=(latest,), reasons={"l": ("latest",)})
        with self.assertRaises(RuntimeError):
            verify_plan(plan)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep", at(2026, 12, 27, 12), 100),
            Artifact("pinned", at(2026, 12, 27, 11), 5_000, pinned=True),
            Artifact("drop-1", at(2026, 12, 27, 10), 250),
            Artifact("drop-2", at(2026, 12, 27, 9), 750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop-1", "drop-2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [Artifact("only", at(2026, 12, 27), 42)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("bad", at(2026, 12, 27), -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
