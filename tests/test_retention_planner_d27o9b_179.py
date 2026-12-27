import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_179 import (
    Artifact,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts) -> set[str]:
    return {a.name for a in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("a", datetime(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())

    def test_offsets_normalised_to_utc_before_bucketing(self) -> None:
        # 2026-01-02 01:30+05:00 is 2026-01-01 20:30 UTC, the same day as "b".
        plus5 = timezone(timedelta(hours=5))
        artifacts = [
            art("a", 2026, 1, 2, 1, 30, tz=plus5),
            art("b", 2026, 1, 1, 10),
            art("c", 2025, 12, 31, 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "c"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_ordering_uses_absolute_time(self) -> None:
        # "a" reads later on the wall clock but is earlier in UTC.
        minus8 = timezone(timedelta(hours=-8))
        artifacts = [art("a", 2026, 1, 1, 12, tz=UTC), art("b", 2026, 1, 1, 9, tz=minus8)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"b"})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10_end", 2026, 3, 1, 10, 59, 59),
            art("h10_start", 2026, 3, 1, 10, 0, 0),
            art("h09", 2026, 3, 1, 9, 59, 59),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h10_end", "h09"})
        self.assertEqual(plan.reasons["h09"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [art("d2", 2026, 3, 2, 0, 0, 0), art("d1", 2026, 3, 1, 23, 59, 59)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d2", "d1"})

    def test_weekly_boundary_is_monday(self) -> None:
        artifacts = [
            art("mon", 2026, 3, 2, 0, 0),  # Monday
            art("sun", 2026, 3, 1, 23, 0),  # Sunday, previous ISO week
            art("sat", 2026, 2, 28, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})

    def test_weekly_uses_iso_year_across_new_year(self) -> None:
        # 2025-12-29 and 2026-01-01 share ISO week 2026-W01.
        artifacts = [art("jan1", 2026, 1, 1), art("dec29", 2025, 12, 29), art("dec28", 2025, 12, 28)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan1", "dec28"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("apr", 2026, 4, 1, 0, 0),
            art("mar_end", 2026, 3, 31, 23, 59),
            art("mar_start", 2026, 3, 1, 0, 0),
            art("feb", 2026, 2, 15),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"apr", "mar_end"})
        self.assertEqual(names(plan.prune), {"mar_start", "feb"})

    def test_tiers_combine(self) -> None:
        start = datetime(2026, 3, 31, 23, tzinfo=UTC)
        artifacts = [Artifact(f"b{i:03d}", start - timedelta(hours=6 * i), 10) for i in range(200)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0))
        self.assertEqual(plan.reasons["b000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b001"], ("hourly",))
        self.assertIn("daily", plan.reasons["b004"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"x{i}", 2026, 1, 1 + i, 12) for i in range(10)]
        policy = RetentionPolicy(daily=3, weekly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(reversed(artifacts), policy)
        self.assertEqual(forward, backward)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, 1, i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_pinned_kept_with_all_counts_zero(self) -> None:
        artifacts = [art("old", 2020, 1, 1, pinned=True), art("new", 2026, 1, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old"})
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"old"}))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [art("newest", 2026, 1, 1, 12), art("same_day", 2026, 1, 1, 8, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newest", "same_day"})
        self.assertEqual(plan.prune, ())

    def test_protected_never_pruned(self) -> None:
        artifacts = [art(f"a{i:02d}", 2026, 1, 1 + i, pinned=i % 4 == 0) for i in range(20)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=3))
        self.assertTrue(plan.protected <= names(plan.keep))
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        plan = plan_retention([art("p", 2026, 1, 1, pinned=True)], RetentionPolicy())
        tampered = replace(plan, keep=(), prune=plan.keep, reclaimed_bytes=100)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered)

    def test_verify_rejects_pruned_latest_artifact(self) -> None:
        plan = plan_retention([art("a", 2026, 1, 1), art("b", 2026, 1, 2)], RetentionPolicy())
        tampered = replace(plan, keep=(), prune=plan.keep + plan.prune, reclaimed_bytes=200)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1, size=-1)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 1, 3, size=1_000),
            art("pin", 2026, 1, 1, size=5_000, pinned=True),
            art("gone1", 2026, 1, 2, size=250),
            art("gone2", 2025, 12, 1, size=4_096),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"gone1", "gone2"})
        self.assertEqual(plan.reclaimed_bytes, 4_346)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("a", 2026, 1, 1, size=10)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_verify_rejects_wrong_byte_count(self) -> None:
        plan = plan_retention([art("a", 2026, 1, 2), art("b", 2026, 1, 1, size=7)], RetentionPolicy())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(replace(plan, reclaimed_bytes=0))


if __name__ == "__main__":
    unittest.main()
