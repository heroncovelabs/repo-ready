import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_d10 import (
    REASON_DAILY,
    REASON_HOURLY,
    REASON_LATEST,
    REASON_MONTHLY,
    REASON_PINNED,
    REASON_WEEKLY,
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 3, 1, 10, 5)),
            art("h10b", at(2026, 3, 1, 10, 55)),
            art("h11a", at(2026, 3, 1, 11, 0)),
            art("h11b", at(2026, 3, 1, 11, 59, 59)),
            art("h09", at(2026, 3, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11b", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a", "h11a", "h09"})
        self.assertEqual(plan.reasons["h11b"], (REASON_HOURLY,))

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", at(2026, 3, 1, 23, 59, 59)),
            art("after", at(2026, 3, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-01 is a Sunday; 2026-03-02 is the Monday starting a new ISO week.
        artifacts = [
            art("sat", at(2026, 2, 28, 12)),
            art("sun", at(2026, 3, 1, 12)),
            art("mon", at(2026, 3, 2, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_weekly_across_year_boundary(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            art("dec31", at(2026, 12, 31, 8)),
            art("jan01", at(2027, 1, 1, 8)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan01"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", at(2026, 1, 31, 23, 59)),
            art("feb-start", at(2026, 2, 1, 0, 0)),
            art("feb-mid", at(2026, 2, 15)),
            art("dec", at(2025, 12, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-mid", "jan-end"})
        self.assertEqual(names(plan.prune), {"feb-start", "dec"})

    def test_combined_rules_record_every_reason(self) -> None:
        # d0 is 2026-01-01; d59 is Sunday 2026-03-01.
        start = at(2026, 1, 1)
        artifacts = [art(f"d{i}", start + timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(
            plan.reasons["d59"],
            (REASON_HOURLY, REASON_DAILY, REASON_WEEKLY, REASON_MONTHLY),
        )
        self.assertEqual(plan.reasons["d58"], (REASON_DAILY, REASON_MONTHLY))  # Feb 28
        self.assertEqual(plan.reasons["d52"], (REASON_WEEKLY,))  # Sunday Feb 22
        self.assertEqual(plan.reasons["d30"], (REASON_MONTHLY,))  # Jan 31
        self.assertEqual(names(plan.keep), {"d59", "d58", "d57", "d52", "d30"})
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local-next-day", at(2026, 3, 2, 1, 30, tz=plus_two)),
            art("utc-same-day", at(2026, 3, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local-next-day"})
        self.assertEqual(names(plan.prune), {"utc-same-day"})

    def test_naive_timestamp_rejected(self) -> None:
        artifacts = [art("naive", datetime(2026, 3, 1, 12))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_still_keep_pinned_and_latest(self) -> None:
        artifacts = [
            art("old-pinned", at(2025, 1, 1), pinned=True),
            art("old", at(2025, 6, 1)),
            art("newer", at(2026, 1, 1)),
            art("newest", at(2026, 2, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"old-pinned", "newer", "newest"})
        self.assertEqual(names(plan.prune), {"old"})
        self.assertEqual(plan.reasons["old-pinned"], (REASON_PINNED,))
        self.assertEqual(plan.reasons["newest"], (REASON_LATEST,))

    def test_default_policy_keeps_latest_one(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("b", at(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b"})

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("older-pinned", at(2026, 3, 1, 1), pinned=True),
            art("newer", at(2026, 3, 1, 2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"older-pinned", "newer"})
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_keep_latest_larger_than_input(self) -> None:
        artifacts = [art("only", at(2026, 1, 1))]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(names(plan.keep), {"only"})

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("pinned", at(2025, 1, 1), pinned=True)
        newest = art("newest", at(2026, 1, 1))
        bad = RetentionPlan(
            keep=(newest,), prune=(pinned,), reasons={}, reclaimed_bytes=100
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [pinned, newest], RetentionPolicy(keep_latest=1))

    def test_verify_rejects_pruned_latest_artifact(self) -> None:
        old = art("old", at(2025, 1, 1))
        newest = art("newest", at(2026, 1, 1))
        bad = RetentionPlan(keep=(old,), prune=(newest,), reasons={}, reclaimed_bytes=100)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [old, newest], RetentionPolicy(keep_latest=1))

    def test_verify_rejects_incomplete_plan(self) -> None:
        a = art("a", at(2026, 1, 1))
        b = art("b", at(2026, 1, 2))
        bad = RetentionPlan(keep=(b,), prune=(), reasons={}, reclaimed_bytes=0)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [a, b], RetentionPolicy())

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([], RetentionPolicy(daily=-1))
        with self.assertRaises(ValueError):
            plan_retention(
                [art("dup", at(2026, 1, 1)), art("dup", at(2026, 1, 2))],
                RetentionPolicy(),
            )
        with self.assertRaises(ValueError):
            plan_retention([art("neg", at(2026, 1, 1), size=-1)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_prune_set_only(self) -> None:
        artifacts = [
            art("keep", at(2026, 3, 3), size=1_000),
            art("pinned", at(2026, 3, 1), size=5_000, pinned=True),
            art("drop1", at(2026, 3, 2), size=250),
            art("drop2", at(2026, 2, 28), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
