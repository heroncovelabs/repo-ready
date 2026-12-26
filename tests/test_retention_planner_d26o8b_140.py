import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_140 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 3, 1, 10, 5)),
            art("h10b", at(2026, 3, 1, 10, 59, 59)),
            art("h11", at(2026, 3, 1, 11, 0)),
            art("h09", at(2026, 3, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a", "h09"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("late", at(2026, 3, 1, 23, 59, 59)),
            art("midnight", at(2026, 3, 2, 0, 0)),
            art("early", at(2026, 3, 1, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"midnight", "late"})
        self.assertEqual(plan.reasons["late"], ("daily",))

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sunday", at(2026, 3, 8, 23, 0)),  # ISO week 10
            art("monday", at(2026, 3, 9, 1, 0)),  # ISO week 11
            art("saturday", at(2026, 3, 7, 12, 0)),  # ISO week 10
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})
        self.assertEqual(names(plan.prune), {"saturday"})

    def test_weekly_iso_year_boundary(self) -> None:
        # 2026-12-31 and 2027-01-01 share ISO week 53 of 2026.
        artifacts = [
            art("dec31", at(2026, 12, 31, 12, 0)),
            art("jan01", at(2027, 1, 1, 12, 0)),
            art("jan04", at(2027, 1, 4, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan04", "jan01"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb_end", at(2026, 2, 28, 23, 59)),
            art("mar_start", at(2026, 3, 1, 0, 0)),
            art("feb_mid", at(2026, 2, 14, 0, 0)),
            art("jan", at(2026, 1, 20, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar_start", "feb_end"})

    def test_combined_policy_records_reasons(self) -> None:
        start = at(2026, 3, 31, 23, 0)
        artifacts = [art(f"b{i:03d}", start - timedelta(hours=6 * i)) for i in range(200)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=1)
        )
        self.assertEqual(plan.reasons["b000"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b001"], ("hourly",))
        self.assertIn("daily", plan.reasons["b004"])
        self.assertIn("monthly", plan.reasons[plan.keep[-1].name])
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_zero_counts_with_no_floor_prunes_everything(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("b", at(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), {"a", "b"})


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("offset", at(2026, 3, 2, 1, 30, tz=plus_two)),
            art("utc", at(2026, 3, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"offset"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_ordering_uses_absolute_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("ny", at(2026, 3, 1, 8, 0, tz=minus_five)),  # 13:00 UTC
            art("utc", at(2026, 3, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"ny"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_pinned_survive_zero_counts(self) -> None:
        artifacts = [
            art("old_pinned", at(2025, 1, 1), pinned=True),
            art("old", at(2025, 1, 2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old_pinned"})
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("newer", at(2026, 3, 1, 18, 0)),
            art("older_pinned", at(2026, 3, 1, 9, 0), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newer", "older_pinned"})
        self.assertEqual(plan.prune, ())

    def test_latest_floor_survives_zero_counts(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 3, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_default_policy_keeps_latest_one(self) -> None:
        artifacts = [art("old", at(2026, 1, 1)), art("new", at(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", at(2026, 1, 1), pinned=True)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("latest", at(2026, 1, 1))
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}))
        with self.assertRaises(RuntimeError):
            verify_plan(bad)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("dup", at(2026, 1, 1)), art("dup", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 3, 3), size=1_000),
            art("pinned", at(2026, 1, 1), size=5_000, pinned=True),
            art("drop1", at(2026, 3, 2), size=250),
            art("drop2", at(2026, 3, 1), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)
        self.assertEqual(verify_plan(plan), 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art(f"d{i}", at(2026, 3, i + 1), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=7))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
