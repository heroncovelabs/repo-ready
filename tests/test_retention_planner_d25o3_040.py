import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_040 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def artifact(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {item.name for item in artifacts}


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        items = [
            artifact("a", at(2026, 3, 1, 10, 5)),
            artifact("b", at(2026, 3, 1, 10, 59, 59)),
            artifact("c", at(2026, 3, 1, 11, 0)),
            artifact("d", at(2026, 3, 1, 9, 30)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "b"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_daily_boundary_at_utc_midnight(self) -> None:
        items = [
            artifact("before", at(2026, 3, 1, 23, 59, 59)),
            artifact("after", at(2026, 3, 2, 0, 0)),
            artifact("earlier", at(2026, 3, 1, 8, 0)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after", "before"})
        self.assertEqual(names(plan.prune), {"earlier"})

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-08 is a Sunday and 2026-03-09 a Monday.
        items = [
            artifact("mon", at(2026, 3, 9, 0, 0)),
            artifact("sun", at(2026, 3, 8, 23, 0)),
            artifact("sat", at(2026, 3, 7, 12, 0)),
            artifact("prev", at(2026, 3, 1, 12, 0)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat", "prev"})

    def test_monthly_boundary(self) -> None:
        items = [
            artifact("apr", at(2026, 4, 1, 0, 0)),
            artifact("mar-end", at(2026, 3, 31, 23, 59)),
            artifact("mar-start", at(2026, 3, 1, 0, 0)),
            artifact("feb", at(2026, 2, 15)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"apr", "mar-end"})

    def test_granularities_combine_and_record_reasons(self) -> None:
        start = at(2026, 1, 1)
        items = [artifact(f"d{i}", start + timedelta(days=i)) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(items, policy)
        self.assertEqual(plan.reasons["d39"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d30"], ("monthly",))  # newest artifact of January
        self.assertEqual(len(plan.keep) + len(plan.prune), len(items))
        self.assertTrue(names(plan.keep).isdisjoint(names(plan.prune)))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2026-03-02 01:00 at +02:00 is 2026-03-01 23:00 UTC.
            artifact("local-next-day", at(2026, 3, 2, 1, 0, tz=plus_two)),
            artifact("utc-same-day", at(2026, 3, 1, 22, 0)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local-next-day"})
        self.assertEqual(names(plan.prune), {"utc-same-day"})

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        items = [
            artifact("utc", at(2026, 3, 1, 12, 0)),
            artifact("eastern", at(2026, 3, 1, 8, 0, tz=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"eastern"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([artifact("naive", datetime(2026, 3, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        items = [artifact(f"a{i}", at(2026, 3, 1, i)) for i in range(5)]
        plan = plan_retention(items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_pinned_overrides_zero_counts(self) -> None:
        items = [
            artifact("old-pinned", at(2025, 1, 1), pinned=True),
            artifact("mid", at(2026, 1, 1)),
            artifact("new", at(2026, 3, 1)),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(names(plan.prune), {"mid", "new"})

    def test_pinned_outside_buckets_is_kept(self) -> None:
        items = [
            artifact("a", at(2026, 3, 1, 10, 30), pinned=True),
            artifact("b", at(2026, 3, 1, 10, 45)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pinned_or_protected_deletion(self) -> None:
        pinned = artifact("pinned", at(2026, 3, 1), pinned=True)
        latest = artifact("latest", at(2026, 3, 2))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset()))
        with self.assertRaises(ValueError):
            verify_plan(
                RetentionPlan(keep=(), prune=(latest,), reasons={}, protected=frozenset({"latest"}))
            )

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([artifact("x", at(2026, 3, 1), size=-1)], RetentionPolicy())
        duplicate = [artifact("x", at(2026, 3, 1)), artifact("x", at(2026, 3, 2))]
        with self.assertRaises(ValueError):
            plan_retention(duplicate, RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        items = [
            artifact("new", at(2026, 3, 3), size=1_000),
            artifact("mid", at(2026, 3, 2), size=250),
            artifact("old", at(2026, 3, 1), size=4_096),
            artifact("pinned", at(2026, 2, 1), size=10_000, pinned=True),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 250 + 4_096)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        items = [artifact(f"a{i}", at(2026, 3, i + 1), size=10) for i in range(3)]
        plan = plan_retention(items, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
