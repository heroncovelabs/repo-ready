import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestPeriodCounts(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-a", at(2026, 3, 2, 10, 5)),
            art("h10-b", at(2026, 3, 2, 10, 50)),
            art("h11", at(2026, 3, 2, 11, 0)),
            art("h09", at(2026, 3, 2, 9, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10-b"})
        self.assertEqual(names(plan.prune), {"h10-a", "h09"})
        self.assertEqual(plan.reasons["h10-b"], ("hourly",))

    def test_daily_weekly_monthly_counts(self) -> None:
        start = at(2026, 1, 1, 12)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(120)]
        plan = plan_retention(
            artifacts, RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        reasons = plan.reasons
        daily = sorted(n for n, why in reasons.items() if "daily" in why)
        weekly = sorted(n for n, why in reasons.items() if "weekly" in why)
        monthly = sorted(n for n, why in reasons.items() if "monthly" in why)
        self.assertEqual(daily, ["d117", "d118", "d119"])
        # d119 is 2026-04-30 (Thursday); the newest of the previous ISO week is Sunday 04-26.
        self.assertEqual(weekly, ["d115", "d119"])
        # Newest of April is d119, newest of March is 2026-03-31 (day index 89).
        self.assertEqual(monthly, ["d089", "d119"])
        self.assertEqual(len(plan.keep), 5)
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)

    def test_counts_beyond_available_buckets_keep_everything(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 5, i + 1)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10, keep_latest=0))
        self.assertEqual(len(plan.keep), 3)
        self.assertEqual(plan.prune, ())

    def test_one_artifact_can_satisfy_several_periods(self) -> None:
        plan = plan_retention(
            [art("only", at(2026, 6, 1))],
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, keep_latest=1),
        )
        self.assertEqual(
            plan.reasons["only"], ("latest", "hourly", "daily", "weekly", "monthly")
        )


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [
            art("before", at(2026, 3, 1, 23, 59, 59)),
            art("after", at(2026, 3, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_hour_boundary_is_exclusive(self) -> None:
        artifacts = [
            art("end", at(2026, 3, 1, 10, 59, 59)),
            art("start", at(2026, 3, 1, 11, 0, 0)),
            art("older", at(2026, 3, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"start", "end"})

    def test_iso_week_starts_on_monday(self) -> None:
        # 2026-03-01 is a Sunday, 2026-03-02 a Monday.
        artifacts = [
            art("sat", at(2026, 2, 28, 12)),
            art("sun", at(2026, 3, 1, 23, 59)),
            art("mon", at(2026, 3, 2, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_iso_week_spanning_new_year_is_one_bucket(self) -> None:
        # 2025-12-29 (Mon) through 2026-01-04 (Sun) is ISO week 2026-W01.
        artifacts = [
            art("dec", at(2025, 12, 30)),
            art("jan", at(2026, 1, 2)),
            art("prev-week", at(2025, 12, 28)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan", "prev-week"})

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan-end", at(2026, 1, 31, 23, 59, 59)),
            art("feb-start", at(2026, 2, 1, 0, 0, 0)),
            art("jan-mid", at(2026, 1, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-start", "jan-end"})


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-01-01 01:30+02:00 is 2025-12-31 23:30 UTC: a December artifact.
        artifacts = [
            art("local-new-year", at(2026, 1, 1, 1, 30, tz=plus_two)),
            art("dec-earlier", at(2025, 12, 31, 20, 0)),
            art("jan-utc", at(2026, 1, 1, 6, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan-utc", "local-new-year"})
        self.assertEqual(names(plan.prune), {"dec-earlier"})

    def test_ordering_uses_the_instant_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 08:00-05:00 is 13:00 UTC, newer than 12:00 UTC despite the smaller wall clock.
        artifacts = [
            art("ny", at(2026, 4, 1, 8, 0, tz=minus_five)),
            art("utc", at(2026, 4, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"ny"})

    def test_naive_timestamps_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("newest", at(2026, 7, 10)),
            art("second", at(2026, 7, 9)),
            art("release", at(2025, 1, 1), pinned=True),
            art("old", at(2025, 6, 1)),
        ]

    def test_pinned_and_floor_survive_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"newest", "second", "release"})
        self.assertEqual(names(plan.prune), {"old"})
        self.assertEqual(plan.protected, frozenset({"newest", "second", "release"}))
        self.assertEqual(plan.reasons["release"], ("pinned",))

    def test_pinned_kept_even_without_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("day-new", at(2026, 7, 10, 18)),
            art("day-old", at(2026, 7, 10, 6), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"day-new", "day-old"})
        self.assertEqual(plan.reasons["day-old"], ("pinned",))

    def test_floor_larger_than_inventory_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"a{i:03d}", start + timedelta(hours=7 * i), pinned=i % 11 == 0)
            for i in range(200)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=5),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = names(plan.prune)
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 2, 3), size=1_000),
            art("drop-a", at(2026, 2, 2), size=2_500),
            art("drop-b", at(2026, 2, 1), size=4_000),
            art("pinned-big", at(2026, 1, 1), size=10**9, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop-a", "drop-b"})
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("x", at(2026, 2, 3), size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                RetentionPolicy(**{field: -1})

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("dup", at(2026, 1, 1)), art("dup", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("neg", at(2026, 1, 1), size=-1)], RetentionPolicy())

    def test_plan_is_independent_of_input_order(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 1, 1, i)) for i in range(10)]
        policy = RetentionPolicy(hourly=3, keep_latest=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


if __name__ == "__main__":
    unittest.main()
