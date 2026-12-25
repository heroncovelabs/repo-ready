import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_096 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", utc(2026, 1, 1, 10, 5)),
            art("b", utc(2026, 1, 1, 10, 50)),
            art("c", utc(2026, 1, 1, 11, 0)),
            art("d", utc(2026, 1, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "b"})
        self.assertEqual(names(plan.prune), {"a", "d"})

    def test_daily_weekly_monthly_combine(self) -> None:
        artifacts = [art(f"d{i}", utc(2026, 3, 31) - timedelta(days=i)) for i in range(70)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0))
        # daily: 31, 30, 29 Mar; weekly: Tue 31 Mar (week 14), Sun 29 Mar (week 13);
        # monthly: 31 Mar, 28 Feb, 31 Jan.
        self.assertEqual(names(plan.keep), {"d0", "d1", "d2", "d31", "d59"})
        self.assertEqual(plan.reasons["d0"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d2"], ("daily", "weekly"))
        self.assertEqual(plan.reasons["d59"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 70)

    def test_counts_skip_empty_buckets(self) -> None:
        artifacts = [art("new", utc(2026, 5, 10)), art("old", utc(2025, 1, 10))]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"new", "old"})

    def test_keep_and_prune_ordered_newest_first(self) -> None:
        artifacts = [art(f"h{i}", utc(2026, 1, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual([a.name for a in plan.keep], ["h4", "h3"])
        self.assertEqual([a.name for a in plan.prune], ["h2", "h1", "h0"])


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [art("late", utc(2026, 1, 1, 23, 59, 59)), art("early", utc(2026, 1, 2, 0, 0, 0))]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late", "early"})

    def test_iso_week_starts_monday(self) -> None:
        sunday = art("sun", utc(2026, 1, 4, 23, 0))
        monday = art("mon", utc(2026, 1, 5, 1, 0))
        saturday = art("sat", utc(2026, 1, 3, 12, 0))
        plan = plan_retention([sunday, monday, saturday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_iso_week_spans_year_end(self) -> None:
        # 2025-12-29 .. 2026-01-04 is ISO week 1 of 2026.
        artifacts = [art("dec", utc(2025, 12, 30)), art("jan", utc(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})

    def test_month_boundary(self) -> None:
        artifacts = [art("feb", utc(2026, 2, 28, 23, 59)), art("mar", utc(2026, 3, 1, 0, 0))]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb", "mar"})


class TestTimezones(unittest.TestCase):
    def test_offsets_normalised_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 on 2 Jan at +02:00 is 23:30 on 1 Jan UTC.
        local = art("local", datetime(2026, 1, 2, 1, 30, tzinfo=plus_two))
        earlier = art("earlier", utc(2026, 1, 1, 12, 0))
        plan = plan_retention([local, earlier], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"local"})
        self.assertEqual(names(plan.prune), {"earlier"})

    def test_ordering_uses_absolute_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        later = art("later", datetime(2026, 1, 1, 8, 0, tzinfo=minus_five))  # 13:00 UTC
        sooner = art("sooner", utc(2026, 1, 1, 12, 0))
        plan = plan_retention([sooner, later], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"later"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("old-pinned", utc(2020, 1, 1), pinned=True),
            art("mid", utc(2025, 6, 1)),
            art("new", utc(2026, 1, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [art("a", utc(2026, 1, 1, 10, 0), pinned=True), art("b", utc(2026, 1, 1, 10, 30))]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"x{i}", utc(2026, 1, 1, i)) for i in range(6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), {"x5", "x4", "x3"})
        self.assertEqual(plan.protected, frozenset({"x5", "x4", "x3"}))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", utc(2026, 1, 1)), art("new", utc(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_no_protected_artifact_ever_pruned(self) -> None:
        artifacts = [
            art(f"p{i}", utc(2026, 1, 1) + timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(200)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=4),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=2),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = names(plan.prune)
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertFalse(pruned & names(plan.keep))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("pinned", utc(2026, 1, 1), pinned=True)
        floor = art("floor", utc(2026, 1, 2))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), reasons={}, protected=frozenset({"floor"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", utc(2026, 1, 3), size=1_000),
            art("drop1", utc(2026, 1, 2), size=250),
            art("drop2", utc(2026, 1, 1), size=4_096),
            art("pin", utc(2025, 1, 1), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 4_346)

    def test_zero_when_nothing_pruned(self) -> None:
        artifacts = [art("only", utc(2026, 1, 1), size=500)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("bad", utc(2026, 1, 1), size=-1)], RetentionPolicy())


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("dup", utc(2026, 1, 1)), art("dup", utc(2026, 1, 2))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
