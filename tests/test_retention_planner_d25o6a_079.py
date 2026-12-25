import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_079 import (
    MIN_KEEP_LATEST,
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


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact(name="a", created_at=datetime(2026, 1, 1), size_bytes=1)

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 23:30 at UTC-02:00 is 01:30 UTC on the next day.
        minus_two = timezone(timedelta(hours=-2))
        artifacts = [
            art("late-local", at(2026, 3, 9, 23, 30, tz=minus_two)),
            art("same-utc-day", at(2026, 3, 10, 0, 15)),
            art("prev-utc-day", at(2026, 3, 9, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), ["late-local", "prev-utc-day"])
        self.assertEqual(names(plan.prune), ["same-utc-day"])

    def test_ordering_uses_utc_instant(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("utc-noon", at(2026, 3, 10, 12, 0)),
            art("earlier-instant", at(2026, 3, 10, 14, 0, tz=plus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["utc-noon"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h11", at(2026, 5, 1, 11, 0, 0)),
            art("h10-late", at(2026, 5, 1, 10, 59, 59)),
            art("h10-early", at(2026, 5, 1, 10, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), ["h11", "h10-late"])
        self.assertEqual(names(plan.prune), ["h10-early"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d2-midnight", at(2026, 5, 2, 0, 0, 0)),
            art("d1-last", at(2026, 5, 1, 23, 59, 59)),
            art("d1-first", at(2026, 5, 1, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), ["d2-midnight", "d1-last"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-05-03 is a Sunday, 2026-05-04 a Monday.
        artifacts = [
            art("monday", at(2026, 5, 4, 0, 0)),
            art("sunday", at(2026, 5, 3, 23, 59)),
            art("saturday", at(2026, 5, 2, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_weekly_spans_year_end(self) -> None:
        # 2025-12-29 .. 2026-01-04 is ISO week 2026-W01.
        artifacts = [
            art("jan-2", at(2026, 1, 2, 9, 0)),
            art("dec-30", at(2025, 12, 30, 9, 0)),
            art("dec-28", at(2025, 12, 28, 9, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), ["jan-2", "dec-28"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb-1", at(2026, 2, 1, 0, 0)),
            art("jan-31", at(2026, 1, 31, 23, 59)),
            art("jan-1", at(2026, 1, 1, 0, 0)),
            art("dec-15", at(2025, 12, 15, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), ["feb-1", "jan-31"])
        self.assertEqual(names(plan.prune), ["jan-1", "dec-15"])


class TestClassification(unittest.TestCase):
    def test_combined_gfs_policy(self) -> None:
        start = at(2026, 6, 30, 23, 0)
        artifacts = [art(f"b{i:03d}", start - timedelta(hours=6 * i)) for i in range(400)]
        policy = RetentionPolicy(hourly=3, daily=4, weekly=3, monthly=2)
        plan = plan_retention(artifacts, policy)

        self.assertEqual(plan.reasons["b000"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual([n for n, r in plan.reasons.items() if "hourly" in r], ["b000", "b001", "b002"])
        self.assertEqual(len([r for r in plan.reasons.values() if "daily" in r]), 4)
        self.assertEqual(len([r for r in plan.reasons.values() if "weekly" in r]), 3)
        self.assertEqual(len([r for r in plan.reasons.values() if "monthly" in r]), 2)
        self.assertEqual(len(plan.keep) + len(plan.prune), 400)
        self.assertFalse(set(names(plan.keep)) & set(names(plan.prune)))

    def test_counts_beyond_available_buckets_keep_everything_distinct(self) -> None:
        artifacts = [art(f"d{i}", at(2026, 4, 1 + i, 8, 0)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10))
        self.assertEqual(plan.prune, ())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("x", at(2026, 1, 1)), art("x", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_policy_validation(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=MIN_KEEP_LATEST - 1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("neg", at(2026, 1, 1), size=-1)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 7, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons, {"a4": ("latest",), "a3": ("latest",)})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", at(2026, 1, 1)), art("new", at(2026, 2, 1))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [
            art("new", at(2026, 7, 2)),
            art("release-1.0", at(2020, 1, 1), pinned=True),
            art("stale", at(2026, 7, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new", "release-1.0"])
        self.assertEqual(plan.reasons["release-1.0"], ("pinned",))
        self.assertIn("release-1.0", plan.protected)

    def test_pinned_outside_gfs_buckets_is_kept(self) -> None:
        artifacts = [
            art("d3", at(2026, 7, 3)),
            art("d2-pinned-extra", at(2026, 7, 2, 6), pinned=True),
            art("d2", at(2026, 7, 2, 12)),
            art("d1", at(2026, 7, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), ["d3", "d2", "d2-pinned-extra"])
        self.assertEqual(names(plan.prune), ["d1"])

    def test_no_pinned_or_protected_artifact_pruned(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 1, 1) + timedelta(hours=7 * i), pinned=i % 13 == 0) for i in range(200)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, monthly=1, keep_latest=3))
        pruned = set(names(plan.prune))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(a.pinned for a in plan.prune))
        self.assertTrue({a.name for a in artifacts if a.pinned} <= set(names(plan.keep)))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("pinned", at(2026, 1, 1), pinned=True)
        latest = art("latest", at(2026, 1, 2))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(latest,), prune=(pinned,), protected=frozenset({"latest"})))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(pinned,), prune=(latest,), protected=frozenset({"pinned", "latest"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_and_retained_bytes(self) -> None:
        artifacts = [
            art("keep-latest", at(2026, 8, 3), size=1_000),
            art("keep-pinned", at(2026, 8, 1), size=50, pinned=True),
            art("drop-a", at(2026, 8, 2), size=2_048),
            art("drop-b", at(2026, 7, 1), size=4_096),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.prune), ["drop-a", "drop-b"])
        self.assertEqual(plan.reclaimed_bytes, 6_144)
        self.assertEqual(plan.retained_bytes, 1_050)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art(f"m{i}", at(2026, 1 + i, 1), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=12))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 30)


if __name__ == "__main__":
    unittest.main()
