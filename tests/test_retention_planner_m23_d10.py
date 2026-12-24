import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_d10 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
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


class TierTests(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-a", at(2026, 3, 1, 10, 5)),
            art("h10-b", at(2026, 3, 1, 10, 50)),
            art("h11", at(2026, 3, 1, 11, 0)),
            art("h12", at(2026, 3, 1, 12, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12", "h11", "h10-b"])
        self.assertEqual(names(plan.prune), ["h10-a"])
        self.assertEqual(plan.reasons["h10-b"], ("hourly",))

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", at(2026, 3, 1, 23, 59, 59)),
            art("midnight", at(2026, 3, 2, 0, 0, 0)),
            art("later", at(2026, 3, 2, 6, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["later", "before"])
        self.assertEqual(names(plan.prune), ["midnight"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-03-08 is a Sunday, 2026-03-09 a Monday.
        artifacts = [
            art("sun", at(2026, 3, 8, 23, 0)),
            art("mon", at(2026, 3, 9, 0, 0)),
            art("tue", at(2026, 3, 10, 0, 0)),
            art("prev-mon", at(2026, 3, 2, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue", "sun"])
        self.assertEqual(names(plan.prune), ["mon", "prev-mon"])

    def test_monthly_boundary_and_count(self) -> None:
        artifacts = [
            art("jan-31", at(2026, 1, 31, 23, 59)),
            art("feb-01", at(2026, 2, 1, 0, 0)),
            art("feb-15", at(2026, 2, 15)),
            art("mar-01", at(2026, 3, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar-01", "feb-15"])
        self.assertEqual(names(plan.prune), ["feb-01", "jan-31"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = at(2026, 3, 31, 12)
        artifacts = [art(f"b{i}", start - timedelta(hours=6 * i)) for i in range(12)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=1, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b0"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b1"], ("hourly",))
        # Newest per day: b0 (03-31 12:00), b3 (03-30 18:00), b7 (03-29 18:00).
        self.assertEqual(plan.reasons["b3"], ("daily",))
        self.assertEqual(plan.reasons["b7"], ("daily",))
        self.assertEqual(names(plan.keep), ["b0", "b1", "b3", "b7"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 12)

    def test_zero_counts_with_no_floor_prunes_everything(self) -> None:
        artifacts = [art("a", at(2026, 3, 1)), art("b", at(2026, 3, 2))]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["b", "a"])


class TimezoneTests(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local-early", at(2026, 3, 2, 1, 30, tz=plus_two)),
            art("utc-late", at(2026, 3, 1, 22, 0)),
            art("utc-next", at(2026, 3, 2, 5, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc-next", "local-early"])
        self.assertEqual(names(plan.prune), ["utc-late"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([art("naive", datetime(2026, 3, 1))], RetentionPolicy())


class SafetyTests(unittest.TestCase):
    def test_pinned_kept_when_all_counts_zero(self) -> None:
        artifacts = [
            art("old-pinned", at(2025, 1, 1), pinned=True),
            art("mid", at(2026, 1, 1)),
            art("new", at(2026, 3, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertIn("old-pinned", plan.protected)

    def test_pinned_overrides_tier_that_would_prune_it(self) -> None:
        artifacts = [
            art("same-hour-old", at(2026, 3, 1, 10, 0), pinned=True),
            art("same-hour-new", at(2026, 3, 1, 10, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["same-hour-new", "same-hour-old"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_kept_when_counts_zero(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 3, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(names(plan.prune), ["b2", "b1", "b0"])

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention([art("a", at(2026, 3, 1)), art("b", at(2026, 3, 2))], RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b"])

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = at(2026, 3, 31)
        artifacts = [art(f"b{i}", start - timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(40)]
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, keep_latest=3)
        plan = plan_retention(artifacts, policy)
        pruned = set(names(plan.prune))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(a.pinned for a in plan.prune))
        self.assertTrue({"b0", "b1", "b2"} <= plan.protected)

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("pinned", at(2026, 3, 1), pinned=True)
        unsafe = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionError):
            verify_plan(unsafe)
        floor = art("floor", at(2026, 3, 2))
        unsafe = RetentionPlan(keep=(), prune=(floor,), reasons={}, protected=frozenset({"floor"}))
        with self.assertRaises(RetentionError):
            verify_plan(unsafe)


class ReclaimTests(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 3, 3), size=1_000),
            art("drop-1", at(2026, 3, 2), size=250),
            art("drop-2", at(2026, 3, 1), size=750),
            art("pinned", at(2026, 2, 1), size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        plan = plan_retention([art("only", at(2026, 3, 1), size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


class ValidationTests(unittest.TestCase):
    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionPolicy(daily=-1))

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("dup", at(2026, 3, 1)), art("dup", at(2026, 3, 2))]
        with self.assertRaises(RetentionError):
            plan_retention(artifacts, RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([art("neg", at(2026, 3, 1), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
