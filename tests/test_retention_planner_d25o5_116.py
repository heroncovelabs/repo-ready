import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_116 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestPolicy(unittest.TestCase):
    def test_rejects_negative_and_non_integer_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(weekly=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=True)


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_is_rejected(self) -> None:
        naive = Artifact("a", datetime(2026, 1, 1, 12), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy(daily=1))

    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        est = timezone(timedelta(hours=-5))
        # 2026-01-01 21:00 EST is 2026-01-02 02:00 UTC, the same UTC day as "b".
        a = art("a", 2026, 1, 1, 21, tz=est)
        b = art("b", 2026, 1, 2, 1)
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        plus9 = timezone(timedelta(hours=9))
        # Wall clock 2026-01-01 08:00 +09:00 is 2025-12-31 23:00 UTC: older than "utc".
        early = art("early", 2026, 1, 1, 8, tz=plus9)
        later = art("utc", 2026, 1, 1, 0)
        plan = plan_retention([early, later], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["utc"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            Artifact("h10-early", datetime(2026, 3, 1, 10, 0, 0, tzinfo=UTC), 1),
            Artifact("h10-late", datetime(2026, 3, 1, 10, 59, 59, tzinfo=UTC), 1),
            Artifact("h11", datetime(2026, 3, 1, 11, 0, 0, tzinfo=UTC), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10-late"])
        self.assertEqual(names(plan.prune), ["h10-early"])

    def test_day_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("d1", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC), 1),
            Artifact("d2", datetime(2026, 3, 2, 0, 0, 0, tzinfo=UTC), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2", "d1"])

    def test_iso_week_boundary_between_sunday_and_monday(self) -> None:
        # 2026-03-08 is a Sunday, 2026-03-09 a Monday.
        artifacts = [art("sat", 2026, 3, 7), art("sun", 2026, 3, 8), art("mon", 2026, 3, 9)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_month_boundary(self) -> None:
        artifacts = [art("jan-1", 2026, 1, 1), art("jan-31", 2026, 1, 31, 23), art("feb-1", 2026, 2, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-1", "jan-31"])

    def test_count_limits_number_of_buckets(self) -> None:
        artifacts = [art(f"day{d}", 2026, 4, d) for d in range(1, 8)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["day7", "day6", "day5"])
        self.assertEqual(len(plan.prune), 4)

    def test_gfs_tiers_combine(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 1) for i in range(400)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=0))
        reasons = plan.reasons
        newest = names(plan.keep)[0]
        self.assertEqual(newest, "b399")
        self.assertEqual(reasons["b399"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(sum("monthly" in r for r in reasons.values()), 3)
        self.assertEqual(sum("weekly" in r for r in reasons.values()), 2)
        self.assertEqual(sum("daily" in r for r in reasons.values()), 3)
        self.assertEqual(sum("hourly" in r for r in reasons.values()), 2)
        self.assertEqual(len(plan.keep) + len(plan.prune), 400)


class TestProtection(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [art("old-pinned", 2025, 1, 1, pinned=True), art("mid", 2025, 6, 1), art("new", 2026, 1, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertIn("old-pinned", plan.protected)

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [art("a", 2026, 5, 1, 9, pinned=True), art("b", 2026, 5, 1, 10)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b", "a"])
        self.assertEqual(plan.prune, ())

    def test_latest_safety_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"n{d}", 2026, 6, d) for d in range(1, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["n5", "n4"])
        self.assertEqual(plan.protected, frozenset({"n5", "n4"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention([art("x", 2026, 1, 1), art("y", 2026, 1, 2)], RetentionPolicy())
        self.assertEqual(names(plan.keep), ["y"])

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:02d}", start + timedelta(hours=13 * i), i, pinned=i % 7 == 0) for i in range(60)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=3))
        pruned = set(names(plan.prune))
        self.assertTrue(pruned)
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        floor = art("f", 2026, 1, 2)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 7, 3, size=1_000),
            art("p1", 2026, 7, 2, size=250),
            art("p2", 2026, 7, 1, size=750),
            art("pin", 2026, 6, 1, size=10_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["p1", "p2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        plan = plan_retention([art("a", 2026, 1, 1, size=5)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_invalid_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
