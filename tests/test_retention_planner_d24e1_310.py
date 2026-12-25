import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_310 import (
    Artifact,
    RetentionError,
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


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1, 12), 1)

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(RetentionError):
            art("a", at(2026, 1, 1), size=-1)

    def test_rejects_negative_policy_counts(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(RetentionError):
            RetentionPolicy(keep_latest=-1)

    def test_rejects_duplicate_names(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("a", at(2026, 1, 2))]
        with self.assertRaises(RetentionError):
            plan_retention(artifacts, RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        est = timezone(timedelta(hours=-5))
        artifacts = [
            # 2026-03-01 23:30 EST is 2026-03-02 04:30 UTC.
            art("late-est", at(2026, 3, 1, 23, 30, tz=est)),
            art("early-utc", at(2026, 3, 2, 1, 0)),
            art("prev-day", at(2026, 3, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late-est", "prev-day"])
        self.assertEqual(names(plan.prune), ["early-utc"])

    def test_ordering_uses_absolute_instant(self) -> None:
        plus2 = timezone(timedelta(hours=2))
        artifacts = [
            art("utc-11", at(2026, 3, 1, 11, 0)),
            art("plus2-12", at(2026, 3, 1, 12, 0, tz=plus2)),  # 10:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["utc-11"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h11-00", at(2026, 3, 2, 11, 0, 0)),
            art("h10-59", at(2026, 3, 2, 10, 59, 59)),
            art("h10-00", at(2026, 3, 2, 10, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-00", "h10-59"])
        self.assertEqual(names(plan.prune), ["h10-00"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d2", at(2026, 3, 2, 0, 0, 0)),
            art("d1-late", at(2026, 3, 1, 23, 59, 59)),
            art("d1-early", at(2026, 3, 1, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2", "d1-late"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("mon", at(2026, 3, 2, 0, 0)),  # Monday, new ISO week
            art("sun", at(2026, 3, 1, 23, 0)),  # Sunday, previous ISO week
            art("tue-prev", at(2026, 2, 24, 9, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["tue-prev"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb1", at(2026, 2, 1, 0, 0)),
            art("jan31", at(2026, 1, 31, 23, 59)),
            art("jan1", at(2026, 1, 1, 0, 0)),
            art("dec", at(2025, 12, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])
        self.assertEqual(names(plan.prune), ["jan1", "dec"])

    def test_granularities_combine(self) -> None:
        base = at(2026, 3, 10, 12)
        artifacts = [art(f"a{i}", base - timedelta(hours=6 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["a0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a1"], ("hourly",))
        self.assertEqual(plan.reasons["a3"], ("daily",))  # newest of Mar 9
        self.assertEqual(plan.reasons["a7"], ("daily", "weekly"))  # newest of W10
        self.assertEqual(plan.reasons["a39"], ("monthly",))  # newest of February
        self.assertEqual(names(plan.keep), ["a0", "a1", "a3", "a7", "a39"])
        self.assertEqual(len(plan.prune), 35)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 3, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", at(2026, 1, 1)), art("new", at(2026, 2, 1))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [
            art("new", at(2026, 3, 1)),
            art("old-pinned", at(2020, 1, 1), pinned=True),
            art("old", at(2020, 1, 2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(names(plan.prune), ["new", "old"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertIn("old-pinned", plan.protected)

    def test_pinned_kept_outside_buckets(self) -> None:
        artifacts = [
            art("mar", at(2026, 3, 1)),
            art("feb", at(2026, 2, 1)),
            art("jan-pinned", at(2026, 1, 1), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "jan-pinned"])
        self.assertEqual(names(plan.prune), ["feb"])

    def test_no_protected_artifact_is_pruned(self) -> None:
        base = at(2026, 3, 1)
        artifacts = [
            art(f"a{i}", base - timedelta(hours=7 * i), pinned=i % 9 == 0)
            for i in range(60)
        ]
        policy = RetentionPolicy(daily=2, weekly=1, keep_latest=3)
        plan = plan_retention(artifacts, policy)
        pruned = set(names(plan.prune))
        self.assertTrue(pruned)
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        pinned = art("p", at(2026, 1, 1), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        latest = art("latest", at(2026, 1, 1))
        plan = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 3, 3), size=1_000),
            art("pinned", at(2026, 3, 2), size=5_000, pinned=True),
            art("drop1", at(2026, 3, 1), size=250),
            art("drop2", at(2026, 2, 28), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", at(2026, 3, 1), size=42)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
