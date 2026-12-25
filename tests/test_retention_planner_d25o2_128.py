import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_128 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, 12))], RetentionPolicy())

    def test_offsets_normalised_to_utc_for_bucketing(self) -> None:
        # 2026-01-01 23:30 at -05:00 is 2026-01-02 04:30 UTC, the same day as "b".
        est = timezone(timedelta(hours=-5))
        artifacts = [
            art("a", datetime(2026, 1, 1, 23, 30, tzinfo=est)),
            art("b", datetime(2026, 1, 2, 3, 0, tzinfo=UTC)),
            art("c", datetime(2026, 1, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        plus9 = timezone(timedelta(hours=9))
        artifacts = [
            art("tokyo", datetime(2026, 3, 1, 10, 0, tzinfo=plus9)),  # 01:00 UTC
            art("utc", datetime(2026, 3, 1, 2, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["utc"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11-00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
            art("h10-00", datetime(2026, 5, 1, 10, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-00", "h10-59"])
        self.assertEqual(names(plan.prune), ["h10-00"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d1-late", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2-midnight", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
            art("d1-early", datetime(2026, 5, 1, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2-midnight", "d1-late"])
        self.assertEqual(names(plan.prune), ["d1-early"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday.
        artifacts = [
            art("sun", datetime(2026, 1, 4, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),
            art("sat", datetime(2026, 1, 3, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan1", datetime(2026, 1, 1, 0, 0, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])
        self.assertEqual(names(plan.prune), ["jan1", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
        artifacts = [art(f"b{i:03d}", start - timedelta(hours=6 * i)) for i in range(400)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b001"], ("hourly",))
        self.assertIn("daily", plan.reasons["b004"])
        months = {a.created_at.month for a in plan.keep if "monthly" in plan.reasons[a.name]}
        self.assertEqual(months, {6, 5, 4})
        self.assertEqual(len(plan.keep) + len(plan.prune), 400)

    def test_count_larger_than_buckets_keeps_one_per_bucket(self) -> None:
        artifacts = [art(f"a{i}", datetime(2026, 1, 1, 10, i, tzinfo=UTC)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=10, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a2"])


class TestProtection(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("new", datetime(2026, 1, 3, tzinfo=UTC)),
            art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("mid", datetime(2025, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"old-pinned"}))

    def test_pinned_overrides_tier_pruning(self) -> None:
        artifacts = [
            art("a", datetime(2026, 1, 1, 10, 30, tzinfo=UTC)),
            art("b", datetime(2026, 1, 1, 10, 10, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "b"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"a{i}", datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("x", datetime(2026, 1, 1, tzinfo=UTC)), art("y", datetime(2026, 1, 2, tzinfo=UTC))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["y"])

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i:02d}", start + timedelta(hours=7 * i), pinned=i % 9 == 0) for i in range(60)]
        for policy in (RetentionPolicy(keep_latest=0), RetentionPolicy(daily=1, keep_latest=3), RetentionPolicy(monthly=1)):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_tampered_plan(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        latest = art("l", datetime(2026, 1, 2, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset(), reasons={}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"}), reasons={}))


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", datetime(2026, 1, 3, tzinfo=UTC), size=1_000),
            art("p1", datetime(2026, 1, 2, tzinfo=UTC), size=250),
            art("p2", datetime(2026, 1, 1, tzinfo=UTC), size=750),
            art("pin", datetime(2025, 1, 1, tzinfo=UTC), size=10_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", datetime(2026, 1, 1, tzinfo=UTC), size=5)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
