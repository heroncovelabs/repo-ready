import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_191 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            art("a", datetime(2026, 1, 1, 12, 0))

    def test_offsets_are_bucketed_in_utc(self) -> None:
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        late = art("late", datetime(2026, 3, 2, 1, 30, tzinfo=PLUS_TWO))
        early = art("early", datetime(2026, 3, 1, 22, 0, tzinfo=UTC))
        plan = plan_retention([late, early], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_ordering_uses_utc_instant(self) -> None:
        a = art("a", datetime(2026, 3, 1, 12, 0, tzinfo=PLUS_TWO))  # 10:00 UTC
        b = art("b", datetime(2026, 3, 1, 11, 0, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["b"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h10-00", datetime(2026, 5, 1, 10, 0, tzinfo=UTC)),
            art("h11-00", datetime(2026, 5, 1, 11, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-00", "h10-59"])
        self.assertEqual(names(plan.prune), ["h10-00"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d1-end", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2-start", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
            art("d1-start", datetime(2026, 5, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2-start", "d1-end"])
        self.assertEqual(plan.reasons["d1-end"], ("daily",))

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),  # Monday, ISO week 2
            art("sun", datetime(2026, 1, 4, 23, 59, tzinfo=UTC)),  # Sunday, ISO week 1
            art("thu", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),  # ISO week 1
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["thu"])

    def test_monthly_boundary_across_year(self) -> None:
        artifacts = [
            art("jan", datetime(2027, 1, 1, 0, 0, tzinfo=UTC)),
            art("dec-late", datetime(2026, 12, 31, 23, 59, tzinfo=UTC)),
            art("dec-early", datetime(2026, 12, 1, 0, 0, tzinfo=UTC)),
            art("nov", datetime(2026, 11, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan", "dec-late"])
        self.assertEqual(names(plan.prune), ["dec-early", "nov"])

    def test_combined_gfs_policy(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(240)]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        kept = set(names(plan.keep))
        hourly = {n for n, why in plan.reasons.items() if "hourly" in why}
        daily = {n for n, why in plan.reasons.items() if "daily" in why}
        weekly = {n for n, why in plan.reasons.items() if "weekly" in why}
        monthly = {n for n, why in plan.reasons.items() if "monthly" in why}
        self.assertEqual((len(hourly), len(daily), len(weekly), len(monthly)), (3, 7, 4, 3))
        self.assertEqual(kept, hourly | daily | weekly | monthly)
        self.assertEqual(len(plan.keep) + len(plan.prune), 240)
        self.assertTrue(kept.isdisjoint(names(plan.prune)))

    def test_fewer_buckets_than_count_keeps_one_per_bucket(self) -> None:
        artifacts = [
            art("a", datetime(2026, 2, 1, 8, tzinfo=UTC)),
            art("b", datetime(2026, 2, 1, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=30, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", start + timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.reasons["b4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        artifacts = [
            art("old", datetime(2026, 6, 1, tzinfo=UTC)),
            art("new", datetime(2026, 6, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [
            art("pinned-old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("mid", datetime(2026, 6, 1, tzinfo=UTC)),
            art("new", datetime(2026, 6, 2, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["pinned-old"])
        self.assertEqual(plan.reasons["pinned-old"], ("pinned",))
        self.assertEqual(names(plan.prune), ["new", "mid"])

    def test_pinned_artifact_outside_buckets_is_kept(self) -> None:
        artifacts = [
            art("a", datetime(2026, 6, 1, 10, tzinfo=UTC), pinned=True),
            art("b", datetime(2026, 6, 1, 11, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b", "a"])
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_is_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"b{i:02d}", start + timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(60)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=3))
        pruned = set(names(plan.prune))
        self.assertTrue(pruned)
        self.assertTrue(plan.protected.isdisjoint(pruned))
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("l", datetime(2026, 1, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=(), prune=(latest,), reasons={}, protected=frozenset({"l"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestBytes(unittest.TestCase):
    def test_reclaimed_and_retained_bytes(self) -> None:
        artifacts = [
            art("new", datetime(2026, 6, 3, tzinfo=UTC), size=1_000),
            art("mid", datetime(2026, 6, 2, tzinfo=UTC), size=2_500),
            art("old", datetime(2026, 6, 1, tzinfo=UTC), size=4_000),
            art("pin", datetime(2026, 5, 1, tzinfo=UTC), size=8_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 6_500)
        self.assertEqual(plan.retained_bytes, 9_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", datetime(2026, 6, 1, tzinfo=UTC), size=10)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(RetentionError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
