import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_191 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, moment: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, moment, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1, 12))], RetentionPolicy())

    def test_offsets_normalised_to_utc_for_bucketing(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        eastern = timezone(timedelta(hours=-5))
        artifacts = [
            art("late-local", datetime(2026, 3, 1, 23, 30, tzinfo=eastern)),
            art("early-utc", datetime(2026, 3, 2, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        # Both fall on 2026-03-02 UTC, so only the newest is kept for that day.
        self.assertEqual(names(plan.keep), {"late-local"})
        self.assertEqual(plan.reasons["late-local"], ("daily",))
        self.assertEqual(names(plan.prune), {"early-utc"})

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("wall-later", datetime(2026, 3, 1, 11, 0, tzinfo=plus_two)),  # 09:00 UTC
            art("wall-earlier", datetime(2026, 3, 1, 10, 0, tzinfo=UTC)),  # 10:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"wall-earlier"})


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11-00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
            art("h11-30", datetime(2026, 5, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-30", "h10-59"})
        self.assertEqual(names(plan.prune), {"h11-00"})

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d1-end", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("d2-start", datetime(2026, 5, 2, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d2-start"})
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d1-end", "d2-start"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 5, 3, 23, 0, tzinfo=UTC)),  # Sunday
            art("mon", datetime(2026, 5, 4, 0, 0, tzinfo=UTC)),  # Monday
            art("tue", datetime(2026, 5, 5, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tue", "sun"})
        self.assertEqual(names(plan.prune), {"mon"})

    def test_weekly_across_year_end_uses_iso_year(self) -> None:
        # 2026-12-31 (Thursday) and 2027-01-01 (Friday) share ISO week 2026-W53.
        artifacts = [
            art("dec31", datetime(2026, 12, 31, 12, tzinfo=UTC)),
            art("jan01", datetime(2027, 1, 1, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan01"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-last", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb-first", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb-mid", datetime(2026, 2, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-mid", "jan-last"})

    def test_combined_gfs_counts(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i:03d}", start + timedelta(hours=6 * i)) for i in range(240)]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        counts = {label: 0 for label in ("hourly", "daily", "weekly", "monthly")}
        for why in plan.reasons.values():
            for label in why:
                counts[label] += 1
        self.assertEqual(counts, {"hourly": 3, "daily": 7, "weekly": 4, "monthly": 3})
        self.assertEqual(len(plan.keep) + len(plan.prune), 240)
        self.assertLess(len(plan.keep), 3 + 7 + 4 + 3)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i)) for i in range(6)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b5"})

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("old-pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pin"})
        self.assertEqual(plan.reasons["old-pin"], ("pinned",))
        self.assertNotIn("old-pin", names(plan.prune))

    def test_pinned_kept_even_when_bucket_taken_by_newer(self) -> None:
        artifacts = [
            art("newer", datetime(2026, 6, 1, 12, tzinfo=UTC)),
            art("older-pin", datetime(2026, 6, 1, 8, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newer", "older-pin"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("l", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"})))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"c{i}", start + timedelta(hours=5 * i), pinned=i % 7 == 0) for i in range(100)]
        for keep_latest in range(4):
            plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=keep_latest))
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)

    def test_duplicate_names_rejected(self) -> None:
        moment = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", moment), art("x", moment)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 7, 1, tzinfo=UTC)
        artifacts = [
            art("v0", start, size=1_000),
            art("v1", start + timedelta(days=1), size=2_000, pinned=True),
            art("v2", start + timedelta(days=2), size=4_000),
            art("v3", start + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"v0", "v2"})
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", datetime(2026, 7, 1, tzinfo=UTC), size=42)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("bad", datetime(2026, 7, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
