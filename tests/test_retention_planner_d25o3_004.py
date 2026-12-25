import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_004 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestArtifactValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_offset_timestamp_normalized_to_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifact = art("a", datetime(2026, 1, 2, 3, tzinfo=plus_five))
        self.assertEqual(artifact.created_at, datetime(2026, 1, 1, 22, tzinfo=UTC))
        self.assertEqual(artifact.created_at.tzinfo, UTC)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts + timedelta(hours=1))], RetentionPolicy())


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 10, 9, tzinfo=UTC)
        artifacts = [
            art("h9a", base + timedelta(minutes=5)),
            art("h9b", base + timedelta(minutes=50)),
            art("h10", base + timedelta(hours=1, minutes=10)),
            art("h11", base + timedelta(hours=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10"])
        self.assertEqual(names(plan.prune), ["h9b", "h9a"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        before = art("before", datetime(2026, 3, 9, 23, 59, 59, tzinfo=UTC))
        after = art("after", datetime(2026, 3, 10, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([before, after], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_daily_buckets_use_utc_not_local_offset(self) -> None:
        # Both are 2026-03-10 UTC even though the local wall-clock dates differ.
        west = timezone(timedelta(hours=-8))
        east = timezone(timedelta(hours=9))
        a = art("a", datetime(2026, 3, 9, 17, tzinfo=west))  # 01:00 UTC on the 10th
        b = art("b", datetime(2026, 3, 11, 8, tzinfo=east))  # 23:00 UTC on the 10th
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_weekly_boundary_sunday_to_monday(self) -> None:
        sunday = art("sun", datetime(2026, 3, 8, 23, tzinfo=UTC))
        monday = art("mon", datetime(2026, 3, 9, 1, tzinfo=UTC))
        saturday = art("sat", datetime(2026, 3, 7, 12, tzinfo=UTC))
        plan = plan_retention([sunday, monday, saturday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_weekly_uses_iso_year_across_new_year(self) -> None:
        # 2025-12-29 and 2026-01-01 both fall in ISO week 2026-W01.
        dec = art("dec", datetime(2025, 12, 29, tzinfo=UTC))
        jan = art("jan", datetime(2026, 1, 1, tzinfo=UTC))
        plan = plan_retention([dec, jan], RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan"])

    def test_monthly_boundary(self) -> None:
        end_feb = art("feb", datetime(2026, 2, 28, 23, 59, tzinfo=UTC))
        start_mar = art("mar", datetime(2026, 3, 1, 0, 0, tzinfo=UTC))
        mid_feb = art("feb-mid", datetime(2026, 2, 14, tzinfo=UTC))
        plan = plan_retention([end_feb, start_mar, mid_feb], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb"])
        self.assertEqual(names(plan.prune), ["feb-mid"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        base = datetime(2026, 3, 31, 12, tzinfo=UTC)
        artifacts = [art(f"d{i}", base - timedelta(days=i)) for i in range(60)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0))
        # Daily: d0..d2.  Weekly: d0 (Tue W14) and d2 (Sun W13).  Monthly: d0 (Mar), d31 (Feb 28).
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2", "d31"])
        self.assertEqual(plan.reasons["d0"], {"daily", "weekly", "monthly"})
        self.assertEqual(plan.reasons["d2"], {"daily", "weekly"})
        self.assertEqual(plan.reasons["d31"], {"monthly"})
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        self.artifacts = [art(f"a{i}", base - timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_latest_floor_kept_when_counts_zero(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a0", "a1"])
        self.assertEqual(plan.protected, {"a0", "a1"})

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a0"])

    def test_pinned_kept_even_with_zero_counts(self) -> None:
        pinned = art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)
        plan = plan_retention([*self.artifacts, pinned], RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], {"pinned"})
        self.assertNotIn("old-pinned", names(plan.prune))

    def test_pinned_overrides_bucket_loser(self) -> None:
        base = datetime(2026, 3, 10, 9, tzinfo=UTC)
        newer = art("newer", base + timedelta(minutes=30))
        older = art("older", base, pinned=True)
        plan = plan_retention([newer, older], RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "older"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = self.artifacts[0]
        bad = RetentionPlan(keep=(), prune=(latest,), reasons={latest.name: frozenset({"latest"})})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_no_protected_artifact_ever_pruned(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [
            art(f"x{i}", base - timedelta(hours=7 * i), pinned=i % 4 == 0) for i in range(100)
        ]
        for counts in [(0, 0, 0, 0), (3, 2, 1, 1), (24, 7, 4, 12)]:
            for floor in (0, 1, 5):
                policy = RetentionPolicy(*counts, keep_latest=floor)
                plan = plan_retention(artifacts, policy)
                pruned = set(names(plan.prune))
                self.assertFalse(pruned & plan.protected)
                self.assertFalse(any(a.pinned for a in plan.prune))
                self.assertFalse(pruned & set(names(plan.keep)))


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_of_pruned(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("drop1", base - timedelta(days=1), size=250),
            art("drop2", base - timedelta(days=2), size=750),
            art("pinned", base - timedelta(days=3), size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)
        self.assertEqual(plan.retained_bytes, 6_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(days=i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 30)


if __name__ == "__main__":
    unittest.main()
