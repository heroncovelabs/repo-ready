import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_004 import (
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


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("h12a", base + timedelta(minutes=5)),
            art("h12b", base + timedelta(minutes=50)),
            art("h11", base - timedelta(minutes=30)),
            art("h10", base - timedelta(minutes=90)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h12b", "h11"})
        self.assertEqual(names(plan.prune), {"h12a", "h10"})

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("before", datetime(2026, 3, 9, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 10, 0, 0, 0, tzinfo=UTC)),
            art("older", datetime(2026, 3, 9, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after", "before"})
        self.assertEqual(names(plan.prune), {"older"})

    def test_weekly_bucket_boundary_uses_iso_weeks(self) -> None:
        # 2026-03-08 is a Sunday, 2026-03-09 a Monday: different ISO weeks.
        artifacts = [
            art("mon", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),
            art("sat", datetime(2026, 3, 7, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            art("mar1", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb28", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar1", "feb28"})
        self.assertEqual(names(plan.prune), {"feb1", "jan"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(90)]
        policy = RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertIn("daily", plan.reasons["d089"])
        self.assertIn("weekly", plan.reasons["d089"])
        self.assertIn("monthly", plan.reasons["d089"])
        # Newest of January survives via the monthly tier only.
        self.assertEqual(plan.reasons["d030"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)
        self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_output_is_independent_of_input_order(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(hours=7 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=3, daily=4, weekly=2, keep_latest=1)
        self.assertEqual(
            plan_retention(artifacts, policy).to_dict(),
            plan_retention(list(reversed(artifacts)), policy).to_dict(),
        )


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-03-10 01:30 at UTC+2 is 2026-03-09 23:30 UTC.
        artifacts = [
            art("local_early", datetime(2026, 3, 10, 1, 30, tzinfo=plus_two)),
            art("utc_late", datetime(2026, 3, 9, 23, 45, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"utc_late"})
        self.assertEqual(names(plan.prune), {"local_early"})

    def test_naive_timestamps_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 10, 12, 0))], RetentionPolicy())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual([a.name for a in plan.keep], ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_the_newest_artifact(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b4"})

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [*self.artifacts[1:], art("b0", self.artifacts[0].created_at, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0"})
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertIn("b0", plan.protected)

    def test_pinned_survives_when_its_bucket_is_claimed_by_newer(self) -> None:
        day = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [
            art("newer", day + timedelta(hours=10)),
            art("pinned_old", day + timedelta(hours=1), pinned=True),
            art("other", day + timedelta(hours=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newer", "pinned_old"})
        self.assertEqual(names(plan.prune), {"other"})

    def test_verify_plan_rejects_pruned_protected_artifacts(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        latest = art("l", datetime(2026, 1, 2, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset(), reasons={}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"}), reasons={}))

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", start + timedelta(hours=5 * i), pinned=i % 7 == 0) for i in range(200)]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=2, daily=3, weekly=1, monthly=1, keep_latest=5),
        ):
            plan = plan_retention(artifacts, policy)
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art("a", start, size=1_000),
            art("b", start + timedelta(days=1), size=2_500, pinned=True),
            art("c", start + timedelta(days=2), size=4_000),
            art("d", start + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"a", "c"})
        self.assertEqual(plan.reclaimed_bytes, 5_000)
        self.assertEqual(plan.to_dict()["reclaimed_bytes"], 5_000)

    def test_nothing_reclaimed_when_everything_is_kept(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(days=i), size=123) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_duplicate_names_and_bad_sizes_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts, size=-5)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
