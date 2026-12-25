import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_234 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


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
        self.assertEqual(plan.reasons["h12b"], ("hourly",))

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("before", datetime(2026, 3, 9, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 10, 0, 0, 0, tzinfo=UTC)),
            art("older", datetime(2026, 3, 9, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after", "before"})
        self.assertEqual(names(plan.prune), {"older"})

    def test_weekly_uses_iso_weeks_monday_boundary(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),  # ISO week 10
            art("mon", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),  # ISO week 11
            art("sat", datetime(2026, 3, 7, 12, 0, tzinfo=UTC)),  # ISO week 10
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_weekly_iso_week_spans_year_end(self) -> None:
        artifacts = [
            art("jan1", datetime(2027, 1, 1, tzinfo=UTC)),  # ISO 2026-W53
            art("dec28", datetime(2026, 12, 28, tzinfo=UTC)),  # ISO 2026-W53
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan1"})
        self.assertEqual(names(plan.prune), {"dec28"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb-end", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
            art("mar-start", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb-mid", datetime(2026, 2, 14, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar-start", "feb-end"})
        self.assertEqual(names(plan.prune), {"feb-mid", "jan"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(hours=6 * i)) for i in range(20)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, daily=3, keep_latest=0))
        self.assertEqual(plan.reasons["a0"], ("hourly", "daily"))
        # Newest of 10 Mar, 9 Mar and 8 Mar.
        self.assertEqual(names(plan.keep), {"a0", "a3", "a7"})
        self.assertEqual(len(plan.keep) + len(plan.prune), 20)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 01:30 at +02:00 is 23:30 UTC on the previous day.
            art("late", datetime(2026, 3, 10, 1, 30, tzinfo=plus_two)),
            art("early", datetime(2026, 3, 9, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 10))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", base - timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b0", "b1"})
        self.assertEqual(plan.reasons["b0"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b0", "b1"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b0"})

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[4] = art("b4", artifacts[4].created_at, size=50, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b4"})
        self.assertEqual(plan.reasons["b4"], ("pinned",))
        self.assertIn("b4", plan.protected)

    def test_pinned_kept_even_when_tier_would_prune(self) -> None:
        base = datetime(2026, 3, 10, 12, tzinfo=UTC)
        artifacts = [
            art("new", base + timedelta(minutes=30)),
            art("old-pinned", base + timedelta(minutes=10), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"new", "old-pinned"})
        self.assertEqual(plan.prune, ())

    def test_never_prunes_pinned_or_protected(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"c{i}", base + timedelta(hours=7 * i), pinned=i % 9 == 0) for i in range(200)]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=4),
            RetentionPolicy(keep_latest=0),
        ):
            plan = plan_retention(artifacts, policy)
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        pinned = art("p", datetime(2026, 3, 10, tzinfo=UTC), pinned=True)
        floor = art("f", datetime(2026, 3, 11, tzinfo=UTC))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("pinned", base - timedelta(days=1), size=5_000, pinned=True),
            art("drop1", base - timedelta(days=2), size=300),
            art("drop2", base - timedelta(days=3), size=700),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", datetime(2026, 3, 10, tzinfo=UTC), size=42)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 3, 10, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2026, 3, 10, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
