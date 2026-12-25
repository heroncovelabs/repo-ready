import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_084 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(items: tuple[Artifact, ...]) -> list[str]:
    return [item.name for item in items]


class TestArtifact(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 12, 0))

    def test_normalizes_offset_to_utc(self) -> None:
        plus5 = timezone(timedelta(hours=5))
        artifact = Artifact("a", datetime(2026, 3, 1, 1, 0, tzinfo=plus5))
        self.assertEqual(artifact.created_at, datetime(2026, 2, 28, 20, 0, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), -1)


class TestPolicy(unittest.TestCase):
    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when), art("a", when + timedelta(hours=1))], RetentionPolicy())


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 5, 10, 8, 0, tzinfo=UTC)
        artifacts = [
            art("h8a", base + timedelta(minutes=5)),
            art("h8b", base + timedelta(minutes=50)),
            art("h9a", base + timedelta(hours=1, minutes=10)),
            art("h10a", base + timedelta(hours=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h10a", "h9a"])
        self.assertEqual(names(plan.prune), ["h8b", "h8a"])

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 10, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 5, 11, 0, 0, 0, tzinfo=UTC)),
            art("earlier", datetime(2026, 5, 10, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_weekly_bucket_boundary_is_iso_monday(self) -> None:
        # 2026-05-10 is a Sunday, 2026-05-11 a Monday.
        artifacts = [
            art("monday", datetime(2026, 5, 11, 0, 0, tzinfo=UTC)),
            art("sunday", datetime(2026, 5, 10, 23, 0, tzinfo=UTC)),
            art("saturday", datetime(2026, 5, 9, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_monthly_boundary_uses_utc_not_local_offset(self) -> None:
        plus5 = timezone(timedelta(hours=5))
        artifacts = [
            # Local March 1st, but still February in UTC.
            art("feb_late", datetime(2026, 3, 1, 1, 0, tzinfo=plus5)),
            art("feb_early", datetime(2026, 2, 2, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 2, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb_late"])
        self.assertEqual(names(plan.prune), ["feb_early", "jan"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        base = datetime(2026, 5, 11, 12, 0, tzinfo=UTC)
        artifacts = [art(f"d{day}", base - timedelta(days=day)) for day in range(40)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        self.assertEqual(plan.reasons["d0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d2"], ("daily",))
        # d1 is Sunday 2026-05-10, the newest artifact of the previous ISO week.
        self.assertEqual(plan.reasons["d1"], ("daily", "weekly"))
        # d11 is 2026-04-30, the newest artifact of April.
        self.assertEqual(plan.reasons["d11"], ("monthly",))
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2", "d11"])
        self.assertEqual(len(plan.prune), 36)

    def test_all_zero_counts_prunes_everything_unprotected(self) -> None:
        base = datetime(2026, 5, 11, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(hours=i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["a0", "a1", "a2"])


class TestSafety(unittest.TestCase):
    def test_default_floor_keeps_latest_with_zero_counts(self) -> None:
        base = datetime(2026, 5, 11, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(hours=i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a0"])
        self.assertEqual(plan.protected, frozenset({"a0"}))

    def test_latest_floor_beyond_tier_counts(self) -> None:
        base = datetime(2026, 5, 11, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(minutes=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=3))
        self.assertEqual(names(plan.keep), ["a0", "a1", "a2"])
        self.assertEqual(plan.reasons["a1"], ("latest",))

    def test_pinned_override_survives_zero_counts(self) -> None:
        base = datetime(2026, 5, 11, tzinfo=UTC)
        artifacts = [
            art("new", base),
            art("old_pinned", base - timedelta(days=400), pinned=True),
            art("old", base - timedelta(days=401)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old_pinned"])
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))
        self.assertIn("old_pinned", plan.protected)
        self.assertNotIn("old_pinned", names(plan.prune))

    def test_pinned_kept_alongside_tier_selection(self) -> None:
        base = datetime(2026, 5, 11, 12, 0, tzinfo=UTC)
        artifacts = [
            art("today", base),
            art("today_pinned", base - timedelta(hours=1), pinned=True),
            art("yesterday", base - timedelta(days=1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["today", "today_pinned", "yesterday"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_tampered_plan(self) -> None:
        when = datetime(2026, 5, 11, tzinfo=UTC)
        pinned = art("pinned", when, pinned=True)
        floor = art("floor", when)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"floor"})))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        base = datetime(2026, 5, 11, tzinfo=UTC)
        artifacts = [
            art(f"a{i}", base - timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(60)
        ]
        for keep_latest in (0, 1, 4):
            plan = plan_retention(
                artifacts, RetentionPolicy(daily=2, weekly=1, keep_latest=keep_latest)
            )
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 5, 11, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("pin", base - timedelta(days=1), size=5_000, pinned=True),
            art("drop1", base - timedelta(days=2), size=250),
            art("drop2", base - timedelta(days=3), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        only = art("only", datetime(2026, 5, 11, tzinfo=UTC), size=42)
        plan = plan_retention([only], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
