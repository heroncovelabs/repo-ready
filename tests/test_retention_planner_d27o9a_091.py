import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_091 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    to_utc,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, moment: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, moment, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_non_utc_offsets_are_normalized(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        self.assertEqual(
            to_utc(datetime(2026, 1, 1, 1, 30, tzinfo=plus_two)),
            datetime(2025, 12, 31, 23, 30, tzinfo=UTC),
        )

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2026, 1, 1))], RetentionPolicy())

    def test_day_bucket_uses_utc_not_local_date(self) -> None:
        # Both are 2026-01-01 locally but fall on different UTC days.
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("early", datetime(2026, 1, 1, 10, tzinfo=minus_five)),  # 15:00 UTC Jan 1
            art("late", datetime(2026, 1, 1, 22, tzinfo=minus_five)),  # 03:00 UTC Jan 2
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "early"])

    def test_ordering_uses_instant_across_offsets(self) -> None:
        plus_nine = timezone(timedelta(hours=9))
        artifacts = [
            art("tokyo", datetime(2026, 1, 1, 12, tzinfo=plus_nine)),  # 03:00 UTC
            art("utc", datetime(2026, 1, 1, 4, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["utc"])
        self.assertEqual(names(plan.prune), ["tokyo"])


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 10, 12, tzinfo=UTC)
        artifacts = [
            art("h12a", base.replace(minute=5)),
            art("h12b", base.replace(minute=55)),
            art("h11", base.replace(hour=11, minute=59, second=59)),
            art("h10", base.replace(hour=10)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12b", "h11"])
        self.assertEqual(names(plan.prune), ["h12a", "h10"])

    def test_midnight_boundary_splits_days(self) -> None:
        artifacts = [
            art("before", datetime(2026, 3, 9, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 10, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("mon", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),  # Monday, ISO week 11
            art("sun", datetime(2026, 3, 8, 23, 59, tzinfo=UTC)),  # Sunday, ISO week 10
            art("sat", datetime(2026, 3, 7, 12, 0, tzinfo=UTC)),  # Saturday, ISO week 10
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spanning_new_year_is_one_bucket(self) -> None:
        artifacts = [
            art("jan1", datetime(2026, 1, 1, tzinfo=UTC)),  # ISO 2026-W01
            art("dec29", datetime(2025, 12, 29, tzinfo=UTC)),  # ISO 2026-W01
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("mar1", datetime(2026, 3, 1, tzinfo=UTC)),
            art("feb28", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2026, 2, 1, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar1", "feb28"])
        self.assertEqual(names(plan.prune), ["feb1", "jan"])

    def test_rules_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 31, 23, tzinfo=UTC)
        artifacts = [art(f"a{i}", start - timedelta(days=i)) for i in range(60)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        self.assertEqual(plan.reasons["a0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a2"], ("daily",))
        # 2026-01-31 is a Saturday; the previous ISO week ends on Sunday 2026-01-25.
        self.assertEqual(plan.reasons["a6"], ("weekly",))
        self.assertEqual(plan.reasons["a31"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)

    def test_zero_counts_with_zero_floor_prunes_everything(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art("a", base), art("b", base + timedelta(hours=1))]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["b", "a"])


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", base - timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_safety_floor_kept_when_counts_zero(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b0", "b1"])
        self.assertEqual(plan.protected, frozenset({"b0", "b1"}))
        self.assertEqual(plan.reasons["b0"], ("latest",))

    def test_pinned_kept_when_counts_zero(self) -> None:
        artifacts = self.artifacts + [art("old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old"])
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("new", datetime(2026, 5, 1, 12, tzinfo=UTC)),
            art("pin", datetime(2026, 5, 1, 6, tzinfo=UTC), pinned=True),
            art("drop", datetime(2026, 5, 1, 3, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "pin"])
        self.assertEqual(names(plan.prune), ["drop"])
        self.assertIn("pin", plan.protected)

    def test_no_protected_artifact_ever_pruned(self) -> None:
        artifacts = [
            art(f"p{i}", datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=7 * i), pinned=i % 5 == 0)
            for i in range(200)
        ]
        for keep_latest in (0, 1, 3):
            plan = plan_retention(
                artifacts, RetentionPolicy(hourly=2, daily=2, weekly=1, keep_latest=keep_latest)
            )
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(len(plan.protected), 40 + keep_latest)

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        pinned = art("x", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        floor = art("x", datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"x"})))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        moment = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", moment), art("a", moment)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", moment, size=-1)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("pin", base - timedelta(days=1), size=5_000, pinned=True),
            art("gone1", base - timedelta(days=2), size=250),
            art("gone2", base - timedelta(days=3), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["gone1", "gone2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", datetime(2026, 5, 1, tzinfo=UTC), size=42)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
