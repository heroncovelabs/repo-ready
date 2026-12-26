import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_091 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 10)

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-03-02 01:30+02:00 is 2026-03-01 23:30 UTC, the same day as "early".
        artifacts = [
            Artifact("early", _at(2026, 3, 1, 10), 1),
            Artifact("late", _at(2026, 3, 2, 1, 30, tz=plus_two), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["late"])
        self.assertEqual(_names(plan.prune), ["early"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            Artifact("utc", _at(2026, 3, 1, 12), 1),
            Artifact("eastern", _at(2026, 3, 1, 8, tz=minus_five), 1),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), ["eastern"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            Artifact("h10-59", _at(2026, 3, 1, 10, 59, 59), 1),
            Artifact("h10-00", _at(2026, 3, 1, 10, 0), 1),
            Artifact("h11-00", _at(2026, 3, 1, 11, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h11-00", "h10-59"])
        self.assertEqual(_names(plan.prune), ["h10-00"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after", _at(2026, 3, 2, 0, 0), 1),
            Artifact("older", _at(2026, 3, 1, 1), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["older"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-01 is a Sunday, 2026-03-02 a Monday starting a new ISO week.
        artifacts = [
            Artifact("sun", _at(2026, 3, 1, 12), 1),
            Artifact("mon", _at(2026, 3, 2, 12), 1),
            Artifact("sat", _at(2026, 2, 28, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["sat"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            Artifact("feb-end", _at(2026, 2, 28, 23, 59), 1),
            Artifact("mar-start", _at(2026, 3, 1, 0, 0), 1),
            Artifact("feb-mid", _at(2026, 2, 14), 1),
            Artifact("jan", _at(2026, 1, 31), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mar-start", "feb-end"])
        self.assertEqual(_names(plan.prune), ["feb-mid", "jan"])

    def test_rules_combine_and_record_reasons(self) -> None:
        start = _at(2026, 3, 10, 12)
        artifacts = [Artifact(f"b{i}", start - timedelta(hours=6 * i), 1) for i in range(12)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=1, daily=2, weekly=1, monthly=1, keep_latest=0)
        )
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily", "weekly", "monthly"))
        # b0 is 12:00 on the 10th; the newest artifact on the 9th is b3 (18:00).
        self.assertEqual(plan.reasons["b3"], ("daily",))
        self.assertEqual(_names(plan.keep), ["b0", "b3"])
        self.assertEqual(len(plan.prune), 10)

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("a", _at(2026, 1, 1), 1), Artifact("a", _at(2026, 1, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = _at(2026, 3, 10)
        self.artifacts = [
            Artifact(f"b{i}", start - timedelta(days=i), 100 * (i + 1), pinned=(i == 7))
            for i in range(10)
        ]

    def test_zero_counts_still_keep_latest_floor_and_pins(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["b0", "b1", "b7"])
        self.assertEqual(plan.reasons["b7"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"b0", "b1", "b7"}))

    def test_pinned_overrides_zero_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["b7"])
        self.assertNotIn("b7", _names(plan.prune))

    def test_pinned_kept_outside_rule_buckets(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=3, keep_latest=1))
        self.assertEqual(_names(plan.keep), ["b0", "b1", "b2", "b7"])
        self.assertEqual(plan.reasons["b0"], ("latest", "daily"))

    def test_no_protected_artifact_is_pruned(self) -> None:
        for latest in range(4):
            plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=latest))
            pruned = set(_names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertTrue(all(not artifact.pinned for artifact in plan.prune))

    def test_verify_plan_rejects_pruned_pin(self) -> None:
        pinned = self.artifacts[7]
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = self.artifacts[0]
        bad = RetentionPlan(keep=(), prune=(latest,), reasons={}, protected=frozenset({"b0"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("new", _at(2026, 3, 3), 1_000),
            Artifact("mid", _at(2026, 3, 2), 2_500, pinned=True),
            Artifact("old", _at(2026, 3, 1), 4_000),
            Artifact("oldest", _at(2026, 2, 1), 8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["old", "oldest"])
        self.assertEqual(plan.reclaimed_bytes, 12_000)
        self.assertEqual(plan.to_dict()["reclaimed_bytes"], 12_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 3, 1 + i), 10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
