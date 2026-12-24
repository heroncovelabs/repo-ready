import unittest
from datetime import datetime, timedelta, timezone

from repo_ready import retention_planner_m23_d10 as planner
from repo_ready.retention_planner_m23_d10 import (
    Artifact,
    RetentionPolicy,
    RetentionSafetyError,
    planRetention,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


ZERO = RetentionPolicy(keep_latest=0)


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", at(2026, 3, 1, 10, 5), 1),
            Artifact("b", at(2026, 3, 1, 10, 50), 1),
            Artifact("c", at(2026, 3, 1, 11, 0), 1),
            Artifact("d", at(2026, 3, 1, 9, 59), 1),
        ]
        plan = planRetention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons, {"c": ("hourly",), "b": ("hourly",)})

    def test_daily_weekly_monthly_combined(self) -> None:
        start = at(2026, 1, 1, 12)
        artifacts = [Artifact(f"b{i:03d}", start + timedelta(days=i), 1) for i in range(90)]
        plan = planRetention(artifacts, RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0))
        # b089 is Tue 2026-03-31 (ISO week 14); b087 is Sun 03-29, the end of week 13.
        self.assertEqual(names(plan.keep), ["b089", "b088", "b087", "b058", "b030"])
        self.assertEqual(plan.reasons["b089"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b087"], ("daily", "weekly"))
        self.assertEqual(plan.reasons["b058"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)

    def test_counts_larger_than_history_keep_one_per_bucket(self) -> None:
        artifacts = [
            Artifact("x", at(2026, 5, 1), 1),
            Artifact("y", at(2026, 5, 1, 0, 30), 1),
        ]
        plan = planRetention(artifacts, RetentionPolicy(hourly=10, keep_latest=0))
        self.assertEqual(names(plan.keep), ["y"])
        self.assertEqual(names(plan.prune), ["x"])

    def test_all_zero_prunes_everything_unprotected(self) -> None:
        artifacts = [Artifact("a", at(2026, 1, 1), 5), Artifact("b", at(2026, 1, 2), 7)]
        plan = planRetention(artifacts, ZERO)
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["b", "a"])

    def test_empty_input(self) -> None:
        plan = planRetention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            Artifact("before", at(2026, 3, 1, 9, 59, 59), 1),
            Artifact("after", at(2026, 3, 1, 10, 0, 0), 1),
        ]
        plan = planRetention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_day_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            Artifact("late", at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("early", at(2026, 3, 2, 0, 0, 0), 1),
        ]
        plan = planRetention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            Artifact("sun", at(2026, 3, 29, 23), 1),  # Sunday, ISO week 13
            Artifact("sat", at(2026, 3, 28, 12), 1),  # Saturday, ISO week 13
            Artifact("mon", at(2026, 3, 30, 1), 1),  # Monday, ISO week 14
        ]
        plan = planRetention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spanning_new_year(self) -> None:
        artifacts = [
            Artifact("dec29", at(2025, 12, 29), 1),  # ISO 2026-W01
            Artifact("jan02", at(2026, 1, 2), 1),  # ISO 2026-W01
            Artifact("dec28", at(2025, 12, 28), 1),  # ISO 2025-W52
        ]
        plan = planRetention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan02", "dec28"])

    def test_month_boundary(self) -> None:
        artifacts = [
            Artifact("feb", at(2026, 2, 28, 23, 59, 59), 1),
            Artifact("mar", at(2026, 3, 1), 1),
        ]
        plan = planRetention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar"])
        plan = planRetention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        plus5 = timezone(timedelta(hours=5))
        artifacts = [
            # 2026-03-02 01:00+05:00 is 2026-03-01 20:00 UTC: same UTC day as "utc".
            Artifact("offset", at(2026, 3, 2, 1, tz=plus5), 1),
            Artifact("utc", at(2026, 3, 1, 10), 1),
        ]
        plan = planRetention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["offset"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus8 = timezone(timedelta(hours=-8))
        artifacts = [
            Artifact("west", at(2026, 3, 1, 9, tz=minus8), 1),  # 17:00 UTC
            Artifact("utc", at(2026, 3, 1, 12), 1),
        ]
        plan = planRetention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            planRetention([Artifact("naive", datetime(2026, 1, 1), 1)], ZERO)


class TestProtection(unittest.TestCase):
    def test_pinned_survives_zero_counts(self) -> None:
        artifacts = [
            Artifact("old", at(2025, 1, 1), 10, pinned=True),
            Artifact("new", at(2026, 1, 1), 20),
        ]
        plan = planRetention(artifacts, ZERO)
        self.assertEqual(names(plan.keep), ["old"])
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"old"}))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            Artifact("loser", at(2026, 3, 1, 1), 1, pinned=True),
            Artifact("winner", at(2026, 3, 1, 22), 1),
        ]
        plan = planRetention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["winner", "loser"])
        self.assertEqual(plan.prune, ())

    def test_safety_floor_with_zero_counts(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2026, 1, 1, i), 1) for i in range(5)]
        plan = planRetention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [Artifact("a", at(2026, 1, 1), 1), Artifact("b", at(2026, 1, 2), 1)]
        plan = planRetention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b"])

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=7 * i), 100 + i, pinned=i % 11 == 0)
            for i in range(200)
        ]
        for policy in (
            ZERO,
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=5, daily=4, weekly=3, monthly=2, keep_latest=2),
        ):
            plan = planRetention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(pruned | set(names(plan.keep)), {a.name for a in artifacts})

    def test_verification_rejects_unsafe_plan(self) -> None:
        pinned = Artifact("p", at(2026, 1, 1), 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            planner._verifyPlan([pinned], frozenset())
        floor = Artifact("f", at(2026, 1, 1), 1)
        with self.assertRaises(RetentionSafetyError):
            planner._verifyPlan([floor], frozenset({"f"}))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        artifacts = [
            Artifact("a", at(2026, 3, 1, 1), 1_000),
            Artifact("b", at(2026, 3, 1, 2), 2_500, pinned=True),
            Artifact("c", at(2026, 3, 1, 3), 4_000),
            Artifact("d", at(2026, 3, 2, 3), 8_000),
        ]
        plan = planRetention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [Artifact("a", at(2026, 3, 1), 123)]
        self.assertEqual(planRetention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("a", at(2026, 1, 1), 1), Artifact("a", at(2026, 1, 2), 1)]
        with self.assertRaises(ValueError):
            planRetention(artifacts, ZERO)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            planRetention([Artifact("a", at(2026, 1, 1), -1)], ZERO)


if __name__ == "__main__":
    unittest.main()
