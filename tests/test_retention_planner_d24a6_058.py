import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_058 import (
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


def _names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 12), 10)

    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30+02:00 is 23:30 UTC on the previous day.
        late = Artifact("late", _at(2026, 3, 2, 1, 30, tz=plus_two), 1)
        early = Artifact("early", _at(2026, 3, 1, 22, 0), 1)
        plan = plan_retention([late, early], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"late"})
        self.assertEqual(_names(plan.prune), {"early"})

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        newer = Artifact("newer", _at(2026, 3, 1, 9, 0, tz=minus_five), 1)  # 14:00 UTC
        older = Artifact("older", _at(2026, 3, 1, 13, 0), 1)
        plan = plan_retention([older, newer], RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), {"newer"})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            Artifact("h10-end", _at(2026, 5, 1, 10, 59, 59), 1),
            Artifact("h11-start", _at(2026, 5, 1, 11, 0, 0), 1),
            Artifact("h11-later", _at(2026, 5, 1, 11, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"h11-later", "h10-end"})
        self.assertEqual(plan.reasons["h10-end"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("d1", _at(2026, 5, 1, 23, 59, 59), 1),
            Artifact("d2", _at(2026, 5, 2, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"d2"})

    def test_weekly_boundary_monday(self) -> None:
        artifacts = [
            Artifact("sun", _at(2026, 6, 7, 23, 0), 1),  # Sunday, ISO week 23
            Artifact("mon", _at(2026, 6, 8, 0, 0), 1),  # Monday, ISO week 24
            Artifact("tue", _at(2026, 6, 9, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"tue", "sun"})
        self.assertEqual(_names(plan.prune), {"mon"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            Artifact("jan", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb-1", _at(2026, 2, 1, 0, 0), 1),
            Artifact("feb-2", _at(2026, 2, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"feb-2"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = _at(2026, 4, 30, 12)
        artifacts = [
            Artifact(f"b{i:03d}", start - timedelta(hours=6 * i), 1) for i in range(200)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b000"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertIn("hourly", plan.reasons["b001"])
        kept_days = {a.created_at.date() for a in plan.keep if "daily" in plan.reasons[a.name]}
        self.assertEqual(len(kept_days), 3)
        monthly = [a for a in plan.keep if "monthly" in plan.reasons[a.name]]
        self.assertEqual([(a.created_at.year, a.created_at.month) for a in monthly],
                         [(2026, 4), (2026, 3)])
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertFalse(_names(plan.keep) & _names(plan.prune))

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 1, 1 + i), 1) for i in range(10)]
        policy = RetentionPolicy(daily=3, weekly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 1, 1, i), 1) for i in range(5)]
        policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, keep_latest=2)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(_names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [
            Artifact("old-release", _at(2020, 1, 1), 100, pinned=True),
            Artifact("new", _at(2026, 1, 1), 5),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), {"old-release"})
        self.assertEqual(plan.reasons["old-release"], ("pinned",))
        self.assertIn("old-release", plan.protected)

    def test_pinned_kept_when_outside_every_bucket(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 1, 1 + i), 1) for i in range(10)]
        artifacts[0] = Artifact("a0", artifacts[0].created_at, 1, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=1))
        self.assertIn("a0", _names(plan.keep))
        self.assertNotIn("a0", _names(plan.prune))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = Artifact("p", _at(2026, 1, 1), 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = Artifact("latest", _at(2026, 1, 1), 1)
        plan = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            Artifact("a", _at(2026, 1, 1), -1)
        duplicate = Artifact("a", _at(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([duplicate, duplicate], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep", _at(2026, 2, 1, 12), 1_000),
            Artifact("pin", _at(2026, 1, 1), 7_000, pinned=True),
            Artifact("drop-1", _at(2026, 1, 15), 250),
            Artifact("drop-2", _at(2026, 1, 20), 750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), {"drop-1", "drop-2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 1, 1 + i), 10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
