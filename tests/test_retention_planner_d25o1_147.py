import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_147 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        artifact = Artifact("a", datetime(2026, 1, 1, 12), 10)
        with self.assertRaises(ValueError):
            plan_retention([artifact], RetentionPolicy())

    def test_offsets_are_normalized_to_utc_buckets(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        eastern = timezone(timedelta(hours=-5))
        late_local = Artifact("late-local", _at(2026, 3, 1, 23, 30, tz=eastern), 1)
        same_utc_day = Artifact("utc-morning", _at(2026, 3, 2, 1, 0), 1)
        plan = plan_retention(
            [late_local, same_utc_day], RetentionPolicy(daily=1, keep_latest=0)
        )
        self.assertEqual(_names(plan.keep), {"late-local"})
        self.assertEqual(_names(plan.prune), {"utc-morning"})

    def test_ordering_uses_utc_instant_not_wall_clock(self) -> None:
        plus_ten = timezone(timedelta(hours=10))
        # 08:00+10:00 is 22:00 UTC the previous day, older than 23:00 UTC.
        earlier = Artifact("earlier", _at(2026, 3, 2, 8, 0, tz=plus_ten), 1)
        later = Artifact("later", _at(2026, 3, 1, 23, 0), 1)
        plan = plan_retention([earlier, later], RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), {"later"})


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("h10-00", _at(2026, 5, 1, 10, 0), 1),
            Artifact("h10-59", _at(2026, 5, 1, 10, 59, 59), 1),
            Artifact("h11-00", _at(2026, 5, 1, 11, 0), 1),
            Artifact("h09-30", _at(2026, 5, 1, 9, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"h11-00", "h10-59"})
        self.assertEqual(_names(plan.prune), {"h10-00", "h09-30"})

    def test_daily_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            Artifact("before-midnight", _at(2026, 5, 1, 23, 59, 59), 1),
            Artifact("at-midnight", _at(2026, 5, 2, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"before-midnight", "at-midnight"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-05-03 is a Sunday; 2026-05-04 is a Monday.
        artifacts = [
            Artifact("sunday", _at(2026, 5, 3, 12), 1),
            Artifact("monday", _at(2026, 5, 4, 0), 1),
            Artifact("tuesday", _at(2026, 5, 5, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"tuesday", "sunday"})
        self.assertEqual(_names(plan.prune), {"monday"})

    def test_weekly_bucket_spans_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            Artifact("dec31", _at(2026, 12, 31, 12), 1),
            Artifact("jan01", _at(2027, 1, 1, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"jan01"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            Artifact("jan-end", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb-start", _at(2026, 2, 1, 0, 0), 1),
            Artifact("feb-mid", _at(2026, 2, 15), 1),
            Artifact("dec", _at(2025, 12, 10), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"feb-mid", "jan-end"})
        self.assertEqual(_names(plan.prune), {"feb-start", "dec"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = _at(2026, 1, 1)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 1) for i in range(200)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        newest = artifacts[-1].name
        self.assertEqual(plan.reasons[newest], ("hourly", "daily", "weekly", "monthly"))
        self.assertLessEqual(len(plan.keep), 2 + 3 + 2 + 2)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))
        self.assertFalse(_names(plan.keep) & _names(plan.prune))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = _at(2026, 6, 1)
        self.artifacts = [
            Artifact(f"build-{i}", start + timedelta(days=i), 100 * (i + 1))
            for i in range(5)
        ]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), {"build-4", "build-3"})
        self.assertEqual(plan.reasons["build-4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), {"build-4"})

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[0] = Artifact("build-0", artifacts[0].created_at, 100, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), {"build-0"})
        self.assertEqual(plan.reasons["build-0"], ("pinned",))
        self.assertIn("build-0", plan.protected)

    def test_pinned_override_outside_tiers(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[1] = Artifact("build-1", artifacts[1].created_at, 200, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(_names(plan.keep), {"build-4", "build-1"})
        self.assertTrue(all(not a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = Artifact("p", _at(2026, 1, 1), 1, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        artifact = Artifact("a", _at(2026, 1, 1), 1)
        bad = RetentionPlan(
            keep=(), prune=(artifact,), reasons={}, protected=frozenset({"a"})
        )
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention(
                [Artifact("a", _at(2026, 1, 1), 1), Artifact("a", _at(2026, 1, 2), 1)],
                RetentionPolicy(),
            )
        with self.assertRaises(ValueError):
            plan_retention([Artifact("a", _at(2026, 1, 1), -1)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = _at(2026, 6, 1)
        artifacts = [
            Artifact(f"build-{i}", start + timedelta(days=i), 100 * (i + 1))
            for i in range(5)
        ]
        artifacts[0] = Artifact("build-0", artifacts[0].created_at, 100, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        # Pruned: build-1 (200), build-2 (300), build-3 (400).
        self.assertEqual(plan.reclaimed_bytes, 900)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [Artifact("only", _at(2026, 1, 1), 4096)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
